"""Objectives of the temporal alignment stage. Each one draws its own batch and backpropagates its own loss."""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.configs.multimodal_alignment import TemporalAlignmentConfig
from halo.trainers.multimodal_embedding.dense_objectives import CAPTION_MAX_LENGTH, PROMPT_MAX_LENGTH, autocast
from halo.trainers.multimodal_embedding.losses import (
    CorLIPPULoss,
    PathologyPrototypeLoss,
    RadDeltaLoss,
    SigLIPHybridLoss,
    sample_prototype_prompts,
)
from halo.trainers.multimodal_embedding.temporal_features import (
    TemporalVolumeFeatures,
    encode_texts_frozen,
    forward_frozen_2d_temporal,
    prepare_video_frames,
)
from halo.trainers.multimodal_embedding.volume_sampling import HEAD_CT_ICH_CLASSES, sample_bhsd_supervised_volumes

# Square side in pixels every slice is resized to before the vision tower.
VOLUME_IMAGE_SIZE = 336
# Prototype ontologies scored on the main batch, in the order their prompts are drawn from the shared RNG, each
# with the manifest ``known_ontology`` values whose volumes it applies to.
PROTOTYPE_ONTOLOGY_ROWS = {
    "ct_rate_18": ("ct_rate_18",),
    "abdomen_12": ("abdomen_atlas", "abdomen_12"),
    "mri_organ": ("totalseg_mri", "mri_organ"),
}
# Main-batch loss mix, relative to the contrastive loss on the max-pooled volume embedding at weight 1.
MEAN_POOL_CONTRASTIVE_WEIGHT = 0.65
SIGMOID_WEIGHT = 0.25
PROTOTYPE_WEIGHT = 0.65
MEAN_POOL_PROTOTYPE_WEIGHT = 0.35
# Temperature of the soft maximum over a volume's per-slice cosine scores.
FOCAL_TEMPERATURE = 0.07
# The centred similarity matrix of a few volumes is fixed mostly by the centring itself (entirely for two
# volumes), so below this count it gives no target.
GRAM_MIN_VOLUMES = 8
# Share of the Gram loss from similarities between volumes; the rest comes from slices within one volume.
GRAM_VOLUME_SHARE = 0.6
# The head-CT objective runs on every second step, on this many labelled volumes.
BHSD_EVERY_STEPS = 2
BHSD_VOLUMES_PER_STEP = 2
# Fixed scale and bias turn cosine similarity into a logit centred well below zero for absent classes.
HEAD_CT_LOGIT_SCALE = 15.0
HEAD_CT_LOGIT_BIAS = -4.0
# Weight of the term that pushes haemorrhage-free clips below every haemorrhage class.
HEAD_CT_CLEAN_CLIP_WEIGHT = 0.5


def soft_max_over_slices(slice_scores: torch.Tensor, temperature: float) -> torch.Tensor:
    """Log-sum-exp of ``slice_scores`` over the slice axis (dim 1); tends to the maximum as ``temperature``
    tends to 0."""
    return temperature * torch.logsumexp(slice_scores / temperature, dim=1)


def focal_slice_distillation_loss(
    volume_embeds: torch.Tensor,
    frozen_slice_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    prototype_embeds: dict[str, torch.Tensor],
    metas: list[dict[str, Any]],
    *,
    temperature: float,
) -> torch.Tensor:
    """Smooth-L1 distance between each volume's score and the soft maximum of its frozen per-slice scores, for
    the volume's own caption and for the prototypes of its ontology (``prototype_embeds`` is keyed like
    ``PROTOTYPE_ONTOLOGY_ROWS``). The slice scores are the target and receive no gradient."""
    caption_target = soft_max_over_slices(torch.einsum("btd,bd->bt", frozen_slice_embeds, text_embeds), temperature)
    caption_loss = F.smooth_l1_loss((volume_embeds * text_embeds).sum(dim=-1), caption_target.detach())

    prototype_loss = volume_embeds.sum() * 0.0
    for ontology, prototypes in prototype_embeds.items():
        rows = [
            row
            for row, meta in enumerate(metas)
            if str(meta.get("known_ontology") or "").lower() in PROTOTYPE_ONTOLOGY_ROWS[ontology]
        ]
        if rows:
            target = soft_max_over_slices(
                torch.einsum("btd,cd->btc", frozen_slice_embeds[rows], prototypes), temperature
            )
            prototype_loss = prototype_loss + F.smooth_l1_loss(volume_embeds[rows] @ prototypes.t(), target.detach())
    return caption_loss + prototype_loss


def _unit_residuals(tokens: torch.Tensor, dim: int) -> torch.Tensor:
    tokens = tokens.float()
    return F.normalize(tokens - tokens.mean(dim=dim, keepdim=True), p=2, dim=-1, eps=1e-6)


def centred_residual_gram_loss(
    volume_tokens: torch.Tensor,
    slice_tokens: torch.Tensor,
    target_volume_tokens: torch.Tensor,
    target_slice_tokens: torch.Tensor,
    *,
    min_volumes: int = GRAM_MIN_VOLUMES,
) -> torch.Tensor:
    """Mean squared error between the cosine-similarity matrices of mean-removed features and of their targets:
    volumes ``(N, D)`` centred on the batch mean, and slices ``(N, T, D)`` centred on their volume's mean. The
    targets receive no gradient. Raises ``ValueError`` below ``min_volumes`` volumes."""
    volumes = int(volume_tokens.shape[0])
    if volumes < min_volumes:
        raise ValueError(
            f"centred_residual_gram_loss needs at least {min_volumes} volumes, got {volumes}; raise the batch size "
            "of the loader that feeds it."
        )

    residuals = _unit_residuals(volume_tokens, 0)
    target_residuals = _unit_residuals(target_volume_tokens.detach(), 0)
    volume_loss = F.mse_loss(residuals @ residuals.t(), target_residuals @ target_residuals.t())

    slice_residuals = _unit_residuals(slice_tokens, 1)
    target_slice_residuals = _unit_residuals(target_slice_tokens.detach(), 1)
    slice_loss = F.mse_loss(
        torch.bmm(slice_residuals, slice_residuals.transpose(1, 2)),
        torch.bmm(target_slice_residuals, target_slice_residuals.transpose(1, 2)),
    )
    return GRAM_VOLUME_SHARE * volume_loss + (1.0 - GRAM_VOLUME_SHARE) * slice_loss


@dataclass
class TemporalAlignmentContext:
    """Model, config and the one Python RNG that every objective of the stage draws from."""

    config: TemporalAlignmentConfig
    model: nn.Module
    tokenizer: Any
    device: torch.device
    rng: random.Random

    def prepare_frames(self, frames_u8: torch.Tensor) -> torch.Tensor:
        return prepare_video_frames(frames_u8, VOLUME_IMAGE_SIZE).to(self.device, non_blocking=True)

    def encode_volumes(self, frames: torch.Tensor) -> TemporalVolumeFeatures:
        with autocast():
            return forward_frozen_2d_temporal(self.model, frames)

    def encode_texts(self, texts: list[str], max_length: int) -> torch.Tensor:
        return encode_texts_frozen(self.model, self.tokenizer, texts, self.device, max_length=max_length)


class VolumeContrastiveObjective:
    """Contrastive, sigmoid and prototype losses on the main volume batch, for the max-pooled and the mean-pooled
    volume embedding, plus the focal slice distillation when its weight is positive."""

    name = "volume_contrastive"

    def __init__(
        self,
        ctx: TemporalAlignmentContext,
        batches: Iterator[list[dict[str, Any]]],
        *,
        corlip: CorLIPPULoss,
        siglip: SigLIPHybridLoss,
        proto: PathologyPrototypeLoss,
    ) -> None:
        self.ctx = ctx
        self._batches = batches
        self._corlip = corlip
        self._siglip = siglip
        self._proto = proto

    def accumulate(self, step: int) -> dict[str, float]:
        ctx, cfg = self.ctx, self.ctx.config
        batch = next(self._batches)
        frames = ctx.prepare_frames(torch.stack([item["frames"] for item in batch], dim=0))
        texts = [item["text"] for item in batch]
        metas = [item["meta"] for item in batch]

        text_embeds = ctx.encode_texts(texts, CAPTION_MAX_LENGTH)
        hard_negative_mask = torch.tensor(
            [bool(item.get("hard_neg_text")) for item in batch], device=ctx.device, dtype=torch.bool
        )
        # A row without a hard negative reuses its own caption; hard_negative_mask keeps it out of the loss.
        hard_negative_embeds = ctx.encode_texts(
            [item.get("hard_neg_text") or item["text"] for item in batch], CAPTION_MAX_LENGTH
        )
        prompts = {
            ontology: sample_prototype_prompts(ontology, rng=ctx.rng, multilingual_prob=0.20)
            for ontology in PROTOTYPE_ONTOLOGY_ROWS
        }
        prototypes = {
            ontology: (ctx.encode_texts(positive, PROMPT_MAX_LENGTH), ctx.encode_texts(negative, PROMPT_MAX_LENGTH))
            for ontology, (positive, negative) in prompts.items()
        }

        features = ctx.encode_volumes(frames)
        logit_scale = ctx.model.logit_scale.detach()
        contrastive, stats = self._corlip(
            features.volume_embeds,
            text_embeds,
            logit_scale,
            metas,
            hard_neg_embeds=hard_negative_embeds,
            hard_neg_mask=hard_negative_mask,
        )
        mean_contrastive, _ = self._corlip(features.volume_mean_embeds, text_embeds, logit_scale, metas)
        sigmoid, _ = self._siglip(features.volume_embeds, text_embeds, metas)
        loss = (
            contrastive
            + MEAN_POOL_CONTRASTIVE_WEIGHT * mean_contrastive
            + SIGMOID_WEIGHT * sigmoid
            + PROTOTYPE_WEIGHT * self._prototype_loss(features.volume_embeds, prototypes, logit_scale, metas)
            + MEAN_POOL_PROTOTYPE_WEIGHT
            * self._prototype_loss(features.volume_mean_embeds, prototypes, logit_scale, metas)
        )
        metrics = {
            "within_std": float(features.token_std.detach().item()),
            "loss_cor_3d": float(contrastive.item()),
            "batch_acc_3d": float(stats["batch_acc"]),
        }

        if cfg.focal_weight > 0:
            focal = focal_slice_distillation_loss(
                features.volume_embeds,
                features.frozen_slice_embeds,
                text_embeds,
                {ontology: positive for ontology, (positive, _) in prototypes.items()},
                metas,
                temperature=FOCAL_TEMPERATURE,
            )
            loss = loss + cfg.focal_weight * focal
            metrics["loss_focal_lse"] = float(focal.item())

        loss.backward()
        return metrics

    def _prototype_loss(
        self,
        volume_embeds: torch.Tensor,
        prototypes: dict[str, tuple[torch.Tensor, torch.Tensor]],
        logit_scale: torch.Tensor,
        metas: list[dict[str, Any]],
    ) -> torch.Tensor:
        """Sum of the prototype loss over the ontologies of ``PROTOTYPE_ONTOLOGY_ROWS``."""
        total = volume_embeds.new_zeros(())
        for ontology, (positive, negative) in prototypes.items():
            loss, _ = self._proto(volume_embeds, positive, negative, logit_scale, metas, ontology=ontology)
            total = total + loss
        return total


class CentredResidualObjective:
    """Gram distillation on a batch of CT volumes: the mean-removed temporal tokens must keep the similarity
    structure of the mean-removed frozen 2D tokens, between volumes and between the slices of each volume."""

    name = "centred_residual"

    def __init__(self, ctx: TemporalAlignmentContext, batches: Iterator[list[dict[str, Any]]]) -> None:
        self.ctx = ctx
        self._batches = batches

    def accumulate(self, step: int) -> dict[str, float]:
        ctx, cfg = self.ctx, self.ctx.config
        batch = next(self._batches)
        features = ctx.encode_volumes(ctx.prepare_frames(torch.stack([item["frames"] for item in batch], dim=0)))
        loss = centred_residual_gram_loss(
            features.volume_token_mean,
            features.slice_token_mean,
            features.frozen_volume_token_mean,
            features.frozen_slice_token_mean,
        )
        (cfg.centred_residual_weight * loss).backward()
        return {"loss_centred_res": float(loss.item())}


class BhsdSliceObjective:
    """Per-slice binary cross-entropy of BHSD head-CT volumes against prompts for each haemorrhage class."""

    name = "bhsd_slice"

    def __init__(
        self,
        ctx: TemporalAlignmentContext,
        *,
        bhsd_rows: list[dict[str, Any]],
        bhsd_labels: dict[str, dict[str, Any]],
        num_frames: int,
    ) -> None:
        self.ctx = ctx
        self._bhsd_rows = bhsd_rows
        self._bhsd_labels = bhsd_labels
        self._num_frames = num_frames

    def accumulate(self, step: int) -> dict[str, float]:
        ctx, cfg = self.ctx, self.ctx.config
        if step % BHSD_EVERY_STEPS != 0:
            return {}
        clips, slice_labels, brain_mask, clean_clips = sample_bhsd_supervised_volumes(
            self._bhsd_rows,
            self._bhsd_labels,
            ctx.rng,
            n_vols=BHSD_VOLUMES_PER_STEP,
            num_frames=self._num_frames,
            data_dir=Path(cfg.data_root),
        )
        frames = ctx.prepare_frames(clips)
        slice_labels = slice_labels.to(ctx.device)
        # Slices outside the brain carry no label, so they are left out of the loss and its normaliser.
        brain_mask = brain_mask.to(ctx.device).unsqueeze(-1)
        class_embeds = ctx.encode_texts(
            [f"Non-contrast head CT showing {name.lower()}." for name in HEAD_CT_ICH_CLASSES], 48
        )

        features = ctx.encode_volumes(frames)
        slice_logits = (
            HEAD_CT_LOGIT_SCALE * torch.einsum("btd,cd->btc", features.slice_embeds, class_embeds) + HEAD_CT_LOGIT_BIAS
        )
        slice_bce = F.binary_cross_entropy_with_logits(slice_logits, slice_labels, reduction="none")
        loss = (slice_bce * brain_mask).sum() / brain_mask.sum().clamp_min(1.0)
        if clean_clips is not None:
            clean = ctx.encode_volumes(ctx.prepare_frames(clean_clips))
            clean_logits = HEAD_CT_LOGIT_SCALE * (clean.volume_embeds @ class_embeds.t()) + HEAD_CT_LOGIT_BIAS
            loss = loss + HEAD_CT_CLEAN_CLIP_WEIGHT * F.binary_cross_entropy_with_logits(
                clean_logits, torch.zeros_like(clean_logits)
            )
        (cfg.bhsd_slice_weight * loss).backward()
        return {"loss_bhsd": float(loss.item())}


class VolumeDeltaObjective:
    """Aligns the difference of two volume embeddings with the text that describes the change."""

    name = "delta_3d"

    def __init__(self, ctx: TemporalAlignmentContext, batches: Iterator[list[dict[str, Any]]]) -> None:
        self.ctx = ctx
        self._batches = batches
        self._loss = RadDeltaLoss(delta_margin=0.15, cir_weight=1.0, dir_weight=0.50)

    def accumulate(self, step: int) -> dict[str, float]:
        ctx, cfg = self.ctx, self.ctx.config
        batch = next(self._batches)
        frames_a = ctx.prepare_frames(torch.stack([item["frames_a"] for item in batch], dim=0))
        frames_b = ctx.prepare_frames(torch.stack([item["frames_b"] for item in batch], dim=0))
        forward_text = ctx.encode_texts([item["delta_text_ab"] for item in batch], 128)
        backward_text = ctx.encode_texts([item["delta_text_ba"] for item in batch], 128)
        # One autocast scope for the pair: two scopes give the same loss with differently rounded bf16 gradients.
        with autocast():
            features_a = forward_frozen_2d_temporal(ctx.model, frames_a)
            features_b = forward_frozen_2d_temporal(ctx.model, frames_b)
        loss, stats = self._loss(
            features_a.volume_embeds,
            features_b.volume_embeds,
            forward_text,
            backward_text,
            ctx.model.logit_scale.detach(),
        )
        (cfg.delta_weight * loss).backward()
        return {"loss_delta_3d": float(loss.item()), "delta_3d_acc": float(stats["delta_dir_acc"])}
