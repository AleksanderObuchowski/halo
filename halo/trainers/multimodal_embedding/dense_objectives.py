"""Objectives of the dense 2D alignment stage. Each one draws its own batch and backpropagates its own loss."""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from halo.configs.multimodal_alignment import DenseAlignmentConfig
from halo.trainers.multimodal_embedding.clipstral import all_gather_objects_flat, encode_texts
from halo.trainers.multimodal_embedding.dense_features import DenseVisionFeatures, encode_images_dense
from halo.trainers.multimodal_embedding.dense_regularizers import (
    DenseSpatialAdapters,
    FrozenRadDINO,
    gram_anchor_loss,
    merged_token_diagnostics,
    sharp_anti_sink_loss,
    sinder_layer_loss,
)
from halo.trainers.multimodal_embedding.localization_heads import AuxiliaryLocCaDecoder, InteriorCoordinateHead
from halo.trainers.multimodal_embedding.losses import (
    BaseAnchorDistillationLoss,
    CorLIPPULoss,
    PathologyPrototypeLoss,
    RadDeltaLoss,
    SigLIPHybridLoss,
    SpatialGroundingLoss,
    sample_prototype_prompts,
    sample_seg_concept_prompts,
)
from halo.trainers.multimodal_embedding.spatial_datasets import degrade_image_multires
from halo.trainers.multimodal_embedding.volume_sampling import HEAD_CT_ICH_CLASSES, sample_bhsd_labelled_slices

# Rows from these sources are chest radiographs, the only modality the dense teacher was trained on.
CHEST_RADIOGRAPH_SOURCES = frozenset({"nih14", "rexgradient", "chestx_det", "siim_pneumothorax"})
# One-based vision layer whose patch features serve as the stop-gradient target for the deeper layers.
SELF_DISTILL_LAYER = 16
# Ontologies scored on replayed slices; the chest-radiograph ontology is scored on the main batch.
VOLUME_ONTOLOGIES = ("ct_rate_18", "abdomen_12", "mri_organ")

CAPTION_MAX_LENGTH = 256
PROMPT_MAX_LENGTH = 64
BLANK_IMAGE_CAPTION = "Blank uniform image with no visible anatomy and no radiological findings."


def autocast() -> torch.amp.autocast:
    return torch.amp.autocast("cuda", dtype=torch.bfloat16)


@dataclass
class DenseAlignmentContext:
    """Model, shared losses and the one Python RNG that every objective of the stage draws from."""

    config: DenseAlignmentConfig
    model: nn.Module
    tokenizer: Any
    processor: Any
    device: torch.device
    rng: random.Random
    corlip: CorLIPPULoss
    proto: PathologyPrototypeLoss
    adapters: DenseSpatialAdapters | None
    dense_teacher: FrozenRadDINO | None

    @property
    def uses_layer_features(self) -> bool:
        cfg = self.config
        return cfg.self_distill_weight > 0 or cfg.sinder_weight > 0 or cfg.gram_anchor_weight > 0

    @property
    def captured_layers(self) -> tuple[int, ...]:
        """Layers the dense regularizers read: the self-distillation target, the outlier-penalty layers, the last."""
        last_layer = len(self.model.vision_model.layers)
        return tuple(sorted({SELF_DISTILL_LAYER, *self.config.sinder_layers, last_layer}))

    def encode_images(
        self, images: list[Image.Image], *, with_layers: bool = False, with_final_tokens: bool = False
    ) -> DenseVisionFeatures:
        return encode_images_dense(
            self.model,
            self.processor,
            images,
            self.device,
            capture_layers=self.captured_layers if with_layers else (),
            image_size=self.config.image_size,
            return_final_layer_tokens=with_final_tokens,
        )

    def encode_texts(self, texts: list[str], max_length: int) -> torch.Tensor:
        return encode_texts(self.model, self.tokenizer, texts, self.device, max_length=max_length)

    def encode_unit_texts(self, texts: list[str], max_length: int) -> torch.Tensor:
        return F.normalize(self.encode_texts(texts, max_length).float(), p=2, dim=-1)


class BaseAnchorCache:
    """Base-model image and text embeddings of replay rows, looked up by row id."""

    def __init__(self, npz_path: Path) -> None:
        if not npz_path.is_file():
            raise FileNotFoundError(f"Base anchor cache not found: {npz_path}")
        with np.load(npz_path) as data:
            self._index = {str(row_id): i for i, row_id in enumerate(data["row_ids"].tolist())}
            self._image_embeds = np.array(data["img_embs"], dtype=np.float16, copy=True)
            self._text_embeds = np.array(data["txt_embs"], dtype=np.float16, copy=True)

    def lookup(
        self, metas: list[dict[str, Any]], like_image: torch.Tensor, like_text: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (image targets, text targets, row mask) aligned with the batch; unmatched rows stay zero."""
        mask = torch.zeros(len(metas), device=like_image.device, dtype=torch.bool)
        image_targets = torch.zeros_like(like_image)
        text_targets = torch.zeros_like(like_text)
        for row, meta in enumerate(metas):
            index = self._index.get(str(meta.get("row_id") or ""))
            if index is None:
                continue
            mask[row] = True
            image_targets[row] = torch.from_numpy(self._image_embeds[index].astype(np.float32)).to(like_image.device)
            text_targets[row] = torch.from_numpy(self._text_embeds[index].astype(np.float32)).to(like_text.device)
        return image_targets, text_targets, mask


class ContrastiveObjective:
    """Two-pass cached contrastive step on the main image-text batch, with dense regularizers in the second pass.

    Pass one embeds the whole batch without gradients and computes the batch-level losses on the cached
    embeddings. Pass two re-encodes the batch in chunks, backpropagating the cached embedding gradients together
    with the per-image dense losses.
    """

    name = "contrastive"

    def __init__(
        self,
        ctx: DenseAlignmentContext,
        batches: Iterator[list[dict[str, Any]]],
        *,
        siglip: SigLIPHybridLoss,
        base_anchor: BaseAnchorCache | None,
        captioner: AuxiliaryLocCaDecoder | None,
        coordinate_head: InteriorCoordinateHead | None,
    ) -> None:
        self.ctx = ctx
        self._batches = batches
        self._siglip = siglip
        self._base_anchor = base_anchor
        self._base_anchor_loss = BaseAnchorDistillationLoss()
        self._captioner = captioner
        self._coordinate_head = coordinate_head
        self.last_images: list[Image.Image] = []

    def accumulate(self, step: int) -> dict[str, float]:
        ctx, cfg = self.ctx, self.ctx.config
        batch = next(self._batches)
        images = [item["image"] for item in batch]
        texts = [item["text"] for item in batch]
        # A row without a hard negative reuses its own caption; hard_negative_mask keeps it out of the loss.
        hard_negative_texts = [item.get("hard_neg_text") or item["text"] for item in batch]
        hard_negative_mask = torch.tensor(
            [bool(item.get("hard_neg_text")) for item in batch], device=ctx.device, dtype=torch.bool
        )
        metas = [item["meta"] for item in batch]
        self.last_images = images
        chunks = [
            (start, min(len(batch), start + cfg.grad_cache_chunk_size))
            for start in range(0, len(batch), cfg.grad_cache_chunk_size)
        ]

        image_embeds, text_embeds, hard_negative_embeds, proto_pos, proto_neg = self._embed_without_grad(
            images, texts, hard_negative_texts, chunks
        )
        local_metas = metas
        world = dist.get_world_size() if dist.is_initialized() else 1
        if world > 1:

            def gather(x: torch.Tensor) -> torch.Tensor:
                out = x.new_empty((world * len(x), *x.shape[1:]))
                dist.all_gather_into_tensor(out, x.contiguous())
                return out

            image_embeds = gather(image_embeds)
            text_embeds = gather(text_embeds)
            hard_negative_embeds = gather(hard_negative_embeds)
            hard_negative_mask = gather(hard_negative_mask)
            metas = all_gather_objects_flat(metas)
            if proto_pos is not None and proto_neg is not None:
                dist.broadcast(proto_pos, src=0)
                dist.broadcast(proto_neg, src=0)
        image_embeds.requires_grad_(True)
        text_embeds.requires_grad_(True)
        hard_negative_embeds.requires_grad_(True)

        metrics: dict[str, float] = {}
        logit_scale = ctx.model.logit_scale
        corlip_loss, corlip_metrics = ctx.corlip(
            image_embeds,
            text_embeds,
            logit_scale,
            metas,
            hard_neg_embeds=hard_negative_embeds,
            hard_neg_mask=hard_negative_mask,
        )
        batch_loss = cfg.corlip_weight * corlip_loss
        metrics.update(corlip_metrics)
        if cfg.siglip_weight > 0:
            siglip_loss, _ = self._siglip(image_embeds, text_embeds, metas)
            batch_loss = batch_loss + cfg.siglip_weight * siglip_loss
            metrics["loss_siglip"] = float(siglip_loss.item())
        if proto_pos is not None and proto_neg is not None:
            proto_loss, _ = ctx.proto(
                image_embeds, proto_pos, proto_neg, logit_scale.detach(), metas, ontology="cxr24"
            )
            batch_loss = batch_loss + cfg.proto_weight * proto_loss
            metrics["loss_proto_cxr"] = float(proto_loss.item())
        if self._base_anchor is not None:
            image_targets, text_targets, anchored = self._base_anchor.lookup(metas, image_embeds, text_embeds)
            if anchored.any():
                anchor_loss, anchor_metrics = self._base_anchor_loss(
                    image_embeds, text_embeds, image_targets, text_targets, anchored
                )
                batch_loss = batch_loss + cfg.base_anchor_weight * anchor_loss
                metrics["loss_base_anchor"] = anchor_metrics["loss_base_anchor"]

        image_grad, text_grad, hard_negative_grad = torch.autograd.grad(
            batch_loss, [image_embeds, text_embeds, hard_negative_embeds], allow_unused=True
        )
        if logit_scale.requires_grad:
            # The cached embeddings are leaves, so the logit scale gets its gradient from a second evaluation.
            scale_loss, _ = ctx.corlip(
                image_embeds.detach(),
                text_embeds.detach(),
                logit_scale,
                metas,
                hard_neg_embeds=hard_negative_embeds.detach(),
                hard_neg_mask=hard_negative_mask,
            )
            (cfg.corlip_weight * scale_loss).backward()

        if world > 1:
            # The full batch loss is replicated. Undo the later parameter-gradient average
            # only for cached gradients from this rank's examples, never for logit_scale.
            def local_grad(g: torch.Tensor) -> torch.Tensor:
                return g.chunk(world)[dist.get_rank()] * world

            image_grad = local_grad(image_grad)
            text_grad = local_grad(text_grad)
            if hard_negative_grad is not None:
                hard_negative_grad = local_grad(hard_negative_grad)
            metas = local_metas
        dense_metrics = _MetricMeans()
        log_diagnostics = step == 1 or step % cfg.logging_steps == 0
        for start, end in chunks:
            chunk_images = images[start:end]
            with autocast():
                features = ctx.encode_images(
                    chunk_images, with_layers=ctx.uses_layer_features, with_final_tokens=cfg.gram_anchor_weight > 0
                )
            if log_diagnostics and start == 0:
                metrics.update(merged_token_diagnostics(features.merged_tokens, *features.merged_grid_hw))
            dense_loss = self._dense_loss(
                features,
                chunk_images,
                texts[start:end],
                metas[start:end],
                scale=float(end - start) / float(len(batch)),
                means=dense_metrics,
            )
            torch.autograd.backward(
                [features.global_embeds, dense_loss], [image_grad[start:end], torch.ones_like(dense_loss)]
            )

        if self._captioner is not None and cfg.blank_image_every > 0 and step % cfg.blank_image_every == 0:
            metrics["loss_locca_blank"] = self._caption_blank_image()

        for start, end in chunks:
            with autocast():
                chunk_text = ctx.encode_texts(texts[start:end], CAPTION_MAX_LENGTH)
                if hard_negative_grad is not None:
                    chunk_hard = ctx.encode_texts(hard_negative_texts[start:end], CAPTION_MAX_LENGTH)
            if hard_negative_grad is not None:
                torch.autograd.backward(
                    [chunk_text.float(), chunk_hard.float()], [text_grad[start:end], hard_negative_grad[start:end]]
                )
            else:
                chunk_text.float().backward(text_grad[start:end])

        metrics.update(dense_metrics.means())
        return metrics

    def _embed_without_grad(
        self,
        images: list[Image.Image],
        texts: list[str],
        hard_negative_texts: list[str],
        chunks: list[tuple[int, int]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        ctx, cfg = self.ctx, self.ctx.config
        image_parts, text_parts, hard_parts = [], [], []
        proto_pos = proto_neg = None
        with torch.no_grad(), autocast():
            for start, end in chunks:
                image_parts.append(ctx.encode_images(images[start:end]).global_embeds.detach())
                text_parts.append(ctx.encode_texts(texts[start:end], CAPTION_MAX_LENGTH).detach().float())
                hard_parts.append(
                    ctx.encode_texts(hard_negative_texts[start:end], CAPTION_MAX_LENGTH).detach().float()
                )
            if cfg.proto_weight > 0:
                pos_prompts, neg_prompts = sample_prototype_prompts("cxr24", rng=ctx.rng, multilingual_prob=0.25)
                proto_pos = ctx.encode_unit_texts(pos_prompts, PROMPT_MAX_LENGTH).detach()
                proto_neg = ctx.encode_unit_texts(neg_prompts, PROMPT_MAX_LENGTH).detach()
        return torch.cat(image_parts), torch.cat(text_parts), torch.cat(hard_parts), proto_pos, proto_neg

    def _dense_loss(
        self,
        features: DenseVisionFeatures,
        images: list[Image.Image],
        texts: list[str],
        metas: list[dict[str, Any]],
        *,
        scale: float,
        means: _MetricMeans,
    ) -> torch.Tensor:
        """Per-image regularizers of one chunk, scaled by the chunk's share of the batch."""
        ctx, cfg = self.ctx, self.ctx.config
        tokens = features.merged_tokens
        loss = features.global_embeds.sum() * 0.0

        if cfg.anti_sink_weight > 0:
            anti_sink, stats = sharp_anti_sink_loss(tokens, *features.merged_grid_hw)
            loss = loss + scale * cfg.anti_sink_weight * anti_sink
            means.add("loss_anti_sink", stats["loss_anti_sink"])
            means.add("border_amax_frac", stats["border_amax_frac"])
        if cfg.sinder_weight > 0:
            sinder, max_ratio = sinder_layer_loss(
                features.layers, target_layers=tuple(cfg.sinder_layers), max_ratio=cfg.sinder_max_ratio
            )
            loss = loss + scale * cfg.sinder_weight * sinder
            means.add("sinder_max_ratio", max_ratio)
        if cfg.self_distill_weight > 0 and ctx.adapters is not None:
            self_distill, cosine = ctx.adapters.l16_distill_loss(
                tokens, features.layers[SELF_DISTILL_LAYER], *features.grid_hw
            )
            loss = loss + scale * cfg.self_distill_weight * self_distill
            means.add("l16_cos", cosine)

        chest_rows = [
            i for i, meta in enumerate(metas) if str(meta.get("source") or "").lower() in CHEST_RADIOGRAPH_SOURCES
        ]
        teacher_patches = None
        if ctx.dense_teacher is not None and chest_rows:
            teacher_patches = ctx.dense_teacher.encode_patches_20x20([images[i] for i in chest_rows])
        if cfg.teacher_distill_weight > 0 and ctx.adapters is not None and teacher_patches is not None:
            teacher_distill, cosine = ctx.adapters.dino_distill_loss(tokens[chest_rows], teacher_patches)
            loss = loss + scale * cfg.teacher_distill_weight * teacher_distill
            means.add("dino_cos", cosine)
        if cfg.gram_anchor_weight > 0:
            gram, stats = gram_anchor_loss(
                features.final_layer_tokens,
                tokens,
                features.layers[SELF_DISTILL_LAYER],
                *features.grid_hw,
                dino_patches_sub=teacher_patches,
                cxr_idx=chest_rows,
            )
            loss = loss + scale * cfg.gram_anchor_weight * gram
            means.add("gram_l24_l16", stats["gram_l24_l16"])

        if self._captioner is not None:
            tokenized = ctx.tokenizer(texts, padding=True, truncation=True, max_length=96, return_tensors="pt").to(
                ctx.device
            )
            caption_loss = self._captioner(tokens, tokenized["input_ids"], tokenized["attention_mask"])
            loss = loss + scale * cfg.captioning_weight * caption_loss
            means.add("loss_locca", float(caption_loss.item()))
        if self._coordinate_head is not None:
            coordinate_loss = self._coordinate_head(tokens, *features.merged_grid_hw)
            loss = loss + scale * cfg.coordinate_head_weight * coordinate_loss
            means.add("loss_coord_head", float(coordinate_loss.item()))
        return loss

    def _caption_blank_image(self) -> float:
        """Teach the captioning decoder to describe a uniform dark image as empty."""
        ctx, cfg = self.ctx, self.ctx.config
        gray = 0 if ctx.rng.random() < 0.7 else ctx.rng.randint(8, 36)
        blank = Image.new("RGB", (cfg.image_size, cfg.image_size), (gray, gray, gray))
        with autocast():
            features = ctx.encode_images([blank])
        tokenized = ctx.tokenizer(
            [BLANK_IMAGE_CAPTION], padding=True, truncation=True, max_length=48, return_tensors="pt"
        ).to(ctx.device)
        loss = self._captioner(features.merged_tokens, tokenized["input_ids"], tokenized["attention_mask"])
        (0.25 * cfg.captioning_weight * loss).backward()
        return float(loss.item())


class ResolutionConsistencyObjective:
    """Pulls embeddings of degraded copies of main-batch images toward the embeddings of the clean images."""

    name = "resolution_consistency"

    def __init__(self, ctx: DenseAlignmentContext, source: ContrastiveObjective) -> None:
        self.ctx = ctx
        self._source = source

    def accumulate(self, step: int) -> dict[str, float]:
        ctx, cfg = self.ctx, self.ctx.config
        images = self._source.last_images
        picked = ctx.rng.sample(range(len(images)), min(cfg.resolution_consistency_samples, len(images)))
        clean_images = [images[i] for i in picked]
        degraded_images = [degrade_image_multires(image, ctx.rng, image_size=cfg.image_size) for image in clean_images]
        with torch.no_grad(), autocast():
            clean = ctx.encode_images(clean_images)
        with autocast():
            degraded = ctx.encode_images(degraded_images)
        loss = (
            0.5 * (1.0 - (degraded.global_embeds * clean.global_embeds.detach()).sum(dim=-1)).mean()
            + 0.5 * (1.0 - (degraded.merged_mean * clean.merged_mean.detach()).sum(dim=-1)).mean()
        )
        (cfg.resolution_consistency_weight * loss).backward()
        return {"loss_res_cons": float(loss.item())}


class GroundingObjective:
    """Mask-supervised patch grounding, plus a margin between correct and wrong location captions."""

    name = "grounding"

    def __init__(self, ctx: DenseAlignmentContext, batches: Iterator[list[dict[str, Any]]]) -> None:
        self.ctx = ctx
        self._batches = batches
        self._loss = SpatialGroundingLoss(
            patch_weight=0.20, cf_amax_weight=0.12, global_weight=0.08, anti_sink_weight=0.0
        )

    def accumulate(self, step: int) -> dict[str, float]:
        ctx, cfg = self.ctx, self.ctx.config
        batch = next(self._batches)
        concepts = sorted(
            {c for item in batch for c in [*(item.get("pos_masks") or {}), *(item.get("neg_concepts") or [])]}
        )
        if not concepts:
            return {}
        prompts = sample_seg_concept_prompts(concepts, rng=ctx.rng, multilingual_prob=0.20)
        with autocast():
            features = ctx.encode_images([item["image"] for item in batch])
            concept_embeds = ctx.encode_texts(prompts, PROMPT_MAX_LENGTH)
        grounding_loss, metrics = self._loss(
            features.global_embeds,
            features.merged_tokens,
            features.patch_embeds,
            ctx.model.vision_model.visual_projection.weight,
            concept_embeds,
            concepts,
            batch,
            *features.merged_grid_hw,
        )
        loss = cfg.grounding_weight * grounding_loss

        correct, wrong, rows = [], [], []
        for row, item in enumerate(batch):
            for info in (item.get("pos_spatial_meta") or {}).values():
                if info.get("prompt_loc_en") and info.get("hard_neg_loc_en"):
                    correct.append(info["prompt_loc_en"])
                    wrong.append(info["hard_neg_loc_en"])
                    rows.append(row)
        if correct:
            with autocast():
                correct_embeds = ctx.encode_unit_texts(correct, PROMPT_MAX_LENGTH)
                wrong_embeds = ctx.encode_unit_texts(wrong, PROMPT_MAX_LENGTH)
            image_embeds = features.global_embeds[rows].float()
            margin = (image_embeds * correct_embeds).sum(dim=-1) - (image_embeds * wrong_embeds).sum(dim=-1)
            location_loss = F.softplus(12.0 * (0.10 - margin)).mean()
            loss = loss + cfg.grounding_weight * 0.25 * location_loss
            metrics["loss_loc_hn"] = float(location_loss.item())
        loss.backward()
        return metrics


class CounterfactualObjective:
    """2x2 margin loss on image pairs whose captions differ in one spatial attribute."""

    name = "counterfactual"

    def __init__(self, ctx: DenseAlignmentContext, batches: Iterator[list[dict[str, Any]]]) -> None:
        self.ctx = ctx
        self._batches = batches

    def accumulate(self, step: int) -> dict[str, float]:
        ctx, cfg = self.ctx, self.ctx.config
        batch = next(self._batches)
        pairs = len(batch)
        with autocast():
            features = ctx.encode_images([item["img1"] for item in batch] + [item["img2"] for item in batch])
            text_embeds = ctx.encode_unit_texts(
                [item["text1"] for item in batch] + [item["text2"] for item in batch], PROMPT_MAX_LENGTH
            )
        image_embeds = features.global_embeds.float()
        image_1, image_2 = image_embeds[:pairs], image_embeds[pairs:]
        text_1, text_2 = text_embeds[:pairs], text_embeds[pairs:]
        s11, s12 = (image_1 * text_1).sum(dim=-1), (image_1 * text_2).sum(dim=-1)
        s21, s22 = (image_2 * text_1).sum(dim=-1), (image_2 * text_2).sum(dim=-1)
        # Each image must prefer its own caption and each caption its own image, by a cosine margin of 0.06.
        loss = 0.25 * (
            F.softplus(20.0 * (0.06 - (s11 - s12))).mean()
            + F.softplus(20.0 * (0.06 - (s22 - s21))).mean()
            + F.softplus(20.0 * (0.06 - (s11 - s21))).mean()
            + F.softplus(20.0 * (0.06 - (s22 - s12))).mean()
        )
        (cfg.counterfactual_weight * loss).backward()
        with torch.no_grad():
            all_correct = (s11 > s12) & (s22 > s21) & (s11 > s21) & (s22 > s12)
        return {"loss_cf_2x2": float(loss.item()), "train_cf_2x2_acc": float(all_correct.float().mean().item())}


class SliceReplayObjective:
    """Contrastive and prototype losses on one slice per sampled volume, so the 2D towers keep seeing CT and MRI."""

    name = "slice_replay"

    def __init__(
        self,
        ctx: DenseAlignmentContext,
        batches: Iterator[list[dict[str, Any]]],
        *,
        bhsd_rows: list[dict[str, Any]],
        bhsd_labels: dict[str, dict[str, Any]],
    ) -> None:
        self.ctx = ctx
        self._batches = batches
        self._bhsd_rows = bhsd_rows
        self._bhsd_labels = bhsd_labels

    def accumulate(self, step: int) -> dict[str, float]:
        ctx, cfg = self.ctx, self.ctx.config
        batch = next(self._batches)
        images = []
        for item in batch:
            frames = item["frames"]
            depth = int(frames.shape[0])
            # Slices from the middle half of the volume are the ones the report most likely describes.
            index = ctx.rng.randint(max(0, depth // 4), max(0, (3 * depth) // 4 - 1))
            images.append(Image.fromarray(frames[index].permute(1, 2, 0).numpy()).convert("RGB"))
        metas = [item["meta"] for item in batch]

        dense = cfg.dense_on_slice_replay
        with autocast():
            features = ctx.encode_images(
                images,
                with_layers=dense and ctx.uses_layer_features,
                with_final_tokens=dense and cfg.gram_anchor_weight > 0,
            )
            text_embeds = ctx.encode_unit_texts([item["text"] for item in batch], 192)
        image_embeds = features.global_embeds.float()
        logit_scale = ctx.model.logit_scale.detach()
        loss, _ = ctx.corlip(image_embeds, text_embeds, logit_scale, metas)

        for ontology in VOLUME_ONTOLOGIES:
            pos_prompts, neg_prompts = sample_prototype_prompts(ontology, rng=ctx.rng, multilingual_prob=0.20)
            with torch.no_grad(), autocast():
                proto_pos = ctx.encode_unit_texts(pos_prompts, PROMPT_MAX_LENGTH)
                proto_neg = ctx.encode_unit_texts(neg_prompts, PROMPT_MAX_LENGTH)
            proto_loss, _ = ctx.proto(image_embeds, proto_pos, proto_neg, logit_scale, metas, ontology=ontology)
            loss = loss + 0.35 * proto_loss

        metrics: dict[str, float] = {}
        if dense:
            loss = loss + self._dense_loss(features, metrics)
        if self._bhsd_rows and step % 2 == 0:
            bhsd_loss = self._bhsd_slice_loss()
            if bhsd_loss is not None:
                loss = loss + 0.15 * bhsd_loss
                metrics["loss_bhsd_slice"] = float(bhsd_loss.item())

        (cfg.slice_replay_weight * loss).backward()
        metrics["loss_slice_replay"] = float(loss.item())
        return metrics

    def _dense_loss(self, features: DenseVisionFeatures, metrics: dict[str, float]) -> torch.Tensor:
        ctx, cfg = self.ctx, self.ctx.config
        tokens = features.merged_tokens
        loss = features.global_embeds.sum() * 0.0
        if cfg.anti_sink_weight > 0:
            anti_sink, _ = sharp_anti_sink_loss(tokens, *features.merged_grid_hw)
            loss = loss + 0.50 * cfg.anti_sink_weight * anti_sink
        if cfg.sinder_weight > 0:
            sinder, _ = sinder_layer_loss(
                features.layers, target_layers=tuple(cfg.sinder_layers), max_ratio=cfg.sinder_max_ratio
            )
            loss = loss + cfg.sinder_weight * sinder
        if cfg.self_distill_weight > 0 and ctx.adapters is not None:
            self_distill, cosine = ctx.adapters.l16_distill_loss(
                tokens, features.layers[SELF_DISTILL_LAYER], *features.grid_hw
            )
            loss = loss + cfg.self_distill_weight * self_distill
            metrics["l16_cos_ctmri"] = cosine
        if cfg.gram_anchor_weight > 0:
            gram, stats = gram_anchor_loss(
                features.final_layer_tokens, tokens, features.layers[SELF_DISTILL_LAYER], *features.grid_hw
            )
            loss = loss + cfg.gram_anchor_weight * gram
            metrics["gram_l24_ctmri"] = stats["gram_l24_l16"]
        return loss

    def _bhsd_slice_loss(self) -> torch.Tensor | None:
        """Binary cross-entropy of head-CT slices against prompts for each haemorrhage class."""
        ctx = self.ctx
        sampled = sample_bhsd_labelled_slices(
            self._bhsd_rows, self._bhsd_labels, ctx.rng, n_pos=3, n_neg=3, data_dir=Path(ctx.config.data_root)
        )
        if sampled is None:
            return None
        frames, labels = sampled
        images = [Image.fromarray(frame.permute(1, 2, 0).numpy()).convert("RGB") for frame in frames]
        prompts = [f"Non-contrast head CT slice showing {name.lower()}." for name in HEAD_CT_ICH_CLASSES]
        with torch.no_grad(), autocast():
            class_embeds = ctx.encode_unit_texts(prompts, 48)
        with autocast():
            features = ctx.encode_images(images)
        # Fixed scale and bias turn cosine similarity into a logit centred well below zero for absent classes.
        logits = 15.0 * (features.global_embeds.float() @ class_embeds.t()) - 4.0
        return F.binary_cross_entropy_with_logits(logits, labels.to(ctx.device))


class DeltaObjective:
    """Aligns the difference of two image embeddings with the text that describes the change."""

    name = "delta"

    def __init__(self, ctx: DenseAlignmentContext, batches: Iterator[list[dict[str, Any]]]) -> None:
        self.ctx = ctx
        self._batches = batches
        self._loss = RadDeltaLoss(delta_margin=0.15, cir_weight=0.80, dir_weight=0.50)

    def accumulate(self, step: int) -> dict[str, float]:
        ctx, cfg = self.ctx, self.ctx.config
        batch = next(self._batches)
        pairs = len(batch)
        with autocast():
            features = ctx.encode_images([item["image_a"] for item in batch] + [item["image_b"] for item in batch])
            forward_text = ctx.encode_texts([item["delta_text_ab"] for item in batch], 96).float()
            backward_text = ctx.encode_texts([item["delta_text_ba"] for item in batch], 96).float()
        image_embeds = features.global_embeds.float()
        loss, stats = self._loss(
            image_embeds[:pairs], image_embeds[pairs:], forward_text, backward_text, ctx.model.logit_scale.detach()
        )
        (cfg.delta_weight * loss).backward()
        return {"loss_delta_2d": float(loss.item()), "delta_2d_acc": float(stats["delta_dir_acc"])}


class _MetricMeans:
    """Averages per-chunk scalars into one value per metric."""

    def __init__(self) -> None:
        self._values: dict[str, list[float]] = {}

    def add(self, key: str, value: float) -> None:
        self._values.setdefault(key, []).append(value)

    def means(self) -> dict[str, float]:
        return {key: float(np.mean(values)) for key, values in self._values.items()}
