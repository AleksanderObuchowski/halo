"""Clipstral volume features with the 2D vision tower frozen and the temporal encoder trainable."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.trainers.multimodal_embedding.clipstral import encode_texts, normalize_video_uint8_to_clipstral

# State-dict prefix of the temporal encoder, the only part of the model the temporal alignment stage trains.
TEMPORAL_ENCODER_PREFIX = "temporal_encoder."


@dataclass(frozen=True)
class TemporalVolumeFeatures:
    """Float32 features of ``B`` volumes of ``T`` slices, unit-norm except ``token_std``; ``P`` is the projection
    width and ``D`` the token width. The ``frozen_`` fields read the 2D tower alone and carry no gradient."""

    # Projection of the temporal tokens max-pooled over the whole volume, (B, P).
    volume_embeds: torch.Tensor
    # Projection of the temporal tokens mean-pooled over the whole volume, (B, P).
    volume_mean_embeds: torch.Tensor
    # Projection of the temporal tokens max-pooled within each slice, (B, T, P).
    slice_embeds: torch.Tensor
    # Projection of the 2D tokens max-pooled within each slice, (B, T, P).
    frozen_slice_embeds: torch.Tensor
    # Mean of the temporal tokens over the whole volume, (B, D).
    volume_token_mean: torch.Tensor
    # Mean of the temporal tokens within each slice, (B, T, D).
    slice_token_mean: torch.Tensor
    # Mean of the 2D tokens over the whole volume, (B, D).
    frozen_volume_token_mean: torch.Tensor
    # Mean of the 2D tokens within each slice, (B, T, D).
    frozen_slice_token_mean: torch.Tensor
    # Per-dimension standard deviation of a volume's temporal tokens, averaged over dimensions and volumes, scalar.
    token_std: torch.Tensor


def _unit(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, p=2, dim=-1, eps=1e-6)


def prepare_video_frames(frames_u8: torch.Tensor, image_size: int) -> torch.Tensor:
    """Normalise uint8 volumes ``(B, T, C, H, W)`` with the Clipstral statistics, resize every slice to
    ``image_size`` and return bfloat16."""
    batch, depth, channels, height, width = frames_u8.shape
    frames = normalize_video_uint8_to_clipstral(frames_u8.reshape(batch * depth, channels, height, width))
    if (height, width) != (image_size, image_size):
        frames = F.interpolate(
            frames, size=(image_size, image_size), mode="bilinear", align_corners=False, antialias=True
        )
    return frames.reshape(batch, depth, channels, image_size, image_size).to(torch.bfloat16)


@torch.no_grad()
def encode_texts_frozen(
    model: nn.Module, tokenizer: Any, texts: list[str], device: torch.device, *, max_length: int
) -> torch.Tensor:
    """Unit-norm float32 text embeddings ``(N, P)``, computed without gradients."""
    return _unit(encode_texts(model, tokenizer, texts, device, max_length=max_length).float())


def forward_frozen_2d_temporal(model: nn.Module, frames: torch.Tensor) -> TemporalVolumeFeatures:
    """Encode normalised volumes ``(B, T, C, H, W)``: the 2D tower runs without gradients and only
    ``model.temporal_encoder`` receives them. Volumes are encoded one at a time."""
    depth = frames.shape[1]
    vision = model.vision_model
    volume_embeds, volume_mean_embeds, slice_embeds, frozen_slice_embeds = [], [], [], []
    volume_token_means, slice_token_means, frozen_volume_token_means, frozen_slice_token_means = [], [], [], []
    token_stds = []

    for volume in frames:
        with torch.no_grad():
            patches, grid_h, grid_w = vision.encode_patches(volume)
            tokens_per_slice = grid_h * grid_w
            frozen_tokens = vision.contrastive_pre_norm(patches)
            frozen_by_slice = frozen_tokens.reshape(depth, tokens_per_slice, -1)
            frozen_slice_embeds.append(_unit(vision.visual_projection(frozen_by_slice.amax(dim=1)).float()))
            frozen_slice_token_means.append(_unit(frozen_by_slice.float().mean(dim=1)))
            frozen_volume_token_means.append(
                _unit(frozen_tokens.reshape(depth * tokens_per_slice, -1).float().mean(dim=0))
            )

        tokens = vision.contrastive_pre_norm(model.temporal_encoder(patches.detach(), grid_h, grid_w))
        flat_tokens = tokens.reshape(depth * tokens_per_slice, -1)
        token_stds.append(flat_tokens.float().std(dim=0, unbiased=False).mean())

        by_slice = tokens.reshape(depth, tokens_per_slice, -1)
        slice_embeds.append(_unit(vision.visual_projection(by_slice.amax(dim=1)).float()))
        slice_token_means.append(_unit(by_slice.float().mean(dim=1)))

        pooled_mean = flat_tokens.mean(dim=0)
        volume_embeds.append(_unit(vision.visual_projection(flat_tokens.amax(dim=0)).float()))
        volume_mean_embeds.append(_unit(vision.visual_projection(pooled_mean).float()))
        volume_token_means.append(_unit(pooled_mean.float()))

    return TemporalVolumeFeatures(
        volume_embeds=torch.stack(volume_embeds, dim=0),
        volume_mean_embeds=torch.stack(volume_mean_embeds, dim=0),
        slice_embeds=torch.stack(slice_embeds, dim=0),
        frozen_slice_embeds=torch.stack(frozen_slice_embeds, dim=0),
        volume_token_mean=torch.stack(volume_token_means, dim=0),
        slice_token_mean=torch.stack(slice_token_means, dim=0),
        frozen_volume_token_mean=torch.stack(frozen_volume_token_means, dim=0),
        frozen_slice_token_mean=torch.stack(frozen_slice_token_means, dim=0),
        token_std=torch.stack(token_stds).mean(),
    )
