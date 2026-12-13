"""Dense features of the Clipstral vision tower: one forward that returns the global embedding together with the
merged token grid, the per-token embeddings and the outputs of selected blocks."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


@dataclass(frozen=True)
class DenseVisionFeatures:
    """Outputs of one vision forward: token tensors keep the tower's dtype, embeddings are float32 and unit-norm."""

    global_embeds: torch.Tensor  # (B, P), projection of the max-pooled merged tokens
    merged_tokens: torch.Tensor  # (B, mh * mw, D), normalized tokens after the patch merger
    merged_mean: torch.Tensor  # (B, D), mean of the merged tokens
    patch_embeds: torch.Tensor  # (B, mh * mw, P), projection of every merged token
    layers: dict[int, torch.Tensor]  # 1-based block index -> (B, h * w, D) block output
    grid_hw: tuple[int, int]
    merged_grid_hw: tuple[int, int]
    final_layer_tokens: torch.Tensor | None  # (B, h * w, D), normalized output of the last block


def square_images(images: list[Image.Image], size: int) -> list[Image.Image]:
    """Return ``images`` bicubically resized to ``size`` x ``size``; an image already that size is passed through."""
    return [im if im.size == (size, size) else im.resize((size, size), Image.Resampling.BICUBIC) for im in images]


def precompute_rope_freqs_2d(vision_model: nn.Module, grid_h: int, grid_w: int, device: torch.device) -> torch.Tensor:
    """Return the tower's 2D RoPE table for a ``grid_h`` x ``grid_w`` patch grid.

    The tower is Hub remote code, so ``precompute_freqs_cis_2d`` is read from the module that defines its class.
    """
    remote_module = sys.modules[type(vision_model).__module__]
    config = vision_model.config
    return remote_module.precompute_freqs_cis_2d(
        config.vision_head_dim, grid_h, grid_w, config.vision_rope_theta, device
    )


def encode_images_dense(
    model: nn.Module,
    processor: Any,
    images: list[Image.Image],
    device: torch.device,
    *,
    capture_layers: tuple[int, ...] = (),
    image_size: int,
    return_final_layer_tokens: bool = False,
) -> DenseVisionFeatures:
    """Run one gradient-enabled vision forward over ``images`` squared to ``image_size``.

    ``capture_layers`` names the blocks, counted from 1, whose outputs are returned in ``layers``.
    """
    # The keep-ratio processor returns one (3, H, W) tensor per image; squared inputs make them stackable.
    pixels = torch.stack(processor(images=square_images(images, image_size), return_tensors="pt")["pixel_values"])
    pixels = pixels.to(device, dtype=torch.bfloat16, non_blocking=True)

    vision_model = model.vision_model
    x = vision_model.patch_conv(pixels.to(vision_model.patch_conv.weight.dtype))
    grid_h, grid_w = int(x.shape[-2]), int(x.shape[-1])
    x = vision_model.ln_pre(x.flatten(2).transpose(1, 2))
    freqs = precompute_rope_freqs_2d(vision_model, grid_h, grid_w, x.device)

    captured: dict[int, torch.Tensor] = {}
    for index, layer in enumerate(vision_model.layers, start=1):
        x = layer(x, freqs, is_causal=False)
        if index in capture_layers:
            captured[index] = x

    final_layer_tokens = vision_model.pre_mm_projector_norm(x)
    merged_tokens = vision_model.contrastive_pre_norm(vision_model.patch_merger(final_layer_tokens, grid_h, grid_w))
    merge = vision_model.spatial_merge_size

    projection = vision_model.visual_projection
    global_embeds = F.normalize(projection(merged_tokens.amax(dim=1)).float(), p=2, dim=-1, eps=1e-6)
    patch_embeds = F.normalize(projection(merged_tokens).float(), p=2, dim=-1, eps=1e-6)
    merged_mean = F.normalize(merged_tokens.float().mean(dim=1), p=2, dim=-1, eps=1e-6)
    return DenseVisionFeatures(
        global_embeds=global_embeds,
        merged_tokens=merged_tokens,
        merged_mean=merged_mean,
        patch_embeds=patch_embeds,
        layers=captured,
        grid_hw=(grid_h, grid_w),
        merged_grid_hw=(grid_h // merge, grid_w // merge),
        final_layer_tokens=final_layer_tokens if return_final_layer_tokens else None,
    )
