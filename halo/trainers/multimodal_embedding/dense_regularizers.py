"""Regularizers on the dense tokens of the Clipstral vision tower: border-sink and norm-outlier penalties, Gram
anchoring and adapter distillation against dense teachers, the frozen RAD-DINO teacher, and token diagnostics."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


def _border_mask(grid_h: int, grid_w: int, device: torch.device) -> torch.Tensor:
    """Boolean mask over the row-major tokens of a grid, true on its outermost ring."""
    rows = torch.arange(grid_h, device=device).view(grid_h, 1).expand(grid_h, grid_w)
    cols = torch.arange(grid_w, device=device).view(1, grid_w).expand(grid_h, grid_w)
    return ((rows == 0) | (rows == grid_h - 1) | (cols == 0) | (cols == grid_w - 1)).reshape(-1)


def _pool_2x2_normalized(tokens: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
    """Average-pool (B, grid_h * grid_w, D) tokens 2x2 over their grid and L2-normalize them in float32."""
    grid = tokens.float().transpose(1, 2).reshape(tokens.shape[0], -1, grid_h, grid_w)
    pooled = F.avg_pool2d(grid, kernel_size=2, stride=2)
    return F.normalize(pooled.flatten(2).transpose(1, 2), p=2, dim=-1, eps=1e-6)


def sharp_anti_sink_loss(
    merged_tokens: torch.Tensor,
    grid_h: int,
    grid_w: int,
    *,
    soft_tau: float = 0.10,
    target_border_frac: float = 0.19,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Penalize border tokens that win the per-channel max pooling beyond ``target_border_frac`` of the channels.

    The default target is the border's share of a 20x20 grid (76 of 400 tokens). Raises ``ValueError`` on a grid
    that has no interior or does not match the token count.
    """
    n_tokens = merged_tokens.shape[1]
    if grid_h < 3 or grid_w < 3 or grid_h * grid_w != n_tokens:
        raise ValueError(
            f"sharp_anti_sink_loss needs a grid of at least 3x3 that covers every token, got {grid_h}x{grid_w} "
            f"for {n_tokens} tokens; pass the merged grid of the forward that produced the tokens."
        )

    tokens = merged_tokens.float()
    border = _border_mask(grid_h, grid_w, tokens.device)

    soft_border_frac = F.softmax(tokens / soft_tau, dim=1)[:, border, :].sum(dim=1).mean()
    excess = F.relu(soft_border_frac - target_border_frac)

    # The per-channel margin between border and interior maxima acts only while the border share is above target.
    margin_excess = F.relu(tokens[:, border, :].amax(dim=1) - tokens[:, ~border, :].amax(dim=1) + 0.05).mean()
    gate = (soft_border_frac.detach() > target_border_frac).float()

    loss = 2.0 * excess + 2.0 * excess.pow(2) + 0.5 * gate * margin_excess
    with torch.no_grad():
        border_amax_frac = float(border[tokens.argmax(dim=1)].float().mean().item())
    return loss, {"loss_anti_sink": float(loss.item()), "border_amax_frac": border_amax_frac}


def sinder_layer_loss(
    layers: dict[int, torch.Tensor],
    target_layers: tuple[int, ...],
    max_ratio: float,
) -> tuple[torch.Tensor, float]:
    """Penalize token norms above ``max_ratio`` times their image's median norm in each of ``target_layers``.

    Returns the loss and the largest norm ratio, averaged over images and layers. Raises ``ValueError`` when a
    target layer is absent from ``layers``.
    """
    missing = [index for index in target_layers if index not in layers]
    if missing or not target_layers:
        raise ValueError(
            f"sinder_layer_loss needs a non-empty target_layers with every output present in layers, got "
            f"{list(target_layers)} with {missing} missing; name them in capture_layers of encode_images_dense."
        )
    losses = []
    max_ratios = []
    for index in target_layers:
        norms = layers[index].float().norm(dim=-1)
        median = norms.median(dim=-1, keepdim=True).values.detach().clamp_min(1e-3)
        ratios = norms / median
        losses.append(F.relu(ratios - max_ratio).pow(2).mean())
        with torch.no_grad():
            max_ratios.append(float(ratios.max(dim=-1).values.mean().item()))
    return torch.stack(losses).mean(), float(np.mean(max_ratios))


def gram_anchor_loss(
    final_layer_tokens: torch.Tensor,
    merged_tokens: torch.Tensor,
    layer16_tokens: torch.Tensor,
    grid_h: int,
    grid_w: int,
    *,
    dino_patches_sub: torch.Tensor | None = None,
    cxr_idx: list[int] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Match the token-similarity (Gram) matrix of the 2x2-pooled final-layer tokens to stop-gradient layer 16.

    On the rows ``cxr_idx``, whose RAD-DINO patches are ``dino_patches_sub``, the Gram matrices of the final-layer
    and merged tokens are also matched to the RAD-DINO one.
    """
    final = _pool_2x2_normalized(final_layer_tokens, grid_h, grid_w)
    with torch.no_grad():
        anchor = _pool_2x2_normalized(layer16_tokens.detach(), grid_h, grid_w)
        gram_anchor = torch.bmm(anchor, anchor.transpose(1, 2))

    gram_final = torch.bmm(final, final.transpose(1, 2))
    loss_final_anchor = F.mse_loss(gram_final, gram_anchor)
    total = loss_final_anchor
    stats: dict[str, float] = {"gram_l24_l16": float(loss_final_anchor.detach().item())}

    if dino_patches_sub is not None and cxr_idx:
        with torch.no_grad():
            dino = F.normalize(dino_patches_sub.detach().float(), p=2, dim=-1, eps=1e-6)
            gram_dino = torch.bmm(dino, dino.transpose(1, 2))
        merged = F.normalize(merged_tokens[cxr_idx].float(), p=2, dim=-1, eps=1e-6)
        gram_merged = torch.bmm(merged, merged.transpose(1, 2))
        loss_final_dino = F.mse_loss(gram_final[cxr_idx], gram_dino)
        loss_merged_dino = F.mse_loss(gram_merged, gram_dino)
        total = total + 0.75 * loss_final_dino + 0.50 * loss_merged_dino
        stats["gram_l24_dino"] = float(loss_final_dino.detach().item())
        stats["gram_h_dino"] = float(loss_merged_dino.detach().item())

    return total, stats


@torch.no_grad()
def merged_token_diagnostics(merged_tokens: torch.Tensor, grid_h: int, grid_w: int) -> dict[str, float]:
    """Monitoring values of the layer-normalized merged tokens: their effective rank and the gap between the
    largest border deviation and the 90th-percentile interior deviation from the image's mean token."""
    tokens = merged_tokens.float()
    normed = F.layer_norm(tokens, (tokens.shape[-1],))
    flat = normed.reshape(-1, normed.shape[-1])
    flat = flat - flat.mean(dim=0, keepdim=True)
    # The first 2048 tokens bound the cost of the SVD.
    spectrum = torch.linalg.svdvals(flat[:2048]) ** 2
    spectrum = spectrum / spectrum.sum().clamp_min(1e-12)
    effective_rank = float(torch.exp(-(spectrum * spectrum.clamp_min(1e-12).log()).sum()).item())

    deviation = (normed - normed.mean(dim=1, keepdim=True)).norm(dim=-1)
    border = _border_mask(grid_h, grid_w, tokens.device)
    border_max = float(deviation[:, border].max(dim=1).values.mean().item())
    interior_p90 = float(torch.quantile(deviation[:, ~border], 0.90, dim=1).mean().item())
    return {
        "diag_ln_erank": round(effective_rank, 2),
        "diag_ln_bmax": round(border_max, 2),
        "diag_ln_ip90": round(interior_p90, 2),
        "diag_ln_gap": round(border_max - interior_p90, 2),
    }


class DenseSpatialAdapters(nn.Module):
    """Training-only projections that distill dense teachers into the merged tokens."""

    def __init__(self, vis_dim: int, dino_dim: int) -> None:
        super().__init__()
        self.l16_proj = nn.Linear(vis_dim, vis_dim)
        self.dino_proj = nn.Sequential(
            nn.Linear(vis_dim, vis_dim),
            nn.GELU(),
            nn.Linear(vis_dim, dino_dim),
        )

    def l16_distill_loss(
        self,
        merged_tokens: torch.Tensor,
        layer16_tokens: torch.Tensor,
        grid_h: int,
        grid_w: int,
    ) -> tuple[torch.Tensor, float]:
        """Distill the stop-gradient output of layer 16, the 16th of the tower's 24 blocks, into the merged tokens.

        Returns the loss and the mean cosine between the projected tokens and the 2x2-pooled teacher.
        """
        with torch.no_grad():
            teacher = _pool_2x2_normalized(layer16_tokens.detach(), grid_h, grid_w)
        return self._distill_loss(self.l16_proj, merged_tokens, teacher)

    def dino_distill_loss(
        self,
        merged_tokens: torch.Tensor,
        dino_patches_20x20: torch.Tensor,
    ) -> tuple[torch.Tensor, float]:
        """Distill frozen RAD-DINO patches, resampled to the merged grid, into the merged tokens.

        Returns the loss and the mean cosine between the projected tokens and the teacher.
        """
        teacher = F.normalize(dino_patches_20x20.detach().float(), p=2, dim=-1, eps=1e-6)
        return self._distill_loss(self.dino_proj, merged_tokens, teacher)

    def _distill_loss(
        self,
        projection: nn.Module,
        merged_tokens: torch.Tensor,
        teacher: torch.Tensor,
    ) -> tuple[torch.Tensor, float]:
        """Gram matching on the tokens plus a cosine and smooth-L1 term on their projection, against unit-norm
        ``teacher`` tokens."""
        tokens = merged_tokens.float()
        student = F.normalize(tokens, p=2, dim=-1, eps=1e-6)
        gram_student = torch.bmm(student, student.transpose(1, 2))
        gram_teacher = torch.bmm(teacher, teacher.transpose(1, 2))
        loss_gram = F.mse_loss(gram_student, gram_teacher)

        predicted = F.normalize(projection(tokens), p=2, dim=-1, eps=1e-6)
        cos_sim = (predicted * teacher).sum(dim=-1)
        loss_feat = 0.5 * (1.0 - cos_sim).mean() + 0.5 * F.smooth_l1_loss(predicted, teacher)
        return loss_feat + 2.0 * loss_gram, float(cos_sim.detach().mean().item())


class FrozenRadDINO(nn.Module):
    """Frozen RAD-DINO teacher in bfloat16, loaded from a Hub id or a local directory with its own processor."""

    def __init__(self, model_name_or_path: str, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_name_or_path)
        self.model = AutoModel.from_pretrained(model_name_or_path, dtype=torch.bfloat16).to(device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def encode_patches_20x20(self, images: list[Image.Image]) -> torch.Tensor:
        """Return the patch tokens of ``images`` bilinearly resampled to a 20x20 grid, as (B, 400, D) float32."""
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        with torch.amp.autocast(self.device.type, dtype=torch.bfloat16):
            # Position 0 is the class token.
            patches = self.model(**inputs).last_hidden_state[:, 1:, :].float()
        side = int(round(patches.shape[1] ** 0.5))
        grid = patches.transpose(1, 2).reshape(patches.shape[0], patches.shape[-1], side, side)
        grid = F.interpolate(grid, size=(20, 20), mode="bilinear", align_corners=False)
        return grid.flatten(2).transpose(1, 2)
