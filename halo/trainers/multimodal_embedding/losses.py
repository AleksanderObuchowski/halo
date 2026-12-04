"""Contrastive post-training losses for Radstral: Vanilla InfoNCE, CorLIP-PU, RadDelta, and 2D-to-3D Distillation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_KNOWN_NORMAL_ONTOLOGIES = frozenset({"nih14", "cxr14_rex", "ct_rate_18"})


def clamped_scale(logit_scale: torch.Tensor, max_scale: float = 100.0) -> torch.Tensor:
    """Return exp(logit_scale) clamped to [1.0, max_scale] in float32."""
    return logit_scale.float().exp().clamp(min=1.0, max=max_scale)


def build_corlip_pu_targets(
    metas: list[dict[str, Any]],
    device: torch.device,
    pu_unknown_weight: float = 0.25,
    normal_compat: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build CPU-constructed assertion-compatible soft targets and PU false-negative suppression weights."""
    bsz = len(metas)
    compat = torch.eye(bsz, dtype=torch.float32)
    neg_w = torch.ones((bsz, bsz), dtype=torch.float32)

    onts = [m.get("known_ontology") for m in metas]
    pos_sets = [set(m.get("pos_labels") or []) for m in metas]
    is_norm = [
        bool(m.get("is_normal", False)) or (len(p) == 0 and o in _KNOWN_NORMAL_ONTOLOGIES)
        for m, p, o in zip(metas, pos_sets, onts, strict=True)
    ]
    same_patient = [m.get("patient_id") for m in metas]

    for i in range(bsz):
        for j in range(bsz):
            if i == j:
                continue
            if same_patient[i] and same_patient[i] == same_patient[j]:
                compat[i, j] = 0.5 if pos_sets[i] == pos_sets[j] else 0.0
                neg_w[i, j] = 0.25
                continue

            oi, oj = onts[i], onts[j]
            pi, pj = pos_sets[i], pos_sets[j]

            same_ont = (oi is not None and oi == oj) or (oi in ("nih14", "cxr14_rex") and oj in ("nih14", "cxr14_rex"))
            if same_ont:
                if is_norm[i] and is_norm[j]:
                    compat[i, j] = normal_compat
                    neg_w[i, j] = 0.15
                elif pi and pj:
                    inter = len(pi & pj)
                    union = len(pi | pj)
                    if inter > 0:
                        jacc = inter / union
                        compat[i, j] = 0.85 * jacc
                        neg_w[i, j] = max(0.15, 1.0 - jacc)
                    elif oi in ("nih14", "cxr14_rex"):
                        neg_w[i, j] = 1.0 - pu_unknown_weight * 0.5
            elif pi and pj:
                inter = len(pi & pj)
                if inter > 0:
                    jacc = inter / len(pi | pj)
                    compat[i, j] = 0.5 * jacc
                    neg_w[i, j] = max(0.3, 1.0 - 0.7 * jacc)

    soft_targets = compat / compat.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return soft_targets.to(device), neg_w.to(device)


class VanillaInfoNCELoss(nn.Module):
    """Standard symmetric CLIP/Clipstral InfoNCE contrastive loss."""

    def forward(
        self,
        vis_embeds: torch.Tensor,
        txt_embeds: torch.Tensor,
        logit_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        bsz = vis_embeds.shape[0]
        scale = clamped_scale(logit_scale)
        logits = scale * (vis_embeds.float() @ txt_embeds.float().t())
        labels = torch.arange(bsz, device=vis_embeds.device)
        loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
        with torch.no_grad():
            acc = (logits.argmax(dim=-1) == labels).float().mean().item()
            pos_cos = (vis_embeds.float() * txt_embeds.float()).sum(dim=-1).mean().item()
        return loss, {
            "loss_base": loss.item(),
            "batch_acc": acc,
            "pos_cos": pos_cos,
            "logit_scale": scale.item(),
        }


class CorLIPPULoss(nn.Module):
    """Assertion-compatible soft contrastive loss with PU false-negative suppression and hard negatives."""

    def __init__(
        self,
        pu_unknown_weight: float = 0.25,
        normal_compat: float = 0.25,
        hard_neg_weight: float = 0.30,
        hard_neg_margin: float = 0.15,
        soft_target_alpha: float = 0.35,
    ) -> None:
        super().__init__()
        self.pu_unknown_weight = pu_unknown_weight
        self.normal_compat = normal_compat
        self.hard_neg_weight = hard_neg_weight
        self.hard_neg_margin = hard_neg_margin
        self.soft_target_alpha = soft_target_alpha

    def forward(
        self,
        vis_embeds: torch.Tensor,
        txt_embeds: torch.Tensor,
        logit_scale: torch.Tensor,
        metas: list[dict[str, Any]],
        hard_neg_embeds: torch.Tensor | None = None,
        hard_neg_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        bsz = vis_embeds.shape[0]
        scale = clamped_scale(logit_scale)
        sim = vis_embeds.float() @ txt_embeds.float().t()

        soft_p, neg_w = build_corlip_pu_targets(
            metas,
            device=vis_embeds.device,
            pu_unknown_weight=self.pu_unknown_weight,
            normal_compat=self.normal_compat,
        )
        eye = torch.eye(bsz, device=vis_embeds.device, dtype=torch.float32)
        target_v2t = (1.0 - self.soft_target_alpha) * eye + self.soft_target_alpha * soft_p
        target_t2v = target_v2t

        log_w = torch.log(neg_w.clamp_min(1e-4)).masked_fill(soft_p > 0, 0.0)
        logits_v2t = scale * sim + log_w * (1.0 - eye)
        logits_t2v = scale * sim.t() + log_w.t() * (1.0 - eye)

        loss_v2t = -(target_v2t * F.log_softmax(logits_v2t, dim=-1)).sum(dim=-1).mean()
        loss_t2v = -(target_t2v * F.log_softmax(logits_t2v, dim=-1)).sum(dim=-1).mean()
        loss_corlip = 0.5 * (loss_v2t + loss_t2v)

        loss_hn = torch.tensor(0.0, device=vis_embeds.device)
        hn_gap = 0.0
        if hard_neg_embeds is not None and hard_neg_mask is not None and hard_neg_mask.any():
            valid = hard_neg_mask.bool()
            pos_s = (vis_embeds[valid].float() * txt_embeds[valid].float()).sum(dim=-1)
            neg_s = (vis_embeds[valid].float() * hard_neg_embeds[valid].float()).sum(dim=-1)
            pair_logits = scale * torch.stack([pos_s, neg_s], dim=-1)
            pair_ce = F.cross_entropy(
                pair_logits, torch.zeros(pair_logits.shape[0], dtype=torch.long, device=vis_embeds.device)
            )
            hinge = F.relu(self.hard_neg_margin - (pos_s - neg_s)).mean()
            loss_hn = 0.5 * pair_ce + 2.0 * hinge
            with torch.no_grad():
                hn_gap = (pos_s - neg_s).mean().item()

        total = loss_corlip + self.hard_neg_weight * loss_hn
        with torch.no_grad():
            labels = torch.arange(bsz, device=vis_embeds.device)
            acc = (sim.argmax(dim=-1) == labels).float().mean().item()
            pos_cos = sim.diag().mean().item()

        return total, {
            "loss_corlip": loss_corlip.item(),
            "loss_hn": loss_hn.item(),
            "hn_gap": hn_gap,
            "batch_acc": acc,
            "pos_cos": pos_cos,
            "logit_scale": scale.item(),
        }


class RadDeltaLoss(nn.Module):
    """Pairwise Visual Difference (PC-CLIP), Directional Antisymmetry, and Composed Image Retrieval (CIR) loss."""

    def __init__(
        self,
        delta_margin: float = 0.15,
        cir_weight: float = 0.4,
        dir_weight: float = 0.5,
        cir_beta: float = 0.45,
        diff_tau: float = 0.1,
        max_delta_scale: float = 30.0,
    ) -> None:
        super().__init__()
        self.delta_margin = delta_margin
        self.cir_weight = cir_weight
        self.dir_weight = dir_weight
        self.cir_beta = cir_beta
        self.diff_tau = diff_tau
        self.max_delta_scale = max_delta_scale

    def forward(
        self,
        emb_a: torch.Tensor,
        emb_b: torch.Tensor,
        txt_ab: torch.Tensor,
        txt_ba: torch.Tensor,
        logit_scale: torch.Tensor,
        delta_keys: list[str] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        bsz = emb_a.shape[0]
        scale = clamped_scale(logit_scale).clamp(max=self.max_delta_scale)

        diff = emb_b.float() - emb_a.float()
        diff_ab = diff / (diff.pow(2).sum(dim=-1, keepdim=True) + self.diff_tau**2).sqrt()
        diff_ba = -diff_ab
        t_ab = txt_ab.float()
        t_ba = txt_ba.float()

        eye = torch.eye(bsz, device=emb_a.device, dtype=torch.float32)
        if delta_keys is not None:
            same_key = torch.zeros((bsz, bsz), dtype=torch.float32)
            for i in range(bsz):
                for j in range(bsz):
                    if i != j and delta_keys[i] == delta_keys[j]:
                        same_key[i, j] = 1.0
            fn_bias = -1e4 * same_key.to(emb_a.device)
        else:
            fn_bias = torch.zeros((bsz, bsz), device=emb_a.device, dtype=torch.float32)

        labels = torch.arange(bsz, device=emb_a.device)
        logits_ab = scale * (diff_ab @ t_ab.t()) + fn_bias
        logits_ba = scale * (diff_ba @ t_ba.t()) + fn_bias
        loss_delta_nce = 0.25 * (
            F.cross_entropy(logits_ab, labels)
            + F.cross_entropy(logits_ab.t(), labels)
            + F.cross_entropy(logits_ba, labels)
            + F.cross_entropy(logits_ba.t(), labels)
        )

        pos_ab = (diff_ab * t_ab).sum(dim=-1)
        neg_ab_rev_img = (diff_ba * t_ab).sum(dim=-1)
        neg_ab_rev_txt = (diff_ab * t_ba).sum(dim=-1)

        pos_ba = (diff_ba * t_ba).sum(dim=-1)
        neg_ba_rev_txt = (diff_ba * t_ab).sum(dim=-1)

        dir_logits_ab = scale * torch.stack([pos_ab, neg_ab_rev_img, neg_ab_rev_txt], dim=-1)
        dir_logits_ba = scale * torch.stack([pos_ba, -pos_ba, neg_ba_rev_txt], dim=-1)
        zeros = torch.zeros(bsz, dtype=torch.long, device=emb_a.device)
        loss_dir = 0.5 * (F.cross_entropy(dir_logits_ab, zeros) + F.cross_entropy(dir_logits_ba, zeros))
        loss_dir = loss_dir + (
            F.relu(self.delta_margin - (pos_ab - neg_ab_rev_txt)).mean()
            + F.relu(self.delta_margin - (pos_ba - neg_ba_rev_txt)).mean()
        )

        composed_b = F.normalize(emb_a.float() + self.cir_beta * t_ab, p=2, dim=-1, eps=1e-6)
        composed_a = F.normalize(emb_b.float() + self.cir_beta * t_ba, p=2, dim=-1, eps=1e-6)

        def _same_image_bias(emb: torch.Tensor) -> torch.Tensor:
            detached = emb.detach().float()
            return -1e4 * ((detached @ detached.t() > 0.999).float() * (1.0 - eye))

        cir_logits_b = scale * (composed_b @ emb_b.float().t()) + _same_image_bias(emb_b)
        cir_logits_a = scale * (composed_a @ emb_a.float().t()) + _same_image_bias(emb_a)
        loss_cir = 0.5 * (F.cross_entropy(cir_logits_b, labels) + F.cross_entropy(cir_logits_a, labels))

        total = loss_delta_nce + self.dir_weight * loss_dir + self.cir_weight * loss_cir

        with torch.no_grad():
            dir_acc = (pos_ab > neg_ab_rev_img).float().mean().item()
            txt_dir_acc = (pos_ab > neg_ab_rev_txt).float().mean().item()
            cir_r1 = (cir_logits_b.argmax(dim=-1) == labels).float().mean().item()

        return total, {
            "loss_delta_nce": loss_delta_nce.item(),
            "loss_delta_dir": loss_dir.item(),
            "loss_cir": loss_cir.item(),
            "delta_dir_acc": dir_acc,
            "delta_txt_acc": txt_dir_acc,
            "cir_batch_r1": cir_r1,
        }


class Video2DTo3DDistillLoss(nn.Module):
    """Align native 3D Video-RoPE volume embeddings with a stop-grad 2D slice-mean semantic anchor."""

    def forward(
        self,
        vol_embeds: torch.Tensor,
        slice_mean_embeds: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        v = F.normalize(vol_embeds.float(), p=2, dim=-1, eps=1e-6)
        t = F.normalize(slice_mean_embeds.detach().float(), p=2, dim=-1, eps=1e-6)
        cos = (v * t).sum(dim=-1)
        loss = (1.0 - cos).mean()
        return loss, {
            "loss_3d_distill": loss.item(),
            "cos_3d_2d": cos.mean().item(),
        }
