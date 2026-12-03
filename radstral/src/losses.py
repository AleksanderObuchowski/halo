"""Contrastive objectives for Radstral:
1. VanillaInfoNCELoss: standard symmetric CLIP/Clipstral InfoNCE baseline.
2. CorLIPPULoss: Assertion-Compatible Soft Targets + Positive-Unlabeled (PU) partial-ontology
   false-negative masking + explicit counterfactual hard-negative margin/contrast.
3. RadDeltaLoss: Pairwise Visual Difference Alignment (radiology PC-CLIP with joint encoder
   updates) + directional antisymmetry + Composed Image Retrieval (CIR) arithmetic loss.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_LOGIT_SCALE = math.log(100.0)


def clamped_scale(logit_scale: torch.Tensor) -> torch.Tensor:
    return logit_scale.float().clamp(max=MAX_LOGIT_SCALE).exp()


def build_corlip_pu_targets(
    metas: list[dict[str, Any]],
    device: torch.device,
    pu_unknown_weight: float = 0.25,
    normal_compat: float = 0.75,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct assertion-compatibility soft target matrix S and negative weight mask W.

    For every batch pair (i, j):
    - Diagonal (i == j) always has S[i, i] = 1.0, W[i, i] = 1.0.
    - Same-ontology clinical pairs (e.g., both NIH14 or both CT-RATE):
        * Compute positive label sets P_i, P_j and explicit normal flags.
        * If both are explicitly Normal / No Finding -> high compatibility S[i, j] = normal_compat
          (fixes the ~67% false-negative collapse identified by CorLIP, Nov 2026!).
        * If P_i and P_j overlap: Jaccard compatibility J = |P_i & P_j| / |P_i | P_j|.
          We set S[i, j] = J and downweight negative repulsion when J > 0.
        * Partial-ontology PU handling: for NIH14 (where unmentioned findings outside the
          labeled set or subtle comorbidities may exist), if P_i is a strict subset of P_j
          (or vice versa) we soften the negative penalty to ``pu_unknown_weight`` instead of 1.0.
    - Cross-ontology / free-text pairs (e.g., ROCOv2):
        * If both share identical non-empty pos_labels, soften false-negative penalty.
        * Otherwise standard negative (S[i, j] = 0, W[i, j] = 1).

    Returns:
        soft_targets: (B, B) row-normalized probability distributions P[i, :]
        neg_weights: (B, B) per-pair logit mask weights in (0, 1] for suppressing false negatives
    """
    bsz = len(metas)
    # Filled element by element, so build on CPU and move once at the end.
    compat = torch.eye(bsz, dtype=torch.float32)
    neg_w = torch.ones((bsz, bsz), dtype=torch.float32)

    onts = [m.get("known_ontology") for m in metas]
    pos_sets = [set(m.get("pos_labels") or []) for m in metas]
    is_norm = [bool(m.get("is_normal", False)) or (len(p) == 0 and o in ("nih14", "ct_rate_18")) for m, p, o in zip(metas, pos_sets, onts)]
    same_patient = [m.get("patient_id") for m in metas]

    for i in range(bsz):
        for j in range(bsz):
            if i == j:
                continue
            # Same patient in batch -> never push apart as hard negative
            if same_patient[i] and same_patient[i] == same_patient[j]:
                compat[i, j] = 0.5 if pos_sets[i] == pos_sets[j] else 0.0
                neg_w[i, j] = 0.25
                continue

            oi, oj = onts[i], onts[j]
            pi, pj = pos_sets[i], pos_sets[j]

            if oi is not None and oi == oj:
                if is_norm[i] and is_norm[j]:
                    compat[i, j] = normal_compat
                    neg_w[i, j] = 0.15
                elif pi and pj:
                    inter = len(pi & pj)
                    union = len(pi | pj)
                    if inter > 0:
                        jacc = inter / union
                        # Strong overlap = soft positive; never hard negative
                        compat[i, j] = 0.85 * jacc
                        neg_w[i, j] = max(0.15, 1.0 - jacc)
                    else:
                        # Different labeled findings under partial ontology (PU):
                        # slightly soften negative weight on NIH14 to respect omission noise
                        if oi == "nih14":
                            neg_w[i, j] = 1.0 - pu_unknown_weight * 0.5
            elif pi and pj:
                inter = len(pi & pj)
                if inter > 0:
                    jacc = inter / len(pi | pj)
                    compat[i, j] = 0.5 * jacc
                    neg_w[i, j] = max(0.3, 1.0 - 0.7 * jacc)

    # Row-normalize soft targets with diagonal emphasis so exact match remains sharpest peak
    soft_targets = compat / compat.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return soft_targets.to(device), neg_w.to(device)


class VanillaInfoNCELoss(nn.Module):
    """Standard symmetric CLIP/Clipstral InfoNCE loss."""

    def forward(
        self,
        vis_embeds: torch.Tensor,
        txt_embeds: torch.Tensor,
        logit_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        scale = clamped_scale(logit_scale)
        logits = scale * (vis_embeds.float() @ txt_embeds.float().t())
        labels = torch.arange(logits.shape[0], device=logits.device)
        loss_v2t = F.cross_entropy(logits, labels)
        loss_t2v = F.cross_entropy(logits.t(), labels)
        loss = 0.5 * (loss_v2t + loss_t2v)
        with torch.no_grad():
            acc = (logits.argmax(dim=-1) == labels).float().mean().item()
            pos_sim = (vis_embeds.float() * txt_embeds.float()).sum(dim=-1).mean().item()
        return loss, {
            "loss_base": loss.item(),
            "batch_acc": acc,
            "pos_cos": pos_sim,
            "logit_scale": scale.item(),
        }


class CorLIPPULoss(nn.Module):
    """CorLIP assertion-compatible soft-target contrastive loss + PU masking + Hard Negatives."""

    def __init__(
        self,
        pu_unknown_weight: float = 0.25,
        normal_compat: float = 0.60,
        hard_neg_weight: float = 0.35,
        hard_neg_margin: float = 0.12,
        soft_target_alpha: float = 0.5,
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
        sim = vis_embeds.float() @ txt_embeds.float().t()  # (B, B)

        soft_p, neg_w = build_corlip_pu_targets(
            metas,
            device=vis_embeds.device,
            pu_unknown_weight=self.pu_unknown_weight,
            normal_compat=self.normal_compat,
        )
        eye = torch.eye(bsz, device=vis_embeds.device, dtype=torch.float32)
        # Blend exact one-hot with CorLIP assertion-compatibility targets
        target_v2t = (1.0 - self.soft_target_alpha) * eye + self.soft_target_alpha * soft_p
        target_t2v = target_v2t  # compatibility is symmetric

        # Apply PU false-negative suppression via log-weight bias on off-diagonal denominator
        # Only where the pair has no positive target mass; otherwise the correction is applied twice.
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
            # Pairwise InfoNCE between true text and counterfactual hard negative + hinge margin
            pair_logits = scale * torch.stack([pos_s, neg_s], dim=-1)
            pair_ce = F.cross_entropy(pair_logits, torch.zeros(pair_logits.shape[0], dtype=torch.long, device=vis_embeds.device))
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
    """Pairwise Visual Difference & Composed Radiology Retrieval Loss.

    Enforces three geometric properties on Clipstral's shared 1024-d space:
    1. Vector-difference alignment (PC-CLIP):
         norm(g(I_B) - g(I_A)) <-> f(T_{A->B})
       with false-negative suppression when two pairs in the batch share the same delta findings.
    2. Directional antisymmetry:
         sim(d_{A->B}, f(T_{A->B})) > sim(d_{B->A}, f(T_{A->B})) + margin
         sim(d_{A->B}, f(T_{A->B})) > sim(d_{A->B}, f(T_{B->A})) + margin
    3. Composed Image Retrieval (CIR) arithmetic:
         norm(g(I_A) + beta * f(T_{A->B})) <-> g(I_B)
       so atlas vector queries ``[patient_scan] + "+ pleural effusion"`` directly retrieve
       clinically matching target cases.
    """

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
        # Pretrained Clipstral logit_scale is ~98.9; cap delta temperature to avoid gradient spikes on difference vectors.
        scale = clamped_scale(logit_scale).clamp(max=self.max_delta_scale)

        # Smoothed normalisation: gradient stays bounded by 1/tau when g(I_B) ~ g(I_A).
        diff = emb_b.float() - emb_a.float()
        diff_ab = diff / (diff.pow(2).sum(dim=-1, keepdim=True) + self.diff_tau**2).sqrt()
        diff_ba = -diff_ab
        t_ab = txt_ab.float()
        t_ba = txt_ba.float()

        # 1. Contrastive alignment of visual difference vector to delta text (both directions)
        # Mask out same-delta-finding collisions in the batch to avoid false negatives!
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

        # 2. Directional antisymmetry loss (pairwise ranking + opposite text rejection)
        pos_ab = (diff_ab * t_ab).sum(dim=-1)
        neg_ab_rev_img = (diff_ba * t_ab).sum(dim=-1)  # = -pos_ab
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

        # 3. Composed Image Retrieval (CIR) arithmetic loss: norm(g(I_A) + beta * f(T_{A->B})) -> g(I_B)
        composed_b = F.normalize(emb_a.float() + self.cir_beta * t_ab, p=2, dim=-1, eps=1e-6)
        composed_a = F.normalize(emb_b.float() + self.cir_beta * t_ba, p=2, dim=-1, eps=1e-6)

        def _same_image_bias(e: torch.Tensor) -> torch.Tensor:
            e = e.detach().float()
            return -1e4 * ((e @ e.t() > 0.999).float() * (1.0 - eye))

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
