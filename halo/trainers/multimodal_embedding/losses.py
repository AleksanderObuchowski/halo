"""Contrastive post-training losses for Radstral: Vanilla InfoNCE, CorLIP-PU, RadDelta, and 2D-to-3D Distillation."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def clamped_scale(logit_scale: torch.Tensor, max_scale: float = 100.0) -> torch.Tensor:
    """Return exp(logit_scale) clamped to [1.0, max_scale] in float32."""
    return logit_scale.float().exp().clamp(min=1.0, max=max_scale)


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
            "loss_infonce": loss.item(),
            "batch_acc": acc,
            "pos_cos": pos_cos,
            "logit_scale": scale.item(),
        }


def build_corlip_pu_targets(
    metas: list[dict[str, Any]],
    device: torch.device,
    pu_unknown_weight: float = 0.25,
    normal_compat: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build assertion-compatible soft targets and PU false-negative suppression weights."""
    bsz = len(metas)
    compat = torch.eye(bsz, device=device, dtype=torch.float32)
    neg_weight = torch.ones((bsz, bsz), device=device, dtype=torch.float32)

    pos_sets = [frozenset(m.get("pos_labels") or ()) for m in metas]
    ontologies = [m.get("known_ontology") for m in metas]
    patients = [m.get("patient_id") for m in metas]
    is_normal = [bool(m.get("is_normal", False)) for m in metas]

    for i in range(bsz):
        for j in range(bsz):
            if i == j:
                continue
            same_patient = patients[i] is not None and patients[i] == patients[j]
            pi, pj = pos_sets[i], pos_sets[j]
            same_ont = ontologies[i] is not None and ontologies[i] == ontologies[j]

            if pi and pj:
                inter = len(pi & pj)
                union = len(pi | pj)
                jacc = inter / union
                if jacc > 0.0:
                    compat[i, j] = max(compat[i, j].item(), jacc * (0.9 if same_patient else 0.7))
                    neg_weight[i, j] = min(neg_weight[i, j].item(), max(0.05, 1.0 - jacc))
                elif not same_ont:
                    neg_weight[i, j] = pu_unknown_weight
            elif is_normal[i] and is_normal[j]:
                compat[i, j] = max(compat[i, j].item(), normal_compat)
                neg_weight[i, j] = max(0.15, 1.0 - normal_compat)
            elif is_normal[i] != is_normal[j]:
                if not same_ont:
                    neg_weight[i, j] = pu_unknown_weight
            elif same_patient:
                compat[i, j] = max(compat[i, j].item(), 0.35)
                neg_weight[i, j] = 0.3
            elif not same_ont:
                neg_weight[i, j] = pu_unknown_weight

    row_sums = compat.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    soft_p = compat / row_sums
    return soft_p, neg_weight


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

        sim_ab = diff_ab @ t_ab.t()
        sim_ba = diff_ba @ t_ba.t()

        mask = torch.zeros((bsz, bsz), device=emb_a.device, dtype=torch.bool)
        if delta_keys is not None:
            for i in range(bsz):
                for j in range(bsz):
                    if i != j and delta_keys[i] == delta_keys[j]:
                        mask[i, j] = True

        neg_bias = torch.zeros((bsz, bsz), device=emb_a.device, dtype=torch.float32)
        neg_bias = neg_bias.masked_fill(mask, math.log(0.1))

        labels = torch.arange(bsz, device=emb_a.device)
        loss_diff_ab = 0.5 * (
            F.cross_entropy(scale * sim_ab + neg_bias, labels)
            + F.cross_entropy(scale * sim_ab.t() + neg_bias.t(), labels)
        )
        loss_diff_ba = 0.5 * (
            F.cross_entropy(scale * sim_ba + neg_bias, labels)
            + F.cross_entropy(scale * sim_ba.t() + neg_bias.t(), labels)
        )
        loss_diff = 0.5 * (loss_diff_ab + loss_diff_ba)

        s_pos = (diff_ab * t_ab).sum(dim=-1)
        s_rev_vis = (diff_ba * t_ab).sum(dim=-1)
        s_rev_txt = (diff_ab * t_ba).sum(dim=-1)
        loss_dir = (
            F.relu(self.delta_margin - (s_pos - s_rev_vis)).mean()
            + F.relu(self.delta_margin - (s_pos - s_rev_txt)).mean()
        )

        q_cir = F.normalize(emb_a.float() + self.cir_beta * t_ab, p=2, dim=-1, eps=1e-6)
        cir_logits = scale * (q_cir @ emb_b.float().t())
        with torch.no_grad():
            eb_sim = emb_b.float() @ emb_b.float().t()
            dup_b = (eb_sim > 0.995) & (~torch.eye(bsz, device=emb_a.device, dtype=torch.bool))
        cir_logits = cir_logits.masked_fill(dup_b, -1e4)
        loss_cir = F.cross_entropy(cir_logits, labels)

        total = loss_diff + self.dir_weight * loss_dir + self.cir_weight * loss_cir

        with torch.no_grad():
            dir_acc = (s_pos > s_rev_vis).float().mean().item()
            txt_acc = (s_pos > s_rev_txt).float().mean().item()
            cir_acc = (cir_logits.argmax(dim=-1) == labels).float().mean().item()

        return total, {
            "loss_delta_diff": loss_diff.item(),
            "loss_delta_dir": loss_dir.item(),
            "loss_cir": loss_cir.item(),
            "delta_dir_acc": dir_acc,
            "delta_txt_acc": txt_acc,
            "cir_batch_r1": cir_acc,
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
