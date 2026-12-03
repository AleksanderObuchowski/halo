"""Unified, deterministic radiology evaluation suite for Radstral.

Supports:
- Clipstral (base, fine-tuned checkpoint, or WiSE-FT interpolation against base)
- MedSigLIP (`google/medsiglip-448`)
- BiomedCLIP (`hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`)

Evaluates:
1. NIH ChestX-ray14 (2D CXR):
   - Zero-Shot Macro AUROC (14 pathologies, positive-vs-negative prompt ensemble)
   - Sick-vs-Sick Zero-Shot Macro AUROC (restricted to abnormal patients with >=1 finding)
   - Linear Probe 5-fold Patient-Grouped CV Macro AUROC on frozen embeddings
2. RadDelta (2D Pairwise Visual Differences & Composed Radiology Retrieval):
   - Pairwise Difference Direction Accuracy (overall, sick_vs_sick, normal_vs_sick)
   - Pairwise Text Antisymmetry Accuracy (sim(d_ab, T_ab) > sim(d_ab, T_ba))
   - Composed Image Retrieval (CIR): exact-image R@1/R@5/R@10 and Clinical Label-Set Match@5
3. ROCOv2 (2D Multi-Modality Radiology Report Retrieval):
   - Image-to-Text and Text-to-Image R@1 / R@5 / R@10
4. CT-RATE (3D Chest CT):
   - Zero-Shot 18-class Macro AUROC (native 3D Video-RoPE for Clipstral vs 2D mean-slice pooling)
   - 3D Report Retrieval (I2T / T2I R@1 / R@5 / R@10)
   - 3D RadDelta Pairwise Difference Accuracy
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from tqdm import tqdm

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `python src/eval_suite.py`

from src.clipstral_utils import (
    CLIPSTRAL_REPO,
    apply_wise_ft_inplace,
    load_clipstral,
    normalize_video_uint8_to_clipstral,
)

NIH14_CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
]

NIH14_PROMPTS: dict[str, tuple[list[str], list[str]]] = {
    "Atelectasis": (
        ["chest radiograph showing atelectasis", "pulmonary atelectasis on chest x-ray", "lung collapse or atelectasis"],
        ["chest radiograph with no atelectasis", "clear lungs without atelectasis", "normal chest x-ray"],
    ),
    "Cardiomegaly": (
        ["chest radiograph showing cardiomegaly", "enlarged cardiac silhouette on chest x-ray", "enlarged heart cardiomegaly"],
        ["chest radiograph with normal heart size", "no cardiomegaly on chest x-ray", "normal cardiac silhouette"],
    ),
    "Consolidation": (
        ["chest radiograph showing pulmonary consolidation", "airspace consolidation on chest x-ray", "lobar lung consolidation"],
        ["chest radiograph with no consolidation", "clear lungs without airspace consolidation", "normal chest x-ray"],
    ),
    "Edema": (
        ["chest radiograph showing pulmonary edema", "vascular congestion and pulmonary edema on chest x-ray", "interstitial pulmonary edema"],
        ["chest radiograph with no pulmonary edema", "no pulmonary vascular congestion", "normal chest x-ray"],
    ),
    "Effusion": (
        ["chest radiograph showing pleural effusion", "pleural fluid accumulation on chest x-ray", "blunting of costophrenic angle from pleural effusion"],
        ["chest radiograph with no pleural effusion", "clear costophrenic angles without effusion", "normal chest x-ray"],
    ),
    "Emphysema": (
        ["chest radiograph showing pulmonary emphysema", "hyperinflated lungs consistent with emphysema", "emphysema on chest x-ray"],
        ["chest radiograph with no emphysema", "normal lung volumes without emphysema", "normal chest x-ray"],
    ),
    "Fibrosis": (
        ["chest radiograph showing pulmonary fibrosis", "interstitial lung fibrosis and reticular opacities", "lung fibrosis on chest x-ray"],
        ["chest radiograph with no pulmonary fibrosis", "clear lung parenchyma without fibrosis", "normal chest x-ray"],
    ),
    "Hernia": (
        ["chest radiograph showing hiatal hernia", "diaphragmatic or hiatal hernia on chest x-ray", "retrocardiac hiatal hernia"],
        ["chest radiograph with no hiatal hernia", "normal diaphragm without hernia", "normal chest x-ray"],
    ),
    "Infiltration": (
        ["chest radiograph showing pulmonary infiltration", "lung parenchymal infiltrate on chest x-ray", "patchy pulmonary infiltrates"],
        ["chest radiograph with no pulmonary infiltration", "clear lungs without infiltrates", "normal chest x-ray"],
    ),
    "Mass": (
        ["chest radiograph showing a lung mass", "pulmonary mass lesion on chest x-ray", "large thoracic mass"],
        ["chest radiograph with no lung mass", "no focal pulmonary mass lesion", "normal chest x-ray"],
    ),
    "Nodule": (
        ["chest radiograph showing a pulmonary nodule", "solitary or multiple lung nodules on chest x-ray", "focal nodular opacity in the lung"],
        ["chest radiograph with no pulmonary nodule", "no lung nodules identified", "normal chest x-ray"],
    ),
    "Pleural_Thickening": (
        ["chest radiograph showing pleural thickening", "apical or focal pleural thickening on chest x-ray", "thickened pleura"],
        ["chest radiograph with no pleural thickening", "normal thin pleura", "normal chest x-ray"],
    ),
    "Pneumonia": (
        ["chest radiograph showing pneumonia", "infectious pneumonia airspace opacity on chest x-ray", "pulmonary infection pneumonia"],
        ["chest radiograph with no pneumonia", "no evidence of pneumonia", "normal chest x-ray"],
    ),
    "Pneumothorax": (
        ["chest radiograph showing pneumothorax", "collapsed lung with pleural air pneumothorax", "pneumothorax on chest x-ray"],
        ["chest radiograph with no pneumothorax", "no pleural air and fully expanded lungs", "normal chest x-ray"],
    ),
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class BaseEncoderWrapper:
    name: str = "base"

    def encode_texts(self, texts: list[str], batch_size: int = 128) -> torch.Tensor:
        raise NotImplementedError

    def encode_images(self, image_paths: list[Path], batch_size: int = 64) -> torch.Tensor:
        raise NotImplementedError

    def encode_volumes_3d(self, npz_paths: list[Path], batch_size: int = 8, mode: str = "3d") -> torch.Tensor:
        raise NotImplementedError


class ClipstralWrapper(BaseEncoderWrapper):
    def __init__(
        self,
        checkpoint: str = CLIPSTRAL_REPO,
        device: str = "cuda",
        image_size: int = 448,
        wise_alpha: float | None = None,
        base_repo: str = CLIPSTRAL_REPO,
    ) -> None:
        self.device = torch.device(device)
        self.image_size = image_size
        self.name = f"clipstral:{Path(checkpoint).name}" if checkpoint != CLIPSTRAL_REPO else "clipstral:base"
        self.model, self.tokenizer, self.processor = load_clipstral(
            checkpoint,
            device=self.device,
            dtype=torch.bfloat16,
            gradient_checkpointing=False,
        )
        if wise_alpha is not None and checkpoint != base_repo:
            base_model, _, _ = load_clipstral(base_repo, device="cpu", dtype=torch.float32)
            ft_sd = {k: v.detach().cpu() for k, v in self.model.named_parameters()}
            base_sd = {k: v.detach().cpu() for k, v in base_model.named_parameters()}
            apply_wise_ft_inplace(self.model, base_sd, ft_sd, alpha=wise_alpha)
            del base_model, base_sd, ft_sd
            self.name += f"_wise{wise_alpha:.2f}"
        self.model.eval()
        # Override processor size for consistent native evaluation resolution
        if hasattr(self.processor, "size"):
            self.processor.size = image_size

    @torch.inference_mode()
    def encode_texts(self, texts: list[str], batch_size: int = 128) -> torch.Tensor:
        all_embs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            tok = self.tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
            emb = self.model.get_text_features(
                tok.input_ids.to(self.device),
                tok.attention_mask.to(self.device),
            )
            all_embs.append(emb.float().cpu())
        return F.normalize(torch.cat(all_embs, dim=0), p=2, dim=-1)

    @torch.inference_mode()
    def encode_images(self, image_paths: list[Path], batch_size: int = 64) -> torch.Tensor:
        all_embs = []
        for i in tqdm(range(0, len(image_paths), batch_size), desc=f"2D imgs ({self.name})", leave=False):
            batch_paths = image_paths[i : i + batch_size]
            imgs = [Image.open(p).convert("RGB") for p in batch_paths]
            pv = self.processor(imgs)["pixel_values"]
            if isinstance(pv, list):
                pv = [p.to(device=self.device, dtype=torch.bfloat16) for p in pv]
            else:
                pv = pv.to(device=self.device, dtype=torch.bfloat16)
            emb = self.model.get_image_features(pv)
            all_embs.append(emb.float().cpu())
        return F.normalize(torch.cat(all_embs, dim=0), p=2, dim=-1)

    @torch.inference_mode()
    def encode_volumes_3d(self, npz_paths: list[Path], batch_size: int = 8, mode: str = "3d") -> torch.Tensor:
        all_embs = []
        for i in tqdm(range(0, len(npz_paths), batch_size), desc=f"3D CT-{mode} ({self.name})", leave=False):
            batch_paths = npz_paths[i : i + batch_size]
            vids = []
            for p in batch_paths:
                arr = np.load(p)["frames"]  # (T, 3, H, W) uint8
                t = torch.from_numpy(arr)
                vids.append(t)
            vid_t = torch.stack(vids, dim=0).to(self.device)  # (B, T, 3, H, W)
            vid_norm = normalize_video_uint8_to_clipstral(vid_t).to(torch.bfloat16)
            if mode == "3d":
                emb = self.model.get_video_features(vid_norm)
            else:
                # 2D slice-mean baseline using the same vision tower
                b, t_len, c, h, w = vid_norm.shape
                flat = vid_norm.reshape(b * t_len, c, h, w)
                slice_embs = self.model.get_image_features(flat).reshape(b, t_len, -1)
                emb = F.normalize(slice_embs.mean(dim=1).float(), p=2, dim=-1)
            all_embs.append(emb.float().cpu())
        return F.normalize(torch.cat(all_embs, dim=0), p=2, dim=-1)


class MedSigLIPWrapper(BaseEncoderWrapper):
    def __init__(self, repo: str = "google/medsiglip-448", device: str = "cuda") -> None:
        from transformers import AutoModel, AutoProcessor

        self.device = torch.device(device)
        self.name = "medsiglip-448"
        self.processor = AutoProcessor.from_pretrained(repo)
        self.model = AutoModel.from_pretrained(repo, dtype=torch.bfloat16).to(self.device).eval()

    @torch.inference_mode()
    def encode_texts(self, texts: list[str], batch_size: int = 128) -> torch.Tensor:
        all_embs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            inp = self.processor(text=batch, padding="max_length", truncation=True, return_tensors="pt").to(self.device)
            emb = self.model.get_text_features(input_ids=inp["input_ids"])
            if not isinstance(emb, torch.Tensor):
                emb = emb.pooler_output
            all_embs.append(F.normalize(emb.float(), p=2, dim=-1).cpu())
        return torch.cat(all_embs, dim=0)

    @torch.inference_mode()
    def encode_images(self, image_paths: list[Path], batch_size: int = 64) -> torch.Tensor:
        all_embs = []
        for i in tqdm(range(0, len(image_paths), batch_size), desc="2D imgs (medsiglip)", leave=False):
            imgs = [Image.open(p).convert("RGB") for p in image_paths[i : i + batch_size]]
            inp = self.processor(images=imgs, return_tensors="pt").to(self.device)
            if "pixel_values" in inp:
                inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
            emb = self.model.get_image_features(**inp)
            if not isinstance(emb, torch.Tensor):
                emb = emb.pooler_output
            all_embs.append(F.normalize(emb.float(), p=2, dim=-1).cpu())
        return torch.cat(all_embs, dim=0)

    @torch.inference_mode()
    def encode_volumes_3d(self, npz_paths: list[Path], batch_size: int = 4, mode: str = "2d_mean") -> torch.Tensor:
        all_embs = []
        for p in tqdm(npz_paths, desc="3D CT slice-mean (medsiglip)", leave=False):
            arr = np.load(p)["frames"]  # (T, 3, H, W) uint8
            imgs = [Image.fromarray(np.transpose(frame, (1, 2, 0))) for frame in arr]
            inp = self.processor(images=imgs, return_tensors="pt").to(self.device)
            if "pixel_values" in inp:
                inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
            emb = self.model.get_image_features(**inp)
            if not isinstance(emb, torch.Tensor):
                emb = emb.pooler_output
            emb = F.normalize(emb.float(), p=2, dim=-1).mean(dim=0, keepdim=True)
            all_embs.append(F.normalize(emb, p=2, dim=-1).cpu())
        return torch.cat(all_embs, dim=0)


class BiomedCLIPWrapper(BaseEncoderWrapper):
    def __init__(
        self,
        repo: str = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        device: str = "cuda",
    ) -> None:
        import open_clip

        self.device = torch.device(device)
        self.name = "biomedclip"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(repo)
        self.tokenizer = open_clip.get_tokenizer(repo)
        self.model = self.model.to(self.device).eval()

    @torch.inference_mode()
    def encode_texts(self, texts: list[str], batch_size: int = 128) -> torch.Tensor:
        all_embs = []
        for i in range(0, len(texts), batch_size):
            tok = self.tokenizer(texts[i : i + batch_size], context_length=256).to(self.device)
            emb = self.model.encode_text(tok)
            all_embs.append(F.normalize(emb.float(), p=2, dim=-1).cpu())
        return torch.cat(all_embs, dim=0)

    @torch.inference_mode()
    def encode_images(self, image_paths: list[Path], batch_size: int = 64) -> torch.Tensor:
        all_embs = []
        for i in tqdm(range(0, len(image_paths), batch_size), desc="2D imgs (biomedclip)", leave=False):
            tensors = [self.preprocess(Image.open(p).convert("RGB")) for p in image_paths[i : i + batch_size]]
            batch = torch.stack(tensors, dim=0).to(self.device)
            emb = self.model.encode_image(batch)
            all_embs.append(F.normalize(emb.float(), p=2, dim=-1).cpu())
        return torch.cat(all_embs, dim=0)

    @torch.inference_mode()
    def encode_volumes_3d(self, npz_paths: list[Path], batch_size: int = 4, mode: str = "2d_mean") -> torch.Tensor:
        all_embs = []
        for p in tqdm(npz_paths, desc="3D CT slice-mean (biomedclip)", leave=False):
            arr = np.load(p)["frames"]
            tensors = [self.preprocess(Image.fromarray(np.transpose(frame, (1, 2, 0)))) for frame in arr]
            batch = torch.stack(tensors, dim=0).to(self.device)
            emb = F.normalize(self.model.encode_image(batch).float(), p=2, dim=-1).mean(dim=0, keepdim=True)
            all_embs.append(F.normalize(emb, p=2, dim=-1).cpu())
        return torch.cat(all_embs, dim=0)


def eval_nih14(wrapper: BaseEncoderWrapper, data_dir: Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    rows = load_jsonl(data_dir / "eval_nih14.jsonl")
    img_paths = [data_dir / r["image"] for r in rows]
    img_embs = wrapper.encode_images(img_paths)  # (N, D)

    # Encode positive & negative prompt ensembles per pathology
    pos_protos = []
    neg_protos = []
    for cls in NIH14_CLASSES:
        pos_list, neg_list = NIH14_PROMPTS[cls]
        pe = wrapper.encode_texts(pos_list).mean(dim=0)
        ne = wrapper.encode_texts(neg_list).mean(dim=0)
        pos_protos.append(F.normalize(pe, p=2, dim=-1))
        neg_protos.append(F.normalize(ne, p=2, dim=-1))
    pos_mat = torch.stack(pos_protos, dim=0)  # (14, D)
    neg_mat = torch.stack(neg_protos, dim=0)  # (14, D)

    # Zero-shot scores: margin (pos_sim - neg_sim) per pathology
    zs_scores = (img_embs @ pos_mat.t() - img_embs @ neg_mat.t()).numpy()

    # Ground-truth multi-label binary matrix
    y_true = np.zeros((len(rows), len(NIH14_CLASSES)), dtype=np.int32)
    cls_to_idx = {c.lower().replace(" ", "_"): idx for idx, c in enumerate(NIH14_CLASSES)}
    groups = []
    for i, r in enumerate(rows):
        groups.append(str(r.get("patient_id", i)))
        for lbl in r.get("pos_labels", []):
            key = lbl.lower().replace(" ", "_")
            if key in cls_to_idx:
                y_true[i, cls_to_idx[key]] = 1

    # 1. Full zero-shot macro AUROC
    per_cls_zs: dict[str, float] = {}
    for c_idx, cls in enumerate(NIH14_CLASSES):
        if y_true[:, c_idx].sum() > 0 and y_true[:, c_idx].sum() < len(rows):
            per_cls_zs[cls] = float(roc_auc_score(y_true[:, c_idx], zs_scores[:, c_idx]))

    # 2. Sick-vs-Sick zero-shot AUROC (restricted to abnormal images with >= 1 pathology!)
    sick_mask = y_true.sum(axis=1) > 0
    per_cls_svs: dict[str, float] = {}
    for c_idx, cls in enumerate(NIH14_CLASSES):
        ys = y_true[sick_mask, c_idx]
        if ys.sum() > 0 and ys.sum() < len(ys):
            per_cls_svs[cls] = float(roc_auc_score(ys, zs_scores[sick_mask, c_idx]))

    # 3. 5-fold patient-grouped Linear Probe AUROC on frozen embeddings
    X = img_embs.numpy()
    gkf = GroupKFold(n_splits=5)
    fold_aucs: dict[str, list[float]] = {c: [] for c in NIH14_CLASSES}
    for tr_idx, va_idx in gkf.split(X, y_true[:, 0], groups=groups):
        for c_idx in range(len(NIH14_CLASSES)):
            y_tr, y_va = y_true[tr_idx, c_idx], y_true[va_idx, c_idx]
            if y_tr.sum() < 2 or y_tr.sum() == len(y_tr) or y_va.sum() in (0, len(y_va)):
                continue
            clf = LogisticRegression(C=10.0, max_iter=500, class_weight="balanced")
            clf.fit(X[tr_idx], y_tr)
            fold_aucs[NIH14_CLASSES[c_idx]].append(float(roc_auc_score(y_va, clf.predict_proba(X[va_idx])[:, 1])))

    per_cls_lp = {cls: float(np.mean(a)) for cls, a in fold_aucs.items() if a}

    metrics = {
        "n_eval": len(rows),
        "n_sick": int(sick_mask.sum()),
        "zs_macro_auroc": float(np.mean(list(per_cls_zs.values()))),
        "zs_sick_vs_sick_macro_auroc": float(np.mean(list(per_cls_svs.values()))),
        "linear_probe_macro_auroc": float(np.mean(list(per_cls_lp.values()))),
        "per_class_zs_auroc": per_cls_zs,
        "per_class_svs_auroc": per_cls_svs,
        "per_class_lp_auroc": per_cls_lp,
    }
    cache = {
        "img_embs": img_embs,
        "path_to_idx": {r["image"]: i for i, r in enumerate(rows)},
        "pos_sets": [frozenset(r.get("pos_labels", [])) for r in rows],
    }
    return metrics, cache


def eval_raddelta_and_cir(
    wrapper: BaseEncoderWrapper,
    data_dir: Path,
    nih_cache: dict[str, Any],
    cir_beta: float = 0.45,
) -> dict[str, Any]:
    pairs = load_jsonl(data_dir / "eval_delta_pairs.jsonl")
    img_embs: torch.Tensor = nih_cache["img_embs"]
    path_to_idx: dict[str, int] = dict(nih_cache["path_to_idx"])
    pos_sets: list[frozenset[str]] = list(nih_cache["pos_sets"])

    # Encode any image not in cache (should all be in eval_nih14, but handle gracefully)
    missing = sorted({p for r in pairs for p in (r["image_a"], r["image_b"]) if p not in path_to_idx})
    if missing:
        extra = wrapper.encode_images([data_dir / m for m in missing])
        base_n = img_embs.shape[0]
        img_embs = torch.cat([img_embs, extra], dim=0)
        for offset, m in enumerate(missing):
            path_to_idx[m] = base_n + offset
        labels = {r[f"image_{s}"]: frozenset(r.get(f"pos_{s}", [])) for r in pairs for s in "ab"}
        pos_sets += [labels[m] for m in missing]

    texts_ab = [r["delta_text_ab"] for r in pairs]
    texts_ba = [r["delta_text_ba"] for r in pairs]
    emb_tab = wrapper.encode_texts(texts_ab)
    emb_tba = wrapper.encode_texts(texts_ba)

    idx_a = torch.tensor([path_to_idx[r["image_a"]] for r in pairs], dtype=torch.long)
    idx_b = torch.tensor([path_to_idx[r["image_b"]] for r in pairs], dtype=torch.long)
    va = img_embs[idx_a]
    vb = img_embs[idx_b]

    diff_ab = F.normalize(vb - va, p=2, dim=-1, eps=1e-6)
    sim_pos = (diff_ab * emb_tab).sum(dim=-1)
    sim_rev_img = (-diff_ab * emb_tab).sum(dim=-1)  # == -sim_pos
    sim_rev_txt = (diff_ab * emb_tba).sum(dim=-1)

    dir_correct = (sim_pos > sim_rev_img).numpy()
    txt_correct = (sim_pos > sim_rev_txt).numpy()
    pair_types = [r.get("pair_type", "unknown") for r in pairs]

    def _subset_mean(arr: np.ndarray, ptype: str | None = None) -> float:
        if ptype is None:
            return float(arr.mean())
        mask = np.array([t == ptype for t in pair_types], dtype=bool)
        return float(arr[mask].mean()) if mask.any() else float("nan")

    # Composed Image Retrieval (CIR) across the full NIH14 eval gallery!
    gallery = img_embs  # (G, D)
    composed = F.normalize(va + cir_beta * emb_tab, p=2, dim=-1, eps=1e-6)
    sims = composed @ gallery.t()  # (P, G)
    # Exclude source image I_A from retrieval candidates
    for i in range(len(pairs)):
        if idx_a[i] < gallery.shape[0]:
            sims[i, idx_a[i]] = -1e9

    topk = sims.topk(k=10, dim=-1).indices.numpy()
    exact_r1, exact_r5, exact_r10 = [], [], []
    clinical_match_at5 = []
    added_hit_at5 = []

    for i, r in enumerate(pairs):
        tgt_idx = int(idx_b[i])
        top10 = topk[i]
        exact_r1.append(float(tgt_idx == top10[0]))
        exact_r5.append(float(tgt_idx in top10[:5]))
        exact_r10.append(float(tgt_idx in top10[:10]))

        target_pos = frozenset(r.get("pos_b", []))
        added = set(r.get("added_findings", []))
        top5_sets = [pos_sets[j] for j in top10[:5] if j < len(pos_sets)]
        clinical_match_at5.append(float(any(s == target_pos for s in top5_sets)))
        if added:
            added_hit_at5.append(float(np.mean([added.issubset(s) for s in top5_sets])))

    return {
        "n_pairs": len(pairs),
        "delta_dir_acc_overall": _subset_mean(dir_correct),
        "delta_dir_acc_sick_vs_sick": _subset_mean(dir_correct, "sick_vs_sick"),
        "delta_dir_acc_normal_vs_sick": _subset_mean(dir_correct, "normal_vs_sick"),
        "delta_txt_antisym_acc_overall": _subset_mean(txt_correct),
        "delta_txt_antisym_acc_sick_vs_sick": _subset_mean(txt_correct, "sick_vs_sick"),
        "cir_exact_r1": float(np.mean(exact_r1)),
        "cir_exact_r5": float(np.mean(exact_r5)),
        "cir_exact_r10": float(np.mean(exact_r10)),
        "cir_clinical_exact_set_hit5": float(np.mean(clinical_match_at5)),
        "cir_added_finding_prec5": float(np.mean(added_hit_at5)) if added_hit_at5 else float("nan"),
        "cir_beta": cir_beta,
    }


def compute_retrieval_recalls(sim_matrix: torch.Tensor) -> dict[str, float]:
    n = sim_matrix.shape[0]
    gt = torch.arange(n)

    def _dir(mat: torch.Tensor) -> dict[str, float]:
        ranks = mat.argsort(dim=-1, descending=True)
        pos = (ranks == gt.unsqueeze(1)).nonzero(as_tuple=False)[:, 1]
        return {
            "r1": float((pos < 1).float().mean().item()),
            "r5": float((pos < 5).float().mean().item()),
            "r10": float((pos < 10).float().mean().item()),
            "median_rank": float(pos.float().median().item() + 1.0),
        }

    i2t = _dir(sim_matrix)
    t2i = _dir(sim_matrix.t())
    return {
        "i2t_r1": i2t["r1"],
        "i2t_r5": i2t["r5"],
        "i2t_r10": i2t["r10"],
        "t2i_r1": t2i["r1"],
        "t2i_r5": t2i["r5"],
        "t2i_r10": t2i["r10"],
        "mean_r1": 0.5 * (i2t["r1"] + t2i["r1"]),
        "mean_r5": 0.5 * (i2t["r5"] + t2i["r5"]),
        "mean_r10": 0.5 * (i2t["r10"] + t2i["r10"]),
    }


def eval_rocov2(wrapper: BaseEncoderWrapper, data_dir: Path) -> dict[str, Any]:
    rows = load_jsonl(data_dir / "eval_rocov2.jsonl")
    img_embs = wrapper.encode_images([data_dir / r["image"] for r in rows])
    txt_embs = wrapper.encode_texts([r["text_long"] for r in rows])
    sim = img_embs @ txt_embs.t()
    out = compute_retrieval_recalls(sim)
    out["n_eval"] = len(rows)
    return out


def eval_ct_rate_3d(wrapper: BaseEncoderWrapper, data_dir_3d: Path, mode: str = "3d") -> dict[str, Any]:
    rows = load_jsonl(data_dir_3d / "eval.jsonl")
    vol_paths = [data_dir_3d / r["volume_path"] for r in rows]
    vol_embs = wrapper.encode_volumes_3d(vol_paths, mode=mode)
    txt_embs = wrapper.encode_texts([r["text_long"] for r in rows])

    ret = compute_retrieval_recalls(vol_embs @ txt_embs.t())

    # Discover CT-RATE abnormality list from records
    all_labels = sorted({l for r in rows for l in (r.get("pos_labels", []) + r.get("neg_labels", []))})
    pos_protos, neg_protos = [], []
    for lbl in all_labels:
        clean = lbl.replace("_", " ").lower()
        pe = wrapper.encode_texts(
            [f"chest CT showing {clean}", f"3D thoracic CT scan with {clean}"]
        ).mean(dim=0)
        ne = wrapper.encode_texts(
            [f"chest CT with no {clean}", f"normal chest CT without {clean}"]
        ).mean(dim=0)
        pos_protos.append(F.normalize(pe, p=2, dim=-1))
        neg_protos.append(F.normalize(ne, p=2, dim=-1))
    pos_mat = torch.stack(pos_protos, dim=0)
    neg_mat = torch.stack(neg_protos, dim=0)
    zs_scores = (vol_embs @ pos_mat.t() - vol_embs @ neg_mat.t()).numpy()

    y_true = np.zeros((len(rows), len(all_labels)), dtype=np.int32)
    l2i = {l: idx for idx, l in enumerate(all_labels)}
    for i, r in enumerate(rows):
        for l in r.get("pos_labels", []):
            if l in l2i:
                y_true[i, l2i[l]] = 1

    per_cls = {}
    for c_idx, lbl in enumerate(all_labels):
        if 0 < y_true[:, c_idx].sum() < len(rows):
            per_cls[lbl] = float(roc_auc_score(y_true[:, c_idx], zs_scores[:, c_idx]))

    out: dict[str, Any] = {
        "n_eval": len(rows),
        "mode": mode,
        "zs_macro_auroc": float(np.mean(list(per_cls.values()))) if per_cls else float("nan"),
        "retrieval": ret,
        "per_class_zs_auroc": per_cls,
    }

    delta_path = data_dir_3d / "eval_delta_3d.jsonl"
    if delta_path.exists():
        pairs = load_jsonl(delta_path)
        p2i = {r["volume_path"]: i for i, r in enumerate(rows)}

        def _va(p: dict[str, Any]) -> str:
            return p.get("volume_a_path") or p.get("volume_a", "")

        def _vb(p: dict[str, Any]) -> str:
            return p.get("volume_b_path") or p.get("volume_b", "")

        def _delta_texts(p: dict[str, Any]) -> tuple[str, str]:
            if "delta_text_ab" in p and "delta_text_ba" in p:
                return p["delta_text_ab"], p["delta_text_ba"]
            added = [x.replace("_", " ").lower() for x in (p.get("added_labels") or p.get("added_findings") or [])]
            removed = [x.replace("_", " ").lower() for x in (p.get("removed_labels") or p.get("removed_findings") or [])]

            def _fmt(pos_add: list[str], pos_rem: list[str]) -> str:
                parts = []
                if pos_add:
                    parts.append("additionally shows " + ", ".join(pos_add))
                if pos_rem:
                    parts.append("no longer shows " + ", ".join(pos_rem))
                if not parts:
                    return "Compared to the reference 3D chest CT, the target scan has similar thoracic findings."
                return f"Compared to the reference 3D chest CT, the target scan {' and '.join(parts)}."

            return _fmt(added, removed), _fmt(removed, added)

        valid_pairs = [p for p in pairs if _va(p) in p2i and _vb(p) in p2i]
        if valid_pairs:
            ia = torch.tensor([p2i[_va(p)] for p in valid_pairs], dtype=torch.long)
            ib = torch.tensor([p2i[_vb(p)] for p in valid_pairs], dtype=torch.long)
            dt_pairs = [_delta_texts(p) for p in valid_pairs]
            tab = wrapper.encode_texts([x[0] for x in dt_pairs])
            tba = wrapper.encode_texts([x[1] for x in dt_pairs])
            diff = F.normalize(vol_embs[ib] - vol_embs[ia], p=2, dim=-1, eps=1e-6)
            sp = (diff * tab).sum(dim=-1)
            sn_txt = (diff * tba).sum(dim=-1)
            out["delta_3d"] = {
                "n_pairs": len(valid_pairs),
                "dir_acc": float((sp > -sp).float().mean().item()),
                "txt_antisym_acc": float((sp > sn_txt).float().mean().item()),
            }
    return out


def build_wrapper(args: argparse.Namespace) -> BaseEncoderWrapper:
    if args.model_type == "clipstral":
        return ClipstralWrapper(
            checkpoint=args.checkpoint,
            device=args.device,
            image_size=args.image_size,
            wise_alpha=args.wise_alpha,
        )
    if args.model_type == "medsiglip":
        return MedSigLIPWrapper(
            repo="google/medsiglip-448" if args.checkpoint in (None, CLIPSTRAL_REPO) else args.checkpoint, device=args.device
        )
    if args.model_type == "biomedclip":
        return BiomedCLIPWrapper(device=args.device)
    raise ValueError(f"Unknown model_type: {args.model_type}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Radstral unified radiology evaluation suite")
    parser.add_argument("--model_type", choices=["clipstral", "medsiglip", "biomedclip"], required=True)
    parser.add_argument("--checkpoint", type=str, default=CLIPSTRAL_REPO)
    parser.add_argument("--wise_alpha", type=float, default=None)
    parser.add_argument("--image_size", type=int, default=448)
    parser.add_argument("--data_2d", type=str, default="data/pilot_2d")
    parser.add_argument("--data_3d", type=str, default="data/pilot_3d_ct")
    parser.add_argument("--skip_3d", action="store_true")
    parser.add_argument("--ct_mode", choices=["3d", "2d_mean", "both"], default="both")
    parser.add_argument("--cir_beta", type=float, default=0.45)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--trackio_project", type=str, default="radstral-pilot")
    parser.add_argument("--trackio_run", type=str, default=None)
    parser.add_argument("--no_trackio", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    wrapper = build_wrapper(args)
    results: dict[str, Any] = {
        "model_name": wrapper.name,
        "model_type": args.model_type,
        "checkpoint": args.checkpoint,
        "wise_alpha": args.wise_alpha,
        "image_size": args.image_size,
    }

    data_2d = Path(args.data_2d)
    if (data_2d / "eval_nih14.jsonl").exists():
        nih_metrics, nih_cache = eval_nih14(wrapper, data_2d)
        results["nih14"] = nih_metrics
        if (data_2d / "eval_delta_pairs.jsonl").exists():
            results["raddelta_2d"] = eval_raddelta_and_cir(
                wrapper, data_2d, nih_cache, cir_beta=args.cir_beta
            )

    if (data_2d / "eval_rocov2.jsonl").exists():
        results["rocov2"] = eval_rocov2(wrapper, data_2d)

    data_3d = Path(args.data_3d)
    if not args.skip_3d and (data_3d / "eval.jsonl").exists():
        if args.model_type == "clipstral":
            modes = ["3d", "2d_mean"] if args.ct_mode == "both" else [args.ct_mode]
            results["ct_rate_3d"] = {m: eval_ct_rate_3d(wrapper, data_3d, mode=m) for m in modes}
        else:
            results["ct_rate_3d"] = {"2d_mean": eval_ct_rate_3d(wrapper, data_3d, mode="2d_mean")}

    results["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Compact headline summary
    print(f"\n=== EVAL SUMMARY: {wrapper.name} ({results['elapsed_sec']}s) ===")
    if "nih14" in results:
        n = results["nih14"]
        print(
            f"  NIH14  | ZS AUROC={n['zs_macro_auroc']:.4f} | Sick-vs-Sick={n['zs_sick_vs_sick_macro_auroc']:.4f} | LP AUROC={n['linear_probe_macro_auroc']:.4f}"
        )
    if "raddelta_2d" in results:
        d = results["raddelta_2d"]
        print(
            f"  Delta  | DirAcc={d['delta_dir_acc_overall']:.4f} (SvS={d['delta_dir_acc_sick_vs_sick']:.4f}) | TxtAntiSym={d['delta_txt_antisym_acc_overall']:.4f} | CIR Hit@5={d['cir_clinical_exact_set_hit5']:.4f} AddedP@5={d['cir_added_finding_prec5']:.4f}"
        )
    if "rocov2" in results:
        r = results["rocov2"]
        print(
            f"  ROCOv2 | Mean R@1={r['mean_r1']:.4f} | R@5={r['mean_r5']:.4f} | R@10={r['mean_r10']:.4f}"
        )
    if "ct_rate_3d" in results:
        for m, c in results["ct_rate_3d"].items():
            cr = c["retrieval"]
            dstr = f" | DeltaDir={c['delta_3d']['dir_acc']:.4f}" if "delta_3d" in c else ""
            print(
                f"  CT-3D({m:7s}) | ZS AUROC={c['zs_macro_auroc']:.4f} | Ret R@1={cr['mean_r1']:.4f} R@5={cr['mean_r5']:.4f}{dstr}"
            )

    if not args.no_trackio and args.trackio_project and os.environ.get("HF_HUB_OFFLINE") != "1":
        try:
            import trackio as _trackio

            run_name = args.trackio_run or f"eval_{out_path.parent.name}_{out_path.stem}"
            _trackio.init(
                project=args.trackio_project,
                name=run_name,
                group="eval",
                config={
                    "model_name": wrapper.name,
                    "model_type": args.model_type,
                    "checkpoint": args.checkpoint,
                    "wise_alpha": args.wise_alpha,
                    "image_size": args.image_size,
                },
            )
            flat: dict[str, float] = {}
            if "nih14" in results:
                for k in ("zs_macro_auroc", "zs_sick_vs_sick_macro_auroc", "linear_probe_macro_auroc"):
                    flat[f"eval/nih14_{k}"] = float(results["nih14"][k])
            if "raddelta_2d" in results:
                for k in (
                    "delta_dir_acc_overall",
                    "delta_dir_acc_sick_vs_sick",
                    "delta_txt_antisym_acc_overall",
                    "delta_txt_antisym_acc_sick_vs_sick",
                    "cir_clinical_exact_set_hit5",
                    "cir_added_finding_prec5",
                ):
                    if k in results["raddelta_2d"] and np.isfinite(results["raddelta_2d"][k]):
                        flat[f"eval/raddelta_{k}"] = float(results["raddelta_2d"][k])
            if "rocov2" in results:
                for k in ("mean_r1", "mean_r5", "mean_r10"):
                    flat[f"eval/rocov2_{k}"] = float(results["rocov2"][k])
            for m, c in results.get("ct_rate_3d", {}).items():
                flat[f"eval/ct3d_{m}_zs_auroc"] = float(c["zs_macro_auroc"])
                for k in ("mean_r1", "mean_r5", "mean_r10"):
                    flat[f"eval/ct3d_{m}_{k}"] = float(c["retrieval"][k])
                if "delta_3d" in c:
                    flat[f"eval/ct3d_{m}_delta_dir"] = float(c["delta_3d"]["dir_acc"])
                    flat[f"eval/ct3d_{m}_delta_antisym"] = float(c["delta_3d"]["txt_antisym_acc"])
            _trackio.log(flat, step=0)
            _trackio.finish()
        except Exception as exc:
            print(f"[Eval] trackio logging skipped ({exc})", flush=True)


if __name__ == "__main__":
    main()
