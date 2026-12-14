#!/usr/bin/env python
"""Self-contained, zero-token Halo benchmark script for Radstral / Clipstral 2D+3D radiology embeddings.

Evaluates Clipstral (base or post-trained checkpoint, with optional WiSE-FT interpolation) across:
  1. NIH ChestX-ray14 (2D CXR): Zero-Shot Macro AUROC, Sick-vs-Sick AUROC, Patient-Grouped Linear Probe AUROC.
  2. RadDelta 2D: Pairwise visual-difference direction accuracy, text antisymmetry, and Composed Image Retrieval (CIR).
  3. ROCOv2: Multi-modality radiology image-text retrieval (R@1 / R@5 / R@10).
  4. ReXGradient-160K (when present): Clinical chest radiograph report retrieval & zero-shot AUROC.
  5. CT-RATE 3D Chest CT: Native 3D Video-RoPE vs 2D-mean-slice 18-class AUROC, report retrieval, and 3D RadDelta.
  6. General-Domain Non-Regression (Flickr8k, when present): Natural-image retrieval retention (R@1 / R@5 / R@10).

For the anonymous four-suite rerun, run the pinned command in competition/submission.yaml
or use the local copy from the submission checkout:
    MODEL=mistralai/Mistral-Multimodal-Embed-1B SEED=42 OUTPUT=/tmp/base.json python scripts/benchmarks/public_eval.py
The legacy --hf_eval_repo option requires access to the selected archive.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

CLIPSTRAL_REPO = "mistralai/Mistral-Multimodal-Embed-1B"
CLIPSTRAL_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIPSTRAL_STD = (0.26862954, 0.26130258, 0.27577711)

try:
    import trackio as _trackio
except ImportError:
    _trackio = None

logger = logging.getLogger(__name__)


def load_clipstral(
    repo_or_path: str = CLIPSTRAL_REPO,
    *,
    tokenizer_source: str | None = None,
    device: str | torch.device = "cuda",
    fp32_master_weights: bool = False,
    trust_remote_code: bool = True,
) -> tuple[nn.Module, Any, Any]:
    """Self-contained Clipstral loader compatible with unmodified Halo base_commit."""
    local_only = os.environ.get("HF_HUB_OFFLINE") == "1"
    dtype = torch.float32 if fp32_master_weights else torch.bfloat16
    model = AutoModel.from_pretrained(
        repo_or_path,
        trust_remote_code=trust_remote_code,
        dtype=dtype,
        local_files_only=local_only,
    )
    src = tokenizer_source or repo_or_path
    tokenizer = AutoTokenizer.from_pretrained(src, trust_remote_code=trust_remote_code, local_files_only=local_only)
    processor = AutoImageProcessor.from_pretrained(
        src, trust_remote_code=trust_remote_code, local_files_only=local_only
    )
    if getattr(processor, "use_cv2_resize", False) and importlib.util.find_spec("cv2") is None:
        processor.use_cv2_resize = False
        logger.warning("OpenCV (cv2) not installed; falling back to torchvision bicubic resize for image processor.")
    return model.to(device), tokenizer, processor


def configure_processor_image_size(processor: Any, image_size: int) -> None:
    current = getattr(processor, "size", None)
    if isinstance(current, dict):
        if "longest_edge" in current:
            processor.size = {**current, "longest_edge": image_size}
        elif "shortest_edge" in current:
            processor.size = {**current, "shortest_edge": image_size}
        elif "height" in current and "width" in current:
            processor.size = {**current, "height": image_size, "width": image_size}
        else:
            processor.size = image_size
    else:
        processor.size = image_size


def normalize_video_uint8_to_clipstral(frames_u8: torch.Tensor) -> torch.Tensor:
    x = frames_u8.float() / 255.0 if frames_u8.dtype == torch.uint8 else frames_u8.float()
    if x.ndim == 4:
        mean = torch.tensor(CLIPSTRAL_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        std = torch.tensor(CLIPSTRAL_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    elif x.ndim == 5:
        mean = torch.tensor(CLIPSTRAL_MEAN, device=x.device, dtype=x.dtype).view(1, 1, 3, 1, 1)
        std = torch.tensor(CLIPSTRAL_STD, device=x.device, dtype=x.dtype).view(1, 1, 3, 1, 1)
    else:
        raise ValueError(f"Expected 4D or 5D video tensor, got shape {tuple(x.shape)}")
    return (x - mean) / std


@torch.no_grad()
def apply_wise_ft_inplace(model: nn.Module, base_state_dict: dict[str, torch.Tensor], alpha: float) -> None:
    for name, param in model.named_parameters():
        if name in base_state_dict:
            base_t = base_state_dict[name].to(device=param.device, dtype=torch.float32)
            blended = (1.0 - alpha) * base_t + alpha * param.data.float()
            param.data.copy_(blended.to(param.dtype))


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
        [
            "chest radiograph showing atelectasis",
            "pulmonary atelectasis on chest x-ray",
            "lung collapse or atelectasis",
        ],
        ["chest radiograph with no atelectasis", "clear lungs without atelectasis", "normal chest x-ray"],
    ),
    "Cardiomegaly": (
        [
            "chest radiograph showing cardiomegaly",
            "enlarged cardiac silhouette on chest x-ray",
            "enlarged heart cardiomegaly",
        ],
        ["chest radiograph with normal heart size", "no cardiomegaly on chest x-ray", "normal cardiac silhouette"],
    ),
    "Consolidation": (
        [
            "chest radiograph showing pulmonary consolidation",
            "airspace consolidation on chest x-ray",
            "lobar lung consolidation",
        ],
        ["chest radiograph with no consolidation", "clear lungs without airspace consolidation", "normal chest x-ray"],
    ),
    "Edema": (
        [
            "chest radiograph showing pulmonary edema",
            "vascular congestion and pulmonary edema on chest x-ray",
            "interstitial pulmonary edema",
        ],
        ["chest radiograph with no pulmonary edema", "no pulmonary vascular congestion", "normal chest x-ray"],
    ),
    "Effusion": (
        [
            "chest radiograph showing pleural effusion",
            "pleural fluid accumulation on chest x-ray",
            "blunting of costophrenic angle from pleural effusion",
        ],
        [
            "chest radiograph with no pleural effusion",
            "clear costophrenic angles without effusion",
            "normal chest x-ray",
        ],
    ),
    "Emphysema": (
        [
            "chest radiograph showing pulmonary emphysema",
            "hyperinflated lungs consistent with emphysema",
            "emphysema on chest x-ray",
        ],
        ["chest radiograph with no emphysema", "normal lung volumes without emphysema", "normal chest x-ray"],
    ),
    "Fibrosis": (
        [
            "chest radiograph showing pulmonary fibrosis",
            "interstitial lung fibrosis and reticular opacities",
            "lung fibrosis on chest x-ray",
        ],
        [
            "chest radiograph with no pulmonary fibrosis",
            "clear lung parenchyma without fibrosis",
            "normal chest x-ray",
        ],
    ),
    "Hernia": (
        [
            "chest radiograph showing hiatal hernia",
            "diaphragmatic or hiatal hernia on chest x-ray",
            "retrocardiac hiatal hernia",
        ],
        ["chest radiograph with no hiatal hernia", "normal diaphragm without hernia", "normal chest x-ray"],
    ),
    "Infiltration": (
        [
            "chest radiograph showing pulmonary infiltration",
            "lung parenchymal infiltrate on chest x-ray",
            "patchy pulmonary infiltrates",
        ],
        ["chest radiograph with no pulmonary infiltration", "clear lungs without infiltrates", "normal chest x-ray"],
    ),
    "Mass": (
        ["chest radiograph showing a lung mass", "pulmonary mass lesion on chest x-ray", "large thoracic mass"],
        ["chest radiograph with no lung mass", "no focal pulmonary mass lesion", "normal chest x-ray"],
    ),
    "Nodule": (
        [
            "chest radiograph showing a pulmonary nodule",
            "solitary or multiple lung nodules on chest x-ray",
            "focal nodular opacity in the lung",
        ],
        ["chest radiograph with no pulmonary nodule", "no lung nodules identified", "normal chest x-ray"],
    ),
    "Pleural_Thickening": (
        [
            "chest radiograph showing pleural thickening",
            "apical or focal pleural thickening on chest x-ray",
            "thickened pleura",
        ],
        ["chest radiograph with no pleural thickening", "normal thin pleura", "normal chest x-ray"],
    ),
    "Pneumonia": (
        [
            "chest radiograph showing pneumonia",
            "pulmonary infection consistent with pneumonia on chest x-ray",
            "pneumonia opacity in the lung",
        ],
        ["chest radiograph with no pneumonia", "no signs of pneumonia", "normal chest x-ray"],
    ),
    "Pneumothorax": (
        [
            "chest radiograph showing pneumothorax",
            "collapsed lung with pleural air pneumothorax on chest x-ray",
            "visible visceral pleural line of pneumothorax",
        ],
        ["chest radiograph with no pneumothorax", "no pneumothorax on chest x-ray", "normal chest x-ray"],
    ),
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compute_retrieval_recalls(sim: torch.Tensor) -> dict[str, float]:
    n = sim.shape[0]
    targets = torch.arange(n, device=sim.device)

    def _recalls(mat: torch.Tensor) -> dict[str, float]:
        order = mat.argsort(dim=-1, descending=True)
        ranks = (order == targets.unsqueeze(1)).nonzero(as_tuple=False)[:, 1]
        return {
            "r1": float((ranks < 1).float().mean().item()),
            "r5": float((ranks < 5).float().mean().item()),
            "r10": float((ranks < 10).float().mean().item()),
        }

    i2t = _recalls(sim)
    t2i = _recalls(sim.t())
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


def bootstrap_macro_auroc_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    uniq_groups = np.unique(groups)
    g2idx = {g: np.where(groups == g)[0] for g in uniq_groups}
    boot_vals: list[float] = []
    for _ in range(n_boot):
        sampled = rng.choice(uniq_groups, size=len(uniq_groups), replace=True)
        idx = np.concatenate([g2idx[g] for g in sampled])
        yt, sc = y_true[idx], scores[idx]
        aucs = [roc_auc_score(yt[:, c], sc[:, c]) for c in range(yt.shape[1]) if 0 < yt[:, c].sum() < len(idx)]
        if aucs:
            boot_vals.append(float(np.mean(aucs)))
    if not boot_vals:
        return {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan")}
    arr = np.asarray(boot_vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "ci95_lo": float(np.percentile(arr, 2.5)),
        "ci95_hi": float(np.percentile(arr, 97.5)),
    }


class ClipstralEvaluator:
    """Zero-extra-dependency Clipstral evaluator using Halo's native Clipstral loader."""

    def __init__(
        self,
        model_name_or_path: str,
        *,
        base_repo: str = CLIPSTRAL_REPO,
        device: str = "cuda",
        image_size: int = 448,
        wise_alpha: float | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.image_size = image_size
        display_name = Path(model_name_or_path).name if Path(model_name_or_path).is_absolute() else model_name_or_path
        self.name = display_name if wise_alpha is None else f"{display_name} (WiSE-{wise_alpha:.2f})"
        self.model, self.tokenizer, self.processor = load_clipstral(
            model_name_or_path,
            tokenizer_source=base_repo,
            device=self.device,
            fp32_master_weights=False,
            trust_remote_code=True,
        )
        if wise_alpha is not None and model_name_or_path != base_repo:
            base_model, _, _ = load_clipstral(
                base_repo,
                tokenizer_source=base_repo,
                device="cpu",
                fp32_master_weights=False,
                trust_remote_code=True,
            )
            apply_wise_ft_inplace(self.model, base_model.state_dict(), alpha=wise_alpha)
            del base_model
        configure_processor_image_size(self.processor, image_size)
        self.model.eval()

    @torch.inference_mode()
    def encode_images(self, paths: list[Path], batch_size: int = 64) -> torch.Tensor:
        out = []
        for i in range(0, len(paths), batch_size):
            imgs = []
            for p in paths[i : i + batch_size]:
                with Image.open(p) as im:
                    im = im.convert("RGB")
                    if max(im.size) > self.image_size:
                        im.thumbnail((self.image_size, self.image_size), Image.BICUBIC)
                    imgs.append(im)
            raw_pixels = self.processor(images=imgs, return_tensors="pt")["pixel_values"]
            if isinstance(raw_pixels, list):
                pixels: Any = [p.to(self.device, non_blocking=True) for p in raw_pixels]
            else:
                pixels = raw_pixels.to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                feats = self.model.get_image_features(pixels)
            out.append(F.normalize(feats.float(), p=2, dim=-1).cpu())
        return torch.cat(out, dim=0)

    @torch.inference_mode()
    def encode_texts(self, texts: list[str], batch_size: int = 128) -> torch.Tensor:
        out = []
        for i in range(0, len(texts), batch_size):
            toks = self.tokenizer(
                texts[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                feats = self.model.get_text_features(
                    input_ids=toks["input_ids"],
                    attention_mask=toks["attention_mask"],
                )
            out.append(F.normalize(feats.float(), p=2, dim=-1).cpu())
        return torch.cat(out, dim=0)

    @torch.inference_mode()
    def encode_volumes_3d(self, volume_paths: list[Path], mode: str = "3d", batch_size: int = 8) -> torch.Tensor:
        out = []
        for i in range(0, len(volume_paths), batch_size):
            tensors = []
            for vp in volume_paths[i : i + batch_size]:
                with np.load(vp) as npz:
                    arr = npz["frames"] if "frames" in npz else npz[npz.files[0]]
                t = torch.from_numpy(arr)
                if t.ndim == 4 and t.shape[-1] == 3 and t.shape[1] != 3:
                    t = t.permute(0, 3, 1, 2).contiguous()
                tensors.append(normalize_video_uint8_to_clipstral(t))
            vids = torch.stack(tensors, dim=0).to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                if mode == "3d":
                    feats = self.model.get_video_features(vids.to(torch.bfloat16))
                else:
                    bsz, t_dim, c_dim, h_dim, w_dim = vids.shape
                    flat = vids.reshape(bsz * t_dim, c_dim, h_dim, w_dim).to(torch.bfloat16)
                    feats = self.model.get_image_features(flat).float().view(bsz, t_dim, -1).mean(dim=1)
            out.append(F.normalize(feats.float(), p=2, dim=-1).cpu())
        return torch.cat(out, dim=0)


def eval_nih14(
    evaluator: ClipstralEvaluator,
    data_dir: Path,
    *,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rows = load_jsonl(data_dir / "eval_nih14.jsonl")
    img_embs = evaluator.encode_images([data_dir / r["image"] for r in rows])

    pos_protos, neg_protos = [], []
    for cls in NIH14_CLASSES:
        p_txt, n_txt = NIH14_PROMPTS[cls]
        pos_protos.append(F.normalize(evaluator.encode_texts(p_txt).mean(dim=0), p=2, dim=-1))
        neg_protos.append(F.normalize(evaluator.encode_texts(n_txt).mean(dim=0), p=2, dim=-1))
    pos_mat = torch.stack(pos_protos, dim=0)
    neg_mat = torch.stack(neg_protos, dim=0)
    zs_scores = (img_embs @ pos_mat.t() - img_embs @ neg_mat.t()).numpy()

    y_true = np.zeros((len(rows), len(NIH14_CLASSES)), dtype=np.int32)
    c2i = {c: idx for idx, c in enumerate(NIH14_CLASSES)}
    groups = np.array([str(r.get("patient_id", r.get("id", idx))) for idx, r in enumerate(rows)])
    for i, r in enumerate(rows):
        for lbl in r.get("pos_labels", []):
            if lbl in c2i:
                y_true[i, c2i[lbl]] = 1

    per_cls_zs: dict[str, float] = {}
    per_cls_svs: dict[str, float] = {}
    sick_mask = y_true.sum(axis=1) > 0
    for c_idx, cls in enumerate(NIH14_CLASSES):
        if 0 < y_true[:, c_idx].sum() < len(rows):
            per_cls_zs[cls] = float(roc_auc_score(y_true[:, c_idx], zs_scores[:, c_idx]))
        yt_s = y_true[sick_mask, c_idx]
        if 0 < yt_s.sum() < len(yt_s):
            per_cls_svs[cls] = float(roc_auc_score(yt_s, zs_scores[sick_mask, c_idx]))

    # 5-fold patient-grouped CV linear probe (seeded for 3-seed reproducibility)
    x_np = img_embs.numpy()
    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros_like(zs_scores, dtype=np.float64)
    for tr_idx, va_idx in gkf.split(x_np, y_true, groups=groups):
        for c_idx in range(len(NIH14_CLASSES)):
            yt_tr = y_true[tr_idx, c_idx]
            if yt_tr.sum() == 0 or yt_tr.sum() == len(yt_tr):
                continue
            clf = LogisticRegression(C=10.0, max_iter=1000, random_state=seed)
            clf.fit(x_np[tr_idx], yt_tr)
            oof_preds[va_idx, c_idx] = clf.predict_proba(x_np[va_idx])[:, 1]
    per_cls_lp = {
        cls: float(roc_auc_score(y_true[:, c_idx], oof_preds[:, c_idx]))
        for c_idx, cls in enumerate(NIH14_CLASSES)
        if 0 < y_true[:, c_idx].sum() < len(rows)
    }

    metrics = {
        "n_eval": len(rows),
        "zs_macro_auroc": float(np.mean(list(per_cls_zs.values()))),
        "zs_bootstrap_ci95": bootstrap_macro_auroc_ci(y_true, zs_scores, groups, n_boot=500, seed=seed),
        "zs_sick_vs_sick_macro_auroc": float(np.mean(list(per_cls_svs.values()))),
        "linear_probe_macro_auroc": float(np.mean(list(per_cls_lp.values()))),
        "per_class_zs_auroc": per_cls_zs,
        "per_class_sick_vs_sick_auroc": per_cls_svs,
        "per_class_linear_probe_auroc": per_cls_lp,
    }
    cache = {
        "rows": rows,
        "img_embs": img_embs,
        "img_to_idx": {r["image"]: idx for idx, r in enumerate(rows)},
        "label_sets": [frozenset(r.get("pos_labels", [])) for r in rows],
    }
    return metrics, cache


def eval_raddelta_and_cir(
    evaluator: ClipstralEvaluator,
    data_dir: Path,
    nih_cache: dict[str, Any],
    *,
    cir_beta: float = 0.45,
) -> dict[str, Any]:
    pairs = load_jsonl(data_dir / "eval_delta_pairs.jsonl")
    img_embs = nih_cache["img_embs"]
    img_to_idx = nih_cache["img_to_idx"]
    label_sets = nih_cache["label_sets"]

    valid = [p for p in pairs if p["image_a"] in img_to_idx and p["image_b"] in img_to_idx]
    ia = torch.tensor([img_to_idx[p["image_a"]] for p in valid], dtype=torch.long)
    ib = torch.tensor([img_to_idx[p["image_b"]] for p in valid], dtype=torch.long)
    tab = evaluator.encode_texts([p["delta_text_ab"] for p in valid])
    tba = evaluator.encode_texts([p["delta_text_ba"] for p in valid])

    ea, eb = img_embs[ia], img_embs[ib]
    diff = F.normalize(eb - ea, p=2, dim=-1, eps=1e-6)
    sp = (diff * tab).sum(dim=-1)
    sn_txt = (diff * tba).sum(dim=-1)

    is_svs = torch.tensor([p.get("pair_type") == "sick_vs_sick" for p in valid], dtype=torch.bool)
    is_nvs = ~is_svs

    # Composed Image Retrieval (CIR): query = norm(e_a + beta * t_ab)
    q_cir = F.normalize(ea + cir_beta * tab, p=2, dim=-1, eps=1e-6)
    sim = q_cir @ img_embs.t()
    sim[torch.arange(len(valid)), ia] = -1e4
    top5 = sim.topk(k=5, dim=-1).indices.numpy()

    exact_set_hits = []
    added_precs = []
    for idx, p in enumerate(valid):
        tgt_set = label_sets[int(ib[idx].item())]
        added = set(p.get("added_findings") or p.get("added") or p.get("added_labels") or [])
        cand_sets = [label_sets[j] for j in top5[idx]]
        exact_set_hits.append(1.0 if any(cs == tgt_set for cs in cand_sets) else 0.0)
        if added:
            added_precs.append(float(np.mean([1.0 if added.issubset(cs) else 0.0 for cs in cand_sets])))

    return {
        "n_pairs": len(valid),
        "delta_dir_acc_overall": float((sp > 0).float().mean().item()),
        "delta_dir_acc_sick_vs_sick": float((sp[is_svs] > 0).float().mean().item()) if is_svs.any() else float("nan"),
        "delta_dir_acc_normal_vs_sick": float((sp[is_nvs] > 0).float().mean().item())
        if is_nvs.any()
        else float("nan"),
        "delta_txt_antisym_acc_overall": float((sp > sn_txt).float().mean().item()),
        "delta_txt_antisym_acc_sick_vs_sick": (
            float((sp[is_svs] > sn_txt[is_svs]).float().mean().item()) if is_svs.any() else float("nan")
        ),
        "cir_clinical_exact_set_hit5": float(np.mean(exact_set_hits)) if exact_set_hits else float("nan"),
        "cir_added_finding_prec5": float(np.mean(added_precs)) if added_precs else float("nan"),
    }


def eval_retrieval_jsonl(evaluator: ClipstralEvaluator, data_dir: Path, jsonl_name: str) -> dict[str, Any]:
    rows = load_jsonl(data_dir / jsonl_name)
    img_embs = evaluator.encode_images([data_dir / r["image"] for r in rows])
    txt_embs = evaluator.encode_texts([r["text_long"] for r in rows])
    out = compute_retrieval_recalls(img_embs @ txt_embs.t())
    out["n_eval"] = len(rows)
    return out


def eval_rexgradient(evaluator: ClipstralEvaluator, data_dir: Path) -> dict[str, Any]:
    rows = load_jsonl(data_dir / "eval_rexgradient.jsonl")
    img_embs = evaluator.encode_images([data_dir / r["image"] for r in rows])
    txt_embs = evaluator.encode_texts([r["text_long"] for r in rows])
    ret = compute_retrieval_recalls(img_embs @ txt_embs.t())
    all_labels = sorted({lbl for r in rows for lbl in (r.get("pos_labels", []) + r.get("neg_labels", []))})
    per_cls: dict[str, float] = {}
    if all_labels:
        pos_protos, neg_protos = [], []
        for lbl in all_labels:
            clean = lbl.replace("_", " ").lower()
            pe = evaluator.encode_texts(
                [f"chest X-ray showing {clean}", f"frontal chest radiograph with {clean}"]
            ).mean(dim=0)
            ne = evaluator.encode_texts(
                [f"chest X-ray with no {clean}", f"normal chest radiograph without {clean}"]
            ).mean(dim=0)
            pos_protos.append(F.normalize(pe, p=2, dim=-1))
            neg_protos.append(F.normalize(ne, p=2, dim=-1))
        zs = (img_embs @ torch.stack(pos_protos).t() - img_embs @ torch.stack(neg_protos).t()).numpy()
        y_true = np.zeros((len(rows), len(all_labels)), dtype=np.int32)
        l2i = {lbl: idx for idx, lbl in enumerate(all_labels)}
        for i, r in enumerate(rows):
            for lbl in r.get("pos_labels", []):
                if lbl in l2i:
                    y_true[i, l2i[lbl]] = 1
        for c_idx, lbl in enumerate(all_labels):
            if 5 <= y_true[:, c_idx].sum() <= len(rows) - 5:
                per_cls[lbl] = float(roc_auc_score(y_true[:, c_idx], zs[:, c_idx]))
    return {
        "n_eval": len(rows),
        "retrieval": ret,
        "zs_macro_auroc": float(np.mean(list(per_cls.values()))) if per_cls else float("nan"),
        "per_class_zs_auroc": per_cls,
    }


def eval_ct_rate_3d(evaluator: ClipstralEvaluator, data_dir_3d: Path, *, mode: str = "3d") -> dict[str, Any]:
    rows = load_jsonl(data_dir_3d / "eval.jsonl")
    vol_embs = evaluator.encode_volumes_3d([data_dir_3d / r["volume_path"] for r in rows], mode=mode)
    txt_embs = evaluator.encode_texts([r["text_long"] for r in rows])
    ret = compute_retrieval_recalls(vol_embs @ txt_embs.t())

    all_labels = sorted({lbl for r in rows for lbl in (r.get("pos_labels", []) + r.get("neg_labels", []))})
    pos_protos, neg_protos = [], []
    for lbl in all_labels:
        clean = lbl.replace("_", " ").lower()
        pe = evaluator.encode_texts([f"chest CT showing {clean}", f"3D thoracic CT scan with {clean}"]).mean(dim=0)
        ne = evaluator.encode_texts([f"chest CT with no {clean}", f"normal chest CT without {clean}"]).mean(dim=0)
        pos_protos.append(F.normalize(pe, p=2, dim=-1))
        neg_protos.append(F.normalize(ne, p=2, dim=-1))
    zs = (vol_embs @ torch.stack(pos_protos).t() - vol_embs @ torch.stack(neg_protos).t()).numpy()

    y_true = np.zeros((len(rows), len(all_labels)), dtype=np.int32)
    l2i = {lbl: idx for idx, lbl in enumerate(all_labels)}
    for i, r in enumerate(rows):
        for lbl in r.get("pos_labels", []):
            if lbl in l2i:
                y_true[i, l2i[lbl]] = 1
    per_cls = {
        lbl: float(roc_auc_score(y_true[:, c_idx], zs[:, c_idx]))
        for c_idx, lbl in enumerate(all_labels)
        if 0 < y_true[:, c_idx].sum() < len(rows)
    }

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
        valid = [
            p
            for p in pairs
            if (p.get("volume_a_path") or p.get("volume_a", "")) in p2i
            and (p.get("volume_b_path") or p.get("volume_b", "")) in p2i
        ]
        if valid:

            def _fmt_3d(pos_add: list[str], pos_rem: list[str]) -> str:
                parts = []
                if pos_add:
                    parts.append("additionally shows " + ", ".join(pos_add))
                if pos_rem:
                    parts.append("no longer shows " + ", ".join(pos_rem))
                if not parts:
                    return "Compared to the reference 3D chest CT, the target scan has similar thoracic findings."
                return f"Compared to the reference 3D chest CT, the target scan {' and '.join(parts)}."

            def _delta_texts(p: dict[str, Any]) -> tuple[str, str]:
                if "delta_text_ab" in p and "delta_text_ba" in p:
                    return p["delta_text_ab"], p["delta_text_ba"]
                added = [x.replace("_", " ").lower() for x in (p.get("added_labels") or p.get("added_findings") or [])]
                removed = [
                    x.replace("_", " ").lower() for x in (p.get("removed_labels") or p.get("removed_findings") or [])
                ]
                return _fmt_3d(added, removed), _fmt_3d(removed, added)

            ia = torch.tensor([p2i[p.get("volume_a_path") or p["volume_a"]] for p in valid], dtype=torch.long)
            ib = torch.tensor([p2i[p.get("volume_b_path") or p["volume_b"]] for p in valid], dtype=torch.long)
            dt_pairs = [_delta_texts(p) for p in valid]
            tab = evaluator.encode_texts([x[0] for x in dt_pairs])
            tba = evaluator.encode_texts([x[1] for x in dt_pairs])
            diff = F.normalize(vol_embs[ib] - vol_embs[ia], p=2, dim=-1, eps=1e-6)
            sp = (diff * tab).sum(dim=-1)
            sn_txt = (diff * tba).sum(dim=-1)
            out["delta_3d"] = {
                "n_pairs": len(valid),
                "dir_acc": float((sp > 0).float().mean().item()),
                "txt_antisym_acc": float((sp > sn_txt).float().mean().item()),
            }
    return out


def _maybe_extract_tar(snap: Path, name: str, cache_root: Path) -> Path | None:
    unpacked = snap / name
    if unpacked.is_dir():
        return unpacked
    tar_path = snap / f"{name}.tar"
    if not tar_path.exists():
        return None
    target_dir = cache_root / name
    sentinel = target_dir / ".extracted"
    if not sentinel.exists():
        cache_root.mkdir(parents=True, exist_ok=True)
        logger.info("Extracting %s -> %s", tar_path.name, cache_root)
        with tarfile.open(tar_path, "r") as tf:
            tf.extractall(path=cache_root, filter="data")
        sentinel.write_text("ok\n", encoding="utf-8")
    return target_dir if target_dir.is_dir() else None


def _resolve_eval_dirs(args: argparse.Namespace) -> tuple[Path | None, Path | None, Path | None]:
    if args.hf_eval_repo:
        snap = Path(snapshot_download(repo_id=args.hf_eval_repo, repo_type="dataset"))
        cache_base = Path(os.environ.get("RADSTRAL_EVAL_CACHE", str(Path.home() / ".cache" / "radstral_eval")))
        cache_root = cache_base / snap.name
        d2 = _maybe_extract_tar(snap, "eval_2d", cache_root) or snap
        d3 = _maybe_extract_tar(snap, "eval_3d_ct", cache_root)
        dg = _maybe_extract_tar(snap, "eval_general", cache_root)
        return d2, d3, dg
    return (
        Path(args.data_2d) if args.data_2d else None,
        Path(args.data_3d) if args.data_3d else None,
        Path(args.data_general) if args.data_general else None,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    parser = argparse.ArgumentParser(description="Halo zero-token Radstral 2D+3D radiology benchmark")
    parser.add_argument("--model", type=str, default=CLIPSTRAL_REPO)
    parser.add_argument("--base_repo", type=str, default=CLIPSTRAL_REPO)
    parser.add_argument("--wise_alpha", type=float, default=None)
    parser.add_argument("--image_size", type=int, default=448)
    parser.add_argument("--hf_eval_repo", type=str, default=None)
    parser.add_argument("--data_2d", "--data-2d", type=str, default="data/full_2d")
    parser.add_argument("--data_3d", "--data-3d", type=str, default="data/full_3d_ct")
    parser.add_argument("--data_general", type=str, default="data/eval_general")
    parser.add_argument("--skip_3d", action="store_true")
    parser.add_argument("--skip_general", action="store_true")
    parser.add_argument("--ct_mode", choices=["3d", "2d_mean", "both"], default="both")
    parser.add_argument("--cir_beta", type=float, default=0.45)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--trackio_project", type=str, default=None)
    parser.add_argument("--trackio_run", type=str, default=None)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    t0 = time.time()
    d2, d3, dg = _resolve_eval_dirs(args)
    evaluator = ClipstralEvaluator(
        args.model,
        base_repo=args.base_repo,
        device=args.device,
        image_size=args.image_size,
        wise_alpha=args.wise_alpha,
    )

    model_label = Path(args.model).name if Path(args.model).is_absolute() else args.model
    results: dict[str, Any] = {
        "model_name": evaluator.name,
        "model": model_label,
        "wise_alpha": args.wise_alpha,
        "image_size": args.image_size,
        "seed": args.seed,
    }

    if d2 is not None and (d2 / "eval_nih14.jsonl").exists():
        nih_metrics, nih_cache = eval_nih14(evaluator, d2, seed=args.seed)
        results["nih14"] = nih_metrics
        if (d2 / "eval_delta_pairs.jsonl").exists():
            results["raddelta_2d"] = eval_raddelta_and_cir(evaluator, d2, nih_cache, cir_beta=args.cir_beta)
    if d2 is not None and (d2 / "eval_rocov2.jsonl").exists():
        results["rocov2"] = eval_retrieval_jsonl(evaluator, d2, "eval_rocov2.jsonl")
    if d2 is not None and (d2 / "eval_rexgradient.jsonl").exists():
        results["rexgradient"] = eval_rexgradient(evaluator, d2)
    if not args.skip_3d and d3 is not None and (d3 / "eval.jsonl").exists():
        modes = ["3d", "2d_mean"] if args.ct_mode == "both" else [args.ct_mode]
        results["ct_rate_3d"] = {m: eval_ct_rate_3d(evaluator, d3, mode=m) for m in modes}
    if not args.skip_general and dg is not None and (dg / "eval_flickr8k.jsonl").exists():
        results["general_flickr8k"] = eval_retrieval_jsonl(evaluator, dg, "eval_flickr8k.jsonl")

    ran_suites = [
        k for k in ("nih14", "raddelta_2d", "rocov2", "rexgradient", "ct_rate_3d", "general_flickr8k") if k in results
    ]
    if args.hf_eval_repo:
        expected = ["nih14", "raddelta_2d", "rocov2"]
        if not args.skip_general:
            expected.append("general_flickr8k")
        missing = [k for k in expected if k not in results]
        if missing:
            raise RuntimeError(f"HF eval repo {args.hf_eval_repo!r} missing expected benchmark suites: {missing}")
    elif not ran_suites:
        raise RuntimeError(f"No evaluation datasets found (checked data_2d={d2}, data_3d={d3}, data_general={dg}).")

    results["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    logger.info("=== RADSTRAL EVAL (%s, seed=%d, %.2fs) ===", evaluator.name, args.seed, results["elapsed_sec"])
    if "nih14" in results:
        n = results["nih14"]
        ci = n["zs_bootstrap_ci95"]
        logger.info(
            "  NIH14   | ZS=%.4f [%.4f, %.4f] | SvS=%.4f | LP=%.4f",
            n["zs_macro_auroc"],
            ci["ci95_lo"],
            ci["ci95_hi"],
            n["zs_sick_vs_sick_macro_auroc"],
            n["linear_probe_macro_auroc"],
        )
    if "raddelta_2d" in results:
        d = results["raddelta_2d"]
        logger.info(
            "  Delta2D | Dir=%.4f (SvS=%.4f) | AntiS=%.4f | CIR@5=%.4f AddP@5=%.4f",
            d["delta_dir_acc_overall"],
            d["delta_dir_acc_sick_vs_sick"],
            d["delta_txt_antisym_acc_overall"],
            d["cir_clinical_exact_set_hit5"],
            d["cir_added_finding_prec5"],
        )
    if "rocov2" in results:
        r = results["rocov2"]
        logger.info("  ROCOv2  | R@1=%.4f | R@5=%.4f | R@10=%.4f", r["mean_r1"], r["mean_r5"], r["mean_r10"])
    if "rexgradient" in results:
        rx = results["rexgradient"]
        rr = rx["retrieval"]
        logger.info(
            "  ReX160  | ZS=%.4f | R@1=%.4f R@5=%.4f R@10=%.4f",
            rx["zs_macro_auroc"],
            rr["mean_r1"],
            rr["mean_r5"],
            rr["mean_r10"],
        )
    for m, c in results.get("ct_rate_3d", {}).items():
        cr = c["retrieval"]
        dstr = f" | DeltaDir={c['delta_3d']['dir_acc']:.4f}" if "delta_3d" in c else ""
        logger.info(
            "  CT-3D(%-7s) | ZS=%.4f | R@1=%.4f R@5=%.4f%s",
            m,
            c["zs_macro_auroc"],
            cr["mean_r1"],
            cr["mean_r5"],
            dstr,
        )
    if "general_flickr8k" in results:
        g = results["general_flickr8k"]
        logger.info("  GenF8k  | R@1=%.4f | R@5=%.4f | R@10=%.4f", g["mean_r1"], g["mean_r5"], g["mean_r10"])

    if args.trackio_project and _trackio is not None and os.environ.get("HF_HUB_OFFLINE") != "1":
        try:
            run_name = args.trackio_run or f"eval_{out_path.stem}"
            _trackio.init(
                project=args.trackio_project,
                name=run_name,
                group="eval",
                config={
                    "model": args.model,
                    "wise_alpha": args.wise_alpha,
                    "image_size": args.image_size,
                    "seed": args.seed,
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
                    "cir_clinical_exact_set_hit5",
                    "cir_added_finding_prec5",
                ):
                    if np.isfinite(results["raddelta_2d"][k]):
                        flat[f"eval/raddelta_{k}"] = float(results["raddelta_2d"][k])
            if "rocov2" in results:
                for k in ("mean_r1", "mean_r5", "mean_r10"):
                    flat[f"eval/rocov2_{k}"] = float(results["rocov2"][k])
            if "rexgradient" in results:
                if np.isfinite(results["rexgradient"]["zs_macro_auroc"]):
                    flat["eval/rexgradient_zs_auroc"] = float(results["rexgradient"]["zs_macro_auroc"])
                for k in ("mean_r1", "mean_r5", "mean_r10"):
                    flat[f"eval/rexgradient_{k}"] = float(results["rexgradient"]["retrieval"][k])
            for m, c in results.get("ct_rate_3d", {}).items():
                flat[f"eval/ct3d_{m}_zs_auroc"] = float(c["zs_macro_auroc"])
                for k in ("mean_r1", "mean_r5", "mean_r10"):
                    flat[f"eval/ct3d_{m}_{k}"] = float(c["retrieval"][k])
                if "delta_3d" in c:
                    flat[f"eval/ct3d_{m}_delta_dir"] = float(c["delta_3d"]["dir_acc"])
            if "general_flickr8k" in results:
                for k in ("mean_r1", "mean_r5", "mean_r10"):
                    flat[f"eval/general_flickr8k_{k}"] = float(results["general_flickr8k"][k])
            _trackio.log(flat, step=0)
            _trackio.finish()
        except Exception as exc:
            logger.warning("Trackio logging skipped (%s)", exc)


if __name__ == "__main__":
    main()
