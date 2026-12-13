"""Clinical Atlas Image-to-Image Case Retrieval & Text-vs-Image Distance Geometry Benchmark.

Evaluates frozen vision-language encoders on:
1. Real clinical Image-to-Image ("Inteligentny Atlas") case retrieval (leave-one-patient-out):
   - Multi-label clinical Jaccard@5 (overall, sick-only, comorbid >=2 findings)
   - Exact pathology-set Hit@5, Clinical NDCG@5/@10, Rare/Critical Pathology Macro-P@5
   - Distance-weighted k-NN visual-atlas diagnostic Macro-AUROC (no text prompts!)
   - Report-to-report clinical similarity of visually retrieved neighbors via independent frozen BGE-M3
2. Text-distance vs Image-distance geometry diagnostics:
   - Spearman rho(S_II, S_TT_self), rho(S_II, S_TT_ref), rho(S_TT_self, S_TT_ref), rho(S_II, S_YY)
   - Cross-modal difference isometry E[cos(norm(I_B - I_A), norm(T_B - T_A))]
   - Anisotropy, Effective Rank (eRank), Modality Gap ||mu_I - mu_T||_2, k-NN Hubness
   - Zero-training post-hoc Centering & CSLS probes on both I2I Atlas and I2T/T2I Retrieval.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from transformers import AutoModel, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
HALO_ROOT = SCRIPT_DIR.parents[1]
DATA_ROOT = Path("/ai/projects/neuroai/radstral/data")
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(HALO_ROOT / "scripts" / "benchmarks"))
from eval_radstral import CLIPSTRAL_REPO, ClipstralEvaluator  # noqa: E402
from external_ood_encoders import load_biomedclip, load_medimageinsight, load_medsiglip  # noqa: E402

logger = logging.getLogger(__name__)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_dataset_spec(name: str) -> dict[str, Any]:
    """Return standardized rows (image/volume path, patient_id, binary label matrix, report text)."""
    if name == "chexpert":
        base = DATA_ROOT / "external_ood_eval"
        rows = read_jsonl(base / "chexpert.jsonl")
        all_keys = [k for k in rows[0]["labels"] if k != "No Finding"]
        return {
            "kind": "2d",
            "paths": [base / r["image"] for r in rows],
            "pids": [str(r.get("patient_id") or r["id"]) for r in rows],
            "label_names": all_keys,
            "Y": np.array([[int(r["labels"][k] > 0) for k in all_keys] for r in rows], dtype=np.float32),
            "texts": None,
            "ids": [str(r["id"]) for r in rows],
        }
    if name == "vindr_cxr":
        base = DATA_ROOT / "external_ood_eval"
        rows = read_jsonl(base / "vindr_cxr.jsonl")
        all_keys = list(rows[0]["labels"].keys())
        return {
            "kind": "2d",
            "paths": [base / r["image"] for r in rows],
            "pids": [str(r.get("patient_id") or r["id"]) for r in rows],
            "label_names": all_keys,
            "Y": np.array([[int(r["labels"][k] > 0) for k in all_keys] for r in rows], dtype=np.float32),
            "texts": None,
            "ids": [str(r["id"]) for r in rows],
        }
    if name == "padchest_gr":
        base = DATA_ROOT / "external_ood_eval"
        rows = read_jsonl(base / "padchest_gr.jsonl")
        return {
            "kind": "2d",
            "paths": [base / r["image"] for r in rows],
            "pids": [str(r.get("patient_id") or r["id"]) for r in rows],
            "label_names": None,
            "Y": None,
            "texts": [str(r["report_en"]) for r in rows],
            "ids": [str(r["id"]) for r in rows],
        }
    if name == "iu_xray":
        base = DATA_ROOT / "external_ood_eval"
        rows = read_jsonl(base / "iu_xray.jsonl")
        return {
            "kind": "2d",
            "paths": [base / r["image"] for r in rows],
            "pids": [str(r.get("patient_id") or r["id"]) for r in rows],
            "label_names": None,
            "Y": None,
            "texts": [str(r["report"]) for r in rows],
            "ids": [str(r["id"]) for r in rows],
        }
    if name == "lidc_idri":
        base = DATA_ROOT / "external_ood_eval"
        rows = read_jsonl(base / "lidc_idri.jsonl")
        all_keys = list(rows[0]["labels"].keys())
        return {
            "kind": "3d",
            "paths": [base / r["volume_path"] for r in rows],
            "pids": [str(r.get("patient_id") or r["id"]) for r in rows],
            "label_names": all_keys,
            "Y": np.array([[int(r["labels"][k] > 0) for k in all_keys] for r in rows], dtype=np.float32),
            "texts": None,
            "ids": [str(r["id"]) for r in rows],
        }
    if name in ("ct_rate_heldout", "dev_ct_rate"):
        base = DATA_ROOT / ("heldout_eval_3d_ct" if name == "ct_rate_heldout" else "sota_3d")
        rows = read_jsonl(base / "eval.jsonl")
        all_keys = sorted({lbl for r in rows for lbl in (r.get("pos_labels") or []) + (r.get("neg_labels") or [])})
        Y = np.zeros((len(rows), len(all_keys)), dtype=np.float32)
        k2i = {k: i for i, k in enumerate(all_keys)}
        for i, r in enumerate(rows):
            for lbl in r.get("pos_labels") or []:
                if lbl in k2i:
                    Y[i, k2i[lbl]] = 1.0
        return {
            "kind": "3d",
            "paths": [base / r["volume_path"] for r in rows],
            "pids": [str(r.get("patient_id") or r["id"]) for r in rows],
            "label_names": all_keys,
            "Y": Y,
            "texts": [str(r["text_long"]) for r in rows],
            "ids": [str(r["id"]) for r in rows],
        }
    if name == "dev_nih14":
        base = DATA_ROOT / "sota_2d"
        rows = read_jsonl(base / "eval_nih14.jsonl")
        all_keys = sorted({lbl for r in rows for lbl in (r.get("pos_labels") or [])})
        Y = np.zeros((len(rows), len(all_keys)), dtype=np.float32)
        k2i = {k: i for i, k in enumerate(all_keys)}
        for i, r in enumerate(rows):
            for lbl in r.get("pos_labels") or []:
                if lbl in k2i:
                    Y[i, k2i[lbl]] = 1.0
        return {
            "kind": "2d",
            "paths": [base / r["image"] for r in rows],
            "pids": [str(r.get("patient_id") or r["id"]) for r in rows],
            "label_names": all_keys,
            "Y": Y,
            "texts": [str(r["text_long"]) for r in rows],
            "ids": [str(r["id"]) for r in rows],
        }
    if name == "dev_rexgradient":
        base = DATA_ROOT / "sota_2d"
        rows = read_jsonl(base / "eval_rexgradient.jsonl")
        all_keys = sorted({lbl for r in rows for lbl in (r.get("pos_labels") or []) + (r.get("neg_labels") or [])})
        Y = np.zeros((len(rows), len(all_keys)), dtype=np.float32)
        k2i = {k: i for i, k in enumerate(all_keys)}
        for i, r in enumerate(rows):
            for lbl in r.get("pos_labels") or []:
                if lbl in k2i:
                    Y[i, k2i[lbl]] = 1.0
        return {
            "kind": "2d",
            "paths": [base / r["image"] for r in rows],
            "pids": [str(r.get("patient_id") or r["id"]) for r in rows],
            "label_names": all_keys,
            "Y": Y,
            "texts": [str(r["text_long"]) for r in rows],
            "ids": [str(r["id"]) for r in rows],
        }
    if name == "dev_rocov2":
        base = DATA_ROOT / "sota_2d"
        rows = read_jsonl(base / "eval_rocov2.jsonl")
        return {
            "kind": "2d",
            "paths": [base / r["image"] for r in rows],
            "pids": [str(r.get("patient_id") or r["id"]) for r in rows],
            "label_names": None,
            "Y": None,
            "texts": [str(r["text_long"]) for r in rows],
            "ids": [str(r["id"]) for r in rows],
        }
    raise ValueError(f"Unknown dataset: {name}")


def build_ref_text_embeddings(cache_dir: Path, datasets: list[str]) -> None:
    """Compute frozen independent BGE-M3 report embeddings once and cache to disk."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    needed = [
        d
        for d in datasets
        if load_dataset_spec(d)["texts"] is not None and not (cache_dir / f"ref_bgem3_{d}.npy").exists()
    ]
    if not needed:
        logger.info("All BGE-M3 reference text embeddings already cached.")
        return

    logger.info("Loading local BAAI/bge-m3 for independent clinical report similarity...")
    tok = AutoTokenizer.from_pretrained("BAAI/bge-m3", local_files_only=True)
    mdl = AutoModel.from_pretrained("BAAI/bge-m3", torch_dtype=torch.bfloat16, local_files_only=True).cuda().eval()

    for ds in needed:
        texts = load_dataset_spec(ds)["texts"]
        embs = []
        with torch.inference_mode():
            for i in range(0, len(texts), 64):
                batch = tok(texts[i : i + 64], padding=True, truncation=True, max_length=512, return_tensors="pt").to(
                    "cuda"
                )
                out = mdl(**batch).last_hidden_state[:, 0]
                embs.append(F.normalize(out.float(), dim=-1).cpu().numpy())
        arr = np.concatenate(embs, axis=0).astype(np.float32)
        np.save(cache_dir / f"ref_bgem3_{ds}.npy", arr)
        logger.info("Saved BGE-M3 ref embeddings for %s: %s", ds, arr.shape)


def _same_patient_mask(pids: list[str]) -> np.ndarray:
    arr = np.array(pids)
    return arr[:, None] == arr[None, :]


def _csls_matrix(sim: np.ndarray, k: int = 10, mask_diag: bool = False) -> np.ndarray:
    """Cross-Domain Similarity Local Scaling (Conneau et al.) to suppress hubness."""
    s = sim.copy()
    if mask_diag:
        np.fill_diagonal(s, -1e9)
    kk = min(k, s.shape[1] - 1)
    r_row = np.partition(s, -kk, axis=1)[:, -kk:].mean(axis=1, keepdims=True)
    r_col = np.partition(s, -kk, axis=0)[-kk:, :].mean(axis=0, keepdims=True)
    return 2.0 * sim - r_row - r_col


def _center_norm(x: np.ndarray) -> np.ndarray:
    c = x - x.mean(axis=0, keepdims=True)
    n = np.linalg.norm(c, axis=-1, keepdims=True).clip(min=1e-8)
    return c / n


def _effective_rank(x: np.ndarray) -> float:
    xc = x - x.mean(axis=0, keepdims=True)
    s = np.linalg.svd(xc, compute_uv=False)
    p = s / np.maximum(s.sum(), 1e-12)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def _hubness_stats(sim: np.ndarray, exclude_mask: np.ndarray, k: int = 5) -> dict[str, float]:
    n = sim.shape[0]
    s = np.where(exclude_mask, -1e9, sim)
    topk = np.argpartition(-s, kth=min(k, n - 1), axis=1)[:, :k]
    counts = np.bincount(topk.ravel(), minlength=n).astype(np.float64)
    mu = counts.mean()
    std = counts.std()
    skew = float(((counts - mu) ** 3).mean() / (std**3 + 1e-12)) if std > 1e-12 else 0.0
    return {
        "hubness_k5_skew": skew,
        "hubness_k5_max": int(counts.max()),
        "hubness_k5_zero_frac": float((counts == 0).mean()),
    }


def _jaccard_matrix(Y: np.ndarray) -> np.ndarray:
    inter = Y @ Y.T
    cnt = Y.sum(axis=1)
    union = cnt[:, None] + cnt[None, :] - inter
    # Both empty (normal-normal) -> 1.0 clinical match
    both_zero = (cnt[:, None] == 0) & (cnt[None, :] == 0)
    jacc = np.where(union > 0, inter / np.maximum(union, 1e-8), np.where(both_zero, 1.0, 0.0))
    return jacc.astype(np.float32)


def _ndcg_at_k(rel_row: np.ndarray, order: np.ndarray, k: int) -> float:
    kk = min(k, len(order))
    if kk == 0:
        return 0.0
    gains = rel_row[order[:kk]]
    disc = 1.0 / np.log2(np.arange(2, kk + 2, dtype=np.float64))
    dcg = float(np.sum(gains * disc))
    ideal = np.sort(rel_row)[::-1][:kk]
    idcg = float(np.sum(ideal * disc))
    return dcg / idcg if idcg > 1e-12 else 0.0


def evaluate_i2i_multilabel(
    sim: np.ndarray,
    Y: np.ndarray,
    label_names: list[str],
    exclude_mask: np.ndarray,
    *,
    prefix: str = "",
) -> dict[str, Any]:
    n = sim.shape[0]
    jacc = _jaccard_matrix(Y)
    exact = np.all(Y[:, None, :] == Y[None, :, :], axis=-1).astype(np.float32)
    num_pos = Y.sum(axis=1)
    is_sick = num_pos >= 1
    is_comorbid = num_pos >= 2

    s_masked = np.where(exclude_mask, -1e9, sim)
    # Sort descending per row
    orders = np.argsort(-s_masked, axis=1)

    j5_all, j10_all, ex5_all, ndcg5_all, ndcg10_all = [], [], [], [], []
    j5_sick, j10_sick, ex5_sick, ndcg5_sick, ndcg10_sick = [], [], [], [], []
    j5_com = []

    for i in range(n):
        valid_order = [j for j in orders[i] if not exclude_mask[i, j]]
        if len(valid_order) < 5:
            continue
        vo = np.array(valid_order, dtype=np.int64)
        top5, top10 = vo[:5], vo[:10]
        j5 = float(jacc[i, top5].mean())
        j10 = float(jacc[i, top10].mean())
        ex5 = float(exact[i, top5].max())
        rel_valid = jacc[i, vo]
        nd5 = _ndcg_at_k(rel_valid, np.arange(len(vo)), 5)
        nd10 = _ndcg_at_k(rel_valid, np.arange(len(vo)), 10)
        j5_all.append(j5)
        j10_all.append(j10)
        ex5_all.append(ex5)
        ndcg5_all.append(nd5)
        ndcg10_all.append(nd10)
        if is_sick[i]:
            j5_sick.append(j5)
            j10_sick.append(j10)
            ex5_sick.append(ex5)
            ndcg5_sick.append(nd5)
            ndcg10_sick.append(nd10)
        if is_comorbid[i]:
            j5_com.append(j5)

    # Per-class P@5 & distance-weighted 10-NN visual-atlas AUROC
    per_cls_p5: dict[str, float] = {}
    knn_preds = np.zeros_like(Y)
    k_nn = min(15, n - 1)
    for i in range(n):
        valid_order = [j for j in orders[i][: k_nn + 10] if not exclude_mask[i, j]][:k_nn]
        if not valid_order:
            continue
        vo = np.array(valid_order, dtype=np.int64)
        w = np.exp(10.0 * (sim[i, vo] - sim[i, vo].max()))
        w = w / w.sum()
        knn_preds[i] = w @ Y[vo]

    per_cls_knn_auc: dict[str, float] = {}
    for c, cname in enumerate(label_names):
        pos_idx = np.where(Y[:, c] > 0.5)[0]
        if len(pos_idx) >= 5:
            p5s = []
            for i in pos_idx:
                top5 = [j for j in orders[i][:15] if not exclude_mask[i, j]][:5]
                if len(top5) == 5:
                    p5s.append(float(Y[top5, c].mean()))
            if p5s:
                per_cls_p5[cname] = float(np.mean(p5s))
        if len(pos_idx) >= 2 and len(pos_idx) < n - 1:
            per_cls_knn_auc[cname] = float(roc_auc_score(Y[:, c], knn_preds[:, c]))

    # Sampled Spearman rho(S_II, S_YY)
    rng = np.random.default_rng(42)
    tri_i, tri_j = np.triu_indices(n, k=1)
    valid_pairs = ~exclude_mask[tri_i, tri_j]
    tri_i, tri_j = tri_i[valid_pairs], tri_j[valid_pairs]
    if len(tri_i) > 50000:
        idx = rng.choice(len(tri_i), size=50000, replace=False)
        tri_i, tri_j = tri_i[idx], tri_j[idx]
    rho_sii_syy = float(spearmanr(sim[tri_i, tri_j], jacc[tri_i, tri_j]).statistic)

    out = {
        f"{prefix}jaccard_at_5_all": float(np.mean(j5_all)) if j5_all else 0.0,
        f"{prefix}jaccard_at_5_sick": float(np.mean(j5_sick)) if j5_sick else 0.0,
        f"{prefix}jaccard_at_10_sick": float(np.mean(j10_sick)) if j10_sick else 0.0,
        f"{prefix}jaccard_at_5_comorbid": float(np.mean(j5_com)) if j5_com else 0.0,
        f"{prefix}exact_set_hit5_all": float(np.mean(ex5_all)) if ex5_all else 0.0,
        f"{prefix}exact_set_hit5_sick": float(np.mean(ex5_sick)) if ex5_sick else 0.0,
        f"{prefix}ndcg_at_5_sick": float(np.mean(ndcg5_sick)) if ndcg5_sick else 0.0,
        f"{prefix}ndcg_at_10_sick": float(np.mean(ndcg10_sick)) if ndcg10_sick else 0.0,
        f"{prefix}macro_class_p5": float(np.mean(list(per_cls_p5.values()))) if per_cls_p5 else 0.0,
        f"{prefix}knn15_macro_auroc": float(np.mean(list(per_cls_knn_auc.values()))) if per_cls_knn_auc else 0.0,
        f"{prefix}spearman_Sii_Syy": rho_sii_syy,
    }
    if not prefix:
        out["per_class_p5"] = per_cls_p5
        out["per_class_knn15_auroc"] = per_cls_knn_auc
    return out


def evaluate_i2i_report_consistency(
    sim_img: np.ndarray,
    ref_txt_embs: np.ndarray,
    exclude_mask: np.ndarray,
    *,
    prefix: str = "",
) -> dict[str, float]:
    n = sim_img.shape[0]
    sim_ref = ref_txt_embs @ ref_txt_embs.T
    s_masked = np.where(exclude_mask, -1e9, sim_img)
    orders = np.argsort(-s_masked, axis=1)

    top5_sims, rand_sims, ndcg10s = [], [], []
    for i in range(n):
        valid = np.where(~exclude_mask[i])[0]
        if len(valid) < 5:
            continue
        vo = np.array([j for j in orders[i] if not exclude_mask[i, j]], dtype=np.int64)
        top5_sims.append(float(sim_ref[i, vo[:5]].mean()))
        rand_sims.append(float(sim_ref[i, valid].mean()))
        # Shift sim_ref to non-negative gains for NDCG
        rel = np.clip(sim_ref[i, vo] - sim_ref[i, vo].min(), 0.0, None)
        ndcg10s.append(_ndcg_at_k(rel, np.arange(len(vo)), 10))

    mean_top5 = float(np.mean(top5_sims))
    mean_rand = float(np.mean(rand_sims))
    return {
        f"{prefix}atlas_ref_sim5": mean_top5,
        f"{prefix}atlas_ref_rand": mean_rand,
        f"{prefix}atlas_ref_lift5": mean_top5 - mean_rand,
        f"{prefix}atlas_ref_ndcg10": float(np.mean(ndcg10s)),
    }


def evaluate_cross_modal_and_geometry(
    img_embs: np.ndarray,
    txt_embs: np.ndarray | None,
    ref_txt_embs: np.ndarray | None,
    exclude_mask: np.ndarray,
) -> dict[str, Any]:
    n = img_embs.shape[0]
    sim_ii = img_embs @ img_embs.T
    off_mask = ~np.eye(n, dtype=bool)
    res: dict[str, Any] = {
        "anisotropy_img": float(sim_ii[off_mask].mean()),
        "anisotropy_img_std": float(sim_ii[off_mask].std()),
        "erank_img": _effective_rank(img_embs),
        **_hubness_stats(sim_ii, exclude_mask, k=5),
    }

    rng = np.random.default_rng(42)
    tri_i, tri_j = np.triu_indices(n, k=1)
    valid = ~exclude_mask[tri_i, tri_j]
    tri_i, tri_j = tri_i[valid], tri_j[valid]
    if len(tri_i) > 50000:
        pick = rng.choice(len(tri_i), size=50000, replace=False)
        tri_i, tri_j = tri_i[pick], tri_j[pick]

    if ref_txt_embs is not None:
        sim_ref = ref_txt_embs @ ref_txt_embs.T
        res["spearman_Sii_Stt_ref"] = float(spearmanr(sim_ii[tri_i, tri_j], sim_ref[tri_i, tri_j]).statistic)

    if txt_embs is not None:
        sim_tt = txt_embs @ txt_embs.T
        sim_it = img_embs @ txt_embs.T
        res["anisotropy_txt"] = float(sim_tt[off_mask].mean())
        res["erank_txt"] = _effective_rank(txt_embs)
        res["spearman_Sii_Stt_self"] = float(spearmanr(sim_ii[tri_i, tri_j], sim_tt[tri_i, tri_j]).statistic)
        if ref_txt_embs is not None:
            sim_ref = ref_txt_embs @ ref_txt_embs.T
            res["spearman_Stt_self_vs_ref"] = float(spearmanr(sim_tt[tri_i, tri_j], sim_ref[tri_i, tri_j]).statistic)

        # Modality gap & cross-modal margins
        mu_i = img_embs.mean(axis=0)
        mu_t = txt_embs.mean(axis=0)
        res["modality_gap_l2"] = float(np.linalg.norm(mu_i - mu_t))
        res["pos_cross_cos"] = float(np.diag(sim_it).mean())
        res["neg_cross_cos"] = float(sim_it[off_mask].mean())
        res["cross_margin"] = res["pos_cross_cos"] - res["neg_cross_cos"]

        # Cross-modal difference isometry: E[cos(norm(I_b - I_a), norm(T_b - T_a))]
        p_n = min(10000, len(tri_i))
        pi, pj = tri_i[:p_n], tri_j[:p_n]
        di = img_embs[pj] - img_embs[pi]
        dt = txt_embs[pj] - txt_embs[pi]
        di_n = di / np.linalg.norm(di, axis=-1, keepdims=True).clip(min=1e-8)
        dt_n = dt / np.linalg.norm(dt, axis=-1, keepdims=True).clip(min=1e-8)
        res["diff_isometry_self"] = float((di_n * dt_n).sum(axis=-1).mean())

        # Raw vs Centered vs CSLS I2T & T2I retrieval
        def _ret(S: np.ndarray) -> tuple[float, float, float, float]:
            ranks_i2t = (np.diag(S)[:, None] < S).sum(axis=1)
            ranks_t2i = (np.diag(S)[:, None] < S.T).sum(axis=1)
            return (
                float((ranks_i2t < 1).mean()),
                float((ranks_i2t < 5).mean()),
                float((ranks_t2i < 1).mean()),
                float((ranks_t2i < 5).mean()),
            )

        i1, i5, t1, t5 = _ret(sim_it)
        res["i2t_r1_raw"] = i1
        res["i2t_r5_raw"] = i5
        res["t2i_r1_raw"] = t1
        res["t2i_r5_raw"] = t5
        res["mean_r1_raw"] = 0.5 * (i1 + t1)

        sim_it_c = _center_norm(img_embs) @ _center_norm(txt_embs).T
        ci1, ci5, ct1, ct5 = _ret(sim_it_c)
        res["i2t_r1_centered"] = ci1
        res["i2t_r5_centered"] = ci5
        res["mean_r1_centered"] = 0.5 * (ci1 + ct1)

        sim_it_csls = _csls_matrix(sim_it, k=10, mask_diag=False)
        si1, si5, st1, st5 = _ret(sim_it_csls)
        res["i2t_r1_csls"] = si1
        res["i2t_r5_csls"] = si5
        res["mean_r1_csls"] = 0.5 * (si1 + st1)

    return res


def load_encoder(args: argparse.Namespace):
    if args.checkpoint or args.baseline == "base":
        return ClipstralEvaluator(args.checkpoint or CLIPSTRAL_REPO, image_size=args.image_size), True
    factories = {
        "medsiglip": load_medsiglip,
        "biomedclip": load_biomedclip,
        "medimageinsight": load_medimageinsight,
    }
    return factories[args.baseline](), False


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-ref-text", action="store_true")
    parser.add_argument("--model-name", type=str)
    parser.add_argument("--checkpoint", type=str)
    parser.add_argument("--baseline", choices=("base", "medsiglip", "biomedclip", "medimageinsight"))
    parser.add_argument("--image-size", type=int, default=560)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=[
            "chexpert",
            "vindr_cxr",
            "padchest_gr",
            "iu_xray",
            "lidc_idri",
            "ct_rate_heldout",
            "dev_nih14",
            "dev_rexgradient",
            "dev_rocov2",
            "dev_ct_rate",
        ],
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("/home/neuroai/aleksander/radstral_micro_exps/atlas_cache")
    )
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    if args.build_ref_text:
        build_ref_text_embeddings(args.cache_dir, args.datasets)
        return

    assert args.model_name and args.out_json, "--model-name and --out-json required"
    encoder, is_clipstral = load_encoder(args)

    results: dict[str, Any] = {
        "model_name": args.model_name,
        "source": args.checkpoint or args.baseline,
        "image_size": args.image_size if is_clipstral else "native",
        "datasets": {},
    }

    for ds_name in args.datasets:
        logger.info("[%s] Evaluating %s ...", args.model_name, ds_name)
        spec = load_dataset_spec(ds_name)
        emb_file = args.cache_dir / f"emb_{args.model_name}_{ds_name}.npz"
        if emb_file.exists():
            arc = np.load(emb_file)
            img_embs = arc["img"].astype(np.float32)
            txt_embs = arc["txt"].astype(np.float32) if "txt" in arc else None
        else:
            if spec["kind"] == "3d":
                mode = "3d" if is_clipstral else "2d_mean"
                img_embs = encoder.encode_volumes_3d(spec["paths"], mode=mode, batch_size=2).float().numpy()
            else:
                img_embs = encoder.encode_images(spec["paths"], batch_size=args.batch_size).float().numpy()
            txt_embs = encoder.encode_texts(spec["texts"]).float().numpy() if spec["texts"] is not None else None
            save_dict = {"img": img_embs.astype(np.float16)}
            if txt_embs is not None:
                save_dict["txt"] = txt_embs.astype(np.float16)
            np.savez_compressed(emb_file, **save_dict)

        ref_path = args.cache_dir / f"ref_bgem3_{ds_name}.npy"
        ref_txt_embs = np.load(ref_path).astype(np.float32) if ref_path.exists() else None
        exclude_mask = _same_patient_mask(spec["pids"])

        sim_raw = img_embs @ img_embs.T
        sim_cen = _center_norm(img_embs) @ _center_norm(img_embs).T
        sim_csls = _csls_matrix(sim_raw, k=10, mask_diag=True)

        ds_res: dict[str, Any] = {"n": int(img_embs.shape[0])}
        ds_res["geometry"] = evaluate_cross_modal_and_geometry(img_embs, txt_embs, ref_txt_embs, exclude_mask)

        if spec["Y"] is not None:
            ds_res["atlas_labels"] = evaluate_i2i_multilabel(sim_raw, spec["Y"], spec["label_names"], exclude_mask)
            ds_res["atlas_labels_centered"] = evaluate_i2i_multilabel(
                sim_cen, spec["Y"], spec["label_names"], exclude_mask, prefix="cen_"
            )
            ds_res["atlas_labels_csls"] = evaluate_i2i_multilabel(
                sim_csls, spec["Y"], spec["label_names"], exclude_mask, prefix="csls_"
            )

        if ref_txt_embs is not None:
            ds_res["atlas_report"] = evaluate_i2i_report_consistency(sim_raw, ref_txt_embs, exclude_mask)
            ds_res["atlas_report_centered"] = evaluate_i2i_report_consistency(
                sim_cen, ref_txt_embs, exclude_mask, prefix="cen_"
            )
            ds_res["atlas_report_csls"] = evaluate_i2i_report_consistency(
                sim_csls, ref_txt_embs, exclude_mask, prefix="csls_"
            )

        results["datasets"][ds_name] = ds_res
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        logger.info(
            "[%s] Done %s | aniso_I=%.3f erank_I=%.1f rho_II_TT=%.3f",
            args.model_name,
            ds_name,
            ds_res["geometry"]["anisotropy_img"],
            ds_res["geometry"]["erank_img"],
            ds_res["geometry"].get("spearman_Sii_Stt_self", float("nan")),
        )


if __name__ == "__main__":
    main()
