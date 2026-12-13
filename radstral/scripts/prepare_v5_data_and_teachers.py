#!/usr/bin/env python3
"""Prepare Radstral-1B v5 training manifests (API-free) and precompute frozen text-teacher embeddings.

1. 2D (`data/sota_2d/train_v5.jsonl`):
   - Preserves all 290,146 rows from `train_v4_tf.jsonl` losslessly.
   - Extracts high-precision, sentence-level negation-aware `extra_pos_labels` / `extra_neg_labels` on
     ReXGradient (`cxr14_rex`) for 6 high-value non-NIH14 concepts:
     Support_Devices, Aortic_Enlargement, Calcification, ILD, Lung_Opacity, Fracture.
2. 3D (`data/sota_3d/train_v5.jsonl`):
   - Preserves all 8,874 rows from `train_v4_tf.jsonl`.
   - Removes chest-contaminated `hard_neg_text` on `abdomen_atlas` rows.
   - Repairs truncated `text_short` rows (e.g. `'1. Massively enlarged spleen. 2.'`) on `abdomen_atlas` & `totalseg_mri`.
3. Offline Frozen Teacher Text-Distance Embeddings (float16, L2-normalized):
   - `BAAI/bge-m3` (1024-d) + `microsoft/BiomedVLP-CXR-BERT-specialized` (128-d projected) -> 1152-d unit vectors.
   - 2D: sqrt(0.55)*BGE-M3 || sqrt(0.45)*CXR-BERT
   - 3D: sqrt(0.70)*BGE-M3 || sqrt(0.30)*CXR-BERT
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

logger = logging.getLogger(__name__)

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_NEG_PREFIX_RE = re.compile(
    r"\b(no|without|absent|absence\s+of|negative\s+for|free\s+of|denies|resolved|resolution\s+of|"
    r"no\s+evidence\s+of|no\s+sign(?:s)?\s+of|no\s+definite|no\s+acute|no\s+focal|no\s+new|"
    r"no\s+displaced|no\s+obvious|no\s+gross|not\s+seen|not\s+identified|not\s+detected|"
    r"unremarkable|within\s+normal\s+limits|normal|intact|clear)\b",
    re.IGNORECASE,
)

# High-precision patterns for the 6 extra CXR concepts
_EXTRA_PATTERNS: dict[str, dict[str, re.Pattern[str]]] = {
    "Support_Devices": {
        "pos": re.compile(
            r"\b("
            r"pacemaker|defibrillator|aicd|icd\b|pacer\s+leads?|cardiac\s+leads?|"
            r"endotracheal\s+tube|\bett\b|tracheostomy|trach\s+tube|"
            r"central\s+venous\s+(?:catheter|line)|central\s+line|\bcvc\b|\bpicc\b|"
            r"port[- ]?a[- ]?cath|mediport|infusion\s+port|vascular\s+port|tunneled\s+catheter|"
            r"dialysis\s+catheter|swan[- ]?ganz|pulmonary\s+artery\s+catheter|"
            r"nasogastric\s+tube|orogastric\s+tube|enteric\s+tube|feeding\s+tube|\bng\s+tube\b|\bngt\b|"
            r"chest\s+tube|thoracostomy\s+tube|pigtail\s+catheter|"
            r"sternotomy\s+wires?|median\s+sternotomy|surgical\s+clips?|prosthetic\s+(?:aortic|mitral|cardiac)?\s*valve|"
            r"coronary\s+stent|aortic\s+stent|stent\s+graft|support\s+devices?|hardware\s+in\s+place"
            r")\b",
            re.IGNORECASE,
        ),
        "neg": re.compile(
            r"\b("
            r"no\s+(?:support\s+devices?|lines?\s+or\s+tubes?|tubes?\s+or\s+lines?|catheters?|hardware)|"
            r"without\s+(?:support\s+devices?|lines?\s+or\s+tubes?)|"
            r"removal\s+of\s+(?:the\s+)?(?:endotracheal|chest|central|picc|nasogastric|enteric|feeding)\s+(?:tube|line|catheter)|"
            r"(?:endotracheal|chest|central|picc|nasogastric|enteric)\s+(?:tube|line|catheter)\s+(?:has\s+been\s+)?removed"
            r")\b",
            re.IGNORECASE,
        ),
    },
    "Aortic_Enlargement": {
        "pos": re.compile(
            r"\b("
            r"(?:enlarged|dilated|ectatic|tortuous|unfolded|prominent|widened)\s+(?:thoracic\s+)?aort(?:a|ic\s+(?:knob|arch|silhouette|contour))|"
            r"(?:thoracic\s+)?aort(?:a|ic\s+(?:knob|arch))\s+(?:is\s+)?(?:enlarged|dilated|ectatic|tortuous|unfolded|prominent|widened)|"
            r"aortic\s+(?:enlargement|dilatation|dilation|ectasia|tortuosity|unfolding|aneurysm|prominence)"
            r")\b",
            re.IGNORECASE,
        ),
        "neg": re.compile(
            r"\b("
            r"(?:normal|unremarkable)\s+(?:thoracic\s+)?aort(?:a|ic\s+(?:knob|arch|contour))|"
            r"(?:thoracic\s+)?aort(?:a|ic\s+(?:knob|arch))\s+(?:is\s+)?(?:normal|unremarkable|normal\s+in\s+caliber)|"
            r"no\s+aortic\s+(?:enlargement|dilatation|dilation|aneurysm|dissection)"
            r")\b",
            re.IGNORECASE,
        ),
    },
    "Calcification": {
        "pos": re.compile(
            r"\b("
            r"calcif(?:ication|ications|ied)|"
            r"atherosclerotic\s+(?:aort|plaque|vascular|calcif|changes)|"
            r"aortic\s+(?:knob|arch|wall)?\s*atherosclerosis"
            r")\b",
            re.IGNORECASE,
        ),
        "neg": re.compile(
            r"\b(no|without)\s+(?:suspicious\s+|abnormal\s+|vascular\s+|aortic\s+|pulmonary\s+)?calcif(?:ication|ications|ied)\b",
            re.IGNORECASE,
        ),
    },
    "ILD": {
        "pos": re.compile(
            r"\b("
            r"interstitial\s+(?:lung\s+disease|markings?|opacit(?:y|ies)|thickening|prominence|infiltrat(?:e|es|ion)|"
            r"process|pattern|abnormality|changes|edema|fibrosis)|"
            r"reticulonodular|reticular\s+(?:opacit(?:y|ies)|markings?|pattern)|"
            r"honeycombing|septal\s+thickening|kerley\s+b\s+lines?|interlobular\s+septal"
            r")\b",
            re.IGNORECASE,
        ),
        "neg": re.compile(
            r"\b(no|without)\s+(?:significant\s+|acute\s+)?(?:interstitial|reticular|reticulonodular)\b",
            re.IGNORECASE,
        ),
    },
    "Lung_Opacity": {
        "pos": re.compile(
            r"\b("
            r"(?:lung|pulmonary|airspace|parenchymal|focal|patchy|bibasilar|basilar|perihilar|alveolar|retrocardiac|"
            r"right|left|bilateral|upper|lower|middle|lobe|zone)?\s*opacit(?:y|ies)|"
            r"opacification|ground[- ]?glass|airspace\s+(?:disease|shadowing|process|consolidation)"
            r")\b",
            re.IGNORECASE,
        ),
        "neg": re.compile(
            r"\b("
            r"no\s+(?:focal\s+|acute\s+|new\s+|pulmonary\s+|lung\s+|airspace\s+|parenchymal\s+)?opacit(?:y|ies)|"
            r"without\s+(?:focal\s+|pulmonary\s+|airspace\s+)?opacit(?:y|ies)|"
            r"no\s+(?:focal\s+)?airspace\s+(?:disease|opacity|consolidation)"
            r")\b",
            re.IGNORECASE,
        ),
    },
    "Fracture": {
        "pos": re.compile(
            r"\b("
            r"(?:rib|clavicle|clavicular|humeral|humerus|scapular|sternal|vertebral|compression|osseous|acute|old|healing|healed|deformity\s+from)?\s*fractures?|"
            r"fractured\s+(?:rib|clavicle|humerus|sternum|vertebra)"
            r")\b",
            re.IGNORECASE,
        ),
        "neg": re.compile(
            r"\b("
            r"no\s+(?:acute\s+|displaced\s+|definite\s+|rib\s+|osseous\s+)?fractures?|"
            r"without\s+(?:acute\s+|rib\s+)?fractures?|"
            r"(?:osseous\s+structures?|bones?|visualized\s+bones?|thoracic\s+skeleton)\s+(?:are\s+)?(?:intact|unremarkable|normal)|"
            r"no\s+acute\s+(?:osseous|bony)\s+(?:abnormality|abnormalities|injury)"
            r")\b",
            re.IGNORECASE,
        ),
    },
}

_CLEAR_LUNGS_RE = re.compile(
    r"\b(lungs?\s+(?:are|appear)\s+(?:clear|well[- ]expanded(?:\s+and\s+clear)?)|clear\s+lungs?|"
    r"no\s+acute\s+cardiopulmonary\s+(?:abnormality|disease|process))\b",
    re.IGNORECASE,
)

_CHEST_CONTAM_RE = re.compile(
    r"\b(pneumothorax|pleural\s+effusion|pulmonary\s+edema|cardiomegaly|lung\s+collapse|"
    r"basal\s+atelectasis|compressive\s+atelectasis|chest\s+radiograph|thoracic\s+ct)\b",
    re.IGNORECASE,
)


def extract_extra_cxr_labels(text: str) -> tuple[list[str], list[str]]:
    """Sentence-level negation-aware extractor for the 6 extra CXR concepts on ReXGradient reports."""
    pos: set[str] = set()
    neg: set[str] = set()
    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]

    for sent in sentences:
        for concept, pats in _EXTRA_PATTERNS.items():
            if pats["neg"].search(sent):
                neg.add(concept)
                continue
            m = pats["pos"].search(sent)
            if m is None:
                continue
            # Check local negation window (45 chars before match in the same clause)
            prefix = sent[max(0, m.start() - 50) : m.start()]
            # Reset clause boundary at comma/semicolon/but/however
            clause_prefix = re.split(r"[,;]|\b(?:but|however|although|except|whereas)\b", prefix, flags=re.I)[-1]
            if _NEG_PREFIX_RE.search(clause_prefix):
                neg.add(concept)
            else:
                pos.add(concept)

    # Clear lungs imply negative Lung_Opacity & ILD if not mentioned positively
    if _CLEAR_LUNGS_RE.search(text):
        if "Lung_Opacity" not in pos and not re.search(r"\bopacit|ground[- ]?glass\b", text, re.I):
            neg.add("Lung_Opacity")
        if "ILD" not in pos and not re.search(r"\binterstitial|reticular|septal|honeycomb\b", text, re.I):
            neg.add("ILD")

    neg -= pos
    return sorted(pos), sorted(neg)


def clean_short_text(row: dict[str, Any]) -> str:
    """Repair truncated `text_short` entries (e.g. ending in '2.' or < 45 chars)."""
    short = str(row.get("text_short") or "").strip()
    is_trunc = len(short) < 45 or bool(re.search(r"\b\d+\.\s*$", short)) or short.endswith((":", ",", ";", "-", "("))
    if not is_trunc:
        return short
    # Prefer paraphrase if clean and reasonably concise
    para = str(row.get("text_paraphrase") or "").strip()
    if len(para) >= 45 and not re.search(r"\b\d+\.\s*$", para):
        sents = [s.strip() for s in _SENT_SPLIT_RE.split(para) if s.strip()]
        cand = " ".join(sents[:2])
        if len(cand) >= 45:
            return cand[:280].rsplit(" ", 1)[0] if len(cand) > 280 else cand
    long_txt = str(row.get("text_long") or "").strip()
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(long_txt) if s.strip()]
    out = ""
    for s in sents:
        if out and len(out) + 1 + len(s) > 260:
            break
        out = f"{out} {s}".strip() if out else s
        if len(out) >= 120:
            break
    return out or short or long_txt[:240]


def prepare_2d_manifest(src: Path, dst: Path) -> list[str]:
    t0 = time.time()
    pos_counts: Counter[str] = Counter()
    neg_counts: Counter[str] = Counter()
    texts_for_teacher: list[str] = []
    n_rex = 0
    examples: list[tuple[str, list[str], list[str]]] = []

    with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            row = json.loads(line)
            if row.get("known_ontology") == "cxr14_rex":
                n_rex += 1
                txt = str(row.get("text_long") or row.get("text_short") or "")
                epos, eneg = extract_extra_cxr_labels(txt)
                row["extra_pos_labels"] = epos
                row["extra_neg_labels"] = eneg
                for k in epos:
                    pos_counts[k] += 1
                for k in eneg:
                    neg_counts[k] += 1
                if len(examples) < 5 and epos:
                    examples.append((txt[:180], epos, eneg))
            texts_for_teacher.append(str(row.get("text_long") or row.get("text_short") or ""))
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    logger.info(f"[2D] Wrote {len(texts_for_teacher)} rows -> {dst} ({time.time() - t0:.1f}s), ReX rows={n_rex}")
    logger.info("  extra_pos_labels counts: %s", dict(pos_counts))
    logger.info("  extra_neg_labels counts: %s", dict(neg_counts))
    for txt, ep, en in examples[:3]:
        logger.info(f"  spot-check: pos={ep} neg={en} | {txt!r}")
    return texts_for_teacher


def prepare_3d_manifest(src: Path, dst: Path) -> list[str]:
    t0 = time.time()
    texts_for_teacher: list[str] = []
    n_hn_fixed = 0
    n_short_fixed = 0

    with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            row = json.loads(line)
            ont = row.get("known_ontology")
            if ont == "abdomen_atlas":
                hn = str(row.get("hard_neg_text") or "")
                if hn and _CHEST_CONTAM_RE.search(hn):
                    row["hard_neg_text"] = None
                    n_hn_fixed += 1
            if ont in ("abdomen_atlas", "totalseg_mri"):
                old_short = str(row.get("text_short") or "")
                new_short = clean_short_text(row)
                if new_short != old_short:
                    row["text_short"] = new_short
                    n_short_fixed += 1
            texts_for_teacher.append(str(row.get("text_long") or row.get("text_short") or ""))
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    logger.info(
        f"[3D] Wrote {len(texts_for_teacher)} rows -> {dst} ({time.time() - t0:.1f}s) | "
        f"abdomen chest-HN removed={n_hn_fixed}, truncated text_short fixed={n_short_fixed}"
    )
    return texts_for_teacher


def _encode_single_teacher(
    model_name: str,
    texts: list[str],
    device: str,
    batch_size: int,
    max_length: int,
) -> np.ndarray:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    mdl = AutoModel.from_pretrained(model_name, trust_remote_code=True, dtype=torch.bfloat16).to(device).eval()

    # Sort by length for minimal padding waste, then unsort!
    order = np.argsort([len(t) for t in texts])
    out_chunks: list[np.ndarray] = []
    has_proj = hasattr(mdl, "get_projected_text_embeddings")

    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            batch_txt = [texts[i] for i in idxs]
            inp = tok(batch_txt, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            input_ids = inp["input_ids"].to(device, non_blocking=True)
            attention_mask = inp["attention_mask"].to(device, non_blocking=True)
            if has_proj:
                emb = mdl.get_projected_text_embeddings(input_ids=input_ids, attention_mask=attention_mask)
            else:
                out = mdl(input_ids=input_ids, attention_mask=attention_mask)
                emb = out.last_hidden_state[:, 0]
            emb = F.normalize(emb.float(), p=2, dim=-1)
            out_chunks.append(emb.to(torch.float16).cpu().numpy())
            if (start // batch_size) % 200 == 0 and start > 0:
                logger.info(f"  [{model_name} on {device}] {start}/{len(order)} ({time.time() - t0:.1f}s)")

    sorted_embs = np.concatenate(out_chunks, axis=0)
    embs = np.empty_like(sorted_embs)
    embs[order] = sorted_embs
    del mdl
    torch.cuda.empty_cache()
    logger.info(f"[Teacher] {model_name} encoded {embs.shape} in {time.time() - t0:.1f}s")
    return embs


def compute_fused_teacher(
    texts: list[str],
    out_path: Path,
    w_bge: float,
    w_cxr: float,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_bge = pool.submit(_encode_single_teacher, "BAAI/bge-m3", texts, "cuda:0", 256, 256)
        f_cxr = pool.submit(
            _encode_single_teacher, "microsoft/BiomedVLP-CXR-BERT-specialized", texts, "cuda:1", 512, 256
        )
        e_bge = f_bge.result()
        e_cxr = f_cxr.result()

    # Exact weighted concatenation so dot product = w_bge * cos(bge) + w_cxr * cos(cxr), unit norm!
    s_bge = math.sqrt(w_bge)
    s_cxr = math.sqrt(w_cxr)
    fused = np.empty((len(texts), e_bge.shape[1] + e_cxr.shape[1]), dtype=np.float16)
    fused[:, : e_bge.shape[1]] = (e_bge.astype(np.float32) * s_bge).astype(np.float16)
    fused[:, e_bge.shape[1] :] = (e_cxr.astype(np.float32) * s_cxr).astype(np.float16)
    np.save(out_path, fused)
    norms = np.linalg.norm(fused[:100].astype(np.float32), axis=-1)
    logger.info(
        f"[Fused] Saved {out_path} shape={fused.shape} ({out_path.stat().st_size / 1e6:.1f} MB) norm={norms.mean():.4f}±{norms.std():.4f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-2d-dir", type=Path, default=Path("/ai/projects/neuroai/radstral/data/sota_2d"))
    ap.add_argument("--data-3d-dir", type=Path, default=Path("/ai/projects/neuroai/radstral/data/sota_3d"))
    ap.add_argument("--teacher-dir", type=Path, default=Path("/home/neuroai/aleksander/radstral_v5/teachers"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    texts_2d = prepare_2d_manifest(args.data_2d_dir / "train_v4_tf.jsonl", args.data_2d_dir / "train_v5.jsonl")
    texts_3d = prepare_3d_manifest(args.data_3d_dir / "train_v4_tf.jsonl", args.data_3d_dir / "train_v5.jsonl")

    compute_fused_teacher(texts_2d, args.teacher_dir / "teacher_2d_v5_bge_cxr.npy", w_bge=0.55, w_cxr=0.45)
    compute_fused_teacher(texts_3d, args.teacher_dir / "teacher_3d_v5_bge_cxr.npy", w_bge=0.70, w_cxr=0.30)


if __name__ == "__main__":
    main()
