#!/usr/bin/env python3
"""Merge deterministic clinical negation fixes + Nebius Token Factory synthetic enrichments into v4 training manifests.

Strictly operates on `data/sota_2d/train.jsonl`, `data/sota_2d/train_delta_pairs.jsonl`,
`data/sota_3d/train.jsonl`, and `data/sota_3d/train_delta_3d.jsonl`, writing new `*_v4_tf.jsonl`
files so v3 manifests remain untouched and 100% reproducible.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

NIH14_SET = frozenset(
    {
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
    }
)

# High-precision anatomical normal patterns in ReXGradient reports that were missed by naive "no <finding>" regex.
_NORMAL_HEART_RE = re.compile(
    r"\b("
    r"heart(?:\s+size)?\s+(?:is\s+)?(?:normal|unremarkable|not\s+enlarged|within\s+normal\s+limits)"
    r"|normal\s+(?:heart(?:\s+size)?|cardiac\s+(?:size|silhouette)|cardiomediastinal\s+(?:silhouette|contour))"
    r"|cardiomediastinal\s+(?:silhouette|contour)\s+(?:is\s+)?(?:normal|unremarkable|within\s+normal\s+limits)"
    r"|no\s+cardiomegaly"
    r")\b",
    re.IGNORECASE,
)

_CLEAR_LUNGS_RE = re.compile(
    r"\b("
    r"lungs?\s+(?:are|appear)\s+(?:clear|well[- ]expanded(?:\s+and\s+clear)?|free\s+of)"
    r"|clear\s+lungs?"
    r"|no\s+(?:focal\s+)?(?:airspace|parenchymal)\s+(?:disease|opacity|consolidation|infiltrate)"
    r"|no\s+acute\s+(?:pulmonary|parenchymal)\s+(?:abnormality|disease|process)"
    r")\b",
    re.IGNORECASE,
)

_NO_PLEURAL_RE = re.compile(
    r"\b("
    r"no\s+(?:pleural\s+)?effusion"
    r"|no\s+pneumothorax"
    r"|pleural\s+spaces?\s+(?:are\s+)?clear"
    r"|costophrenic\s+angles?\s+(?:are\s+)?(?:clear|sharp)"
    r")\b",
    re.IGNORECASE,
)

_EXPLICIT_NORMAL_EXAM_RE = re.compile(
    r"\b("
    r"no\s+acute\s+cardiopulmonary\s+(?:abnormality|disease|process|finding)"
    r"|normal\s+(?:chest|cardiopulmonary)\s+(?:radiograph|x-?ray|exam|examination|study)"
    r"|unremarkable\s+(?:chest|cardiopulmonary)\s+(?:radiograph|x-?ray|exam|study)"
    r"|no\s+active\s+(?:cardiopulmonary|pulmonary|chest)\s+disease"
    r")\b",
    re.IGNORECASE,
)

_CHRONIC_OR_ABNORMAL_CUE_RE = re.compile(
    r"\b("
    r"atelectasis|cardiomegaly|consolidation|edema|effusion|emphysema|fibrosis|hernia|"
    r"infiltrat|mass|nodule|pleural\s+thickening|pneumonia|pneumothorax|opacity|opacities|"
    r"enlarged\s+heart|enlarged\s+cardiac|interstitial|hyperinflat|calcif|fracture|scarring"
    r")\b",
    re.IGNORECASE,
)


def apply_deterministic_rex_negations(row: dict[str, Any]) -> None:
    """Fix organ-level normal negations and explicit_normal on ReXGradient rows (purely from report text)."""
    if row.get("known_ontology") != "cxr14_rex":
        return
    text = str(row.get("text_long") or row.get("text_short") or "")
    pos = set(row.get("pos_labels") or [])
    neg = set(row.get("neg_labels") or [])

    if _NORMAL_HEART_RE.search(text) and "Cardiomegaly" not in pos:
        neg.add("Cardiomegaly")

    if _CLEAR_LUNGS_RE.search(text):
        for lbl in ("Atelectasis", "Consolidation", "Edema", "Infiltration", "Pneumonia"):
            if lbl not in pos:
                neg.add(lbl)
        if "Fibrosis" not in pos and not re.search(r"\b(fibros|scar|reticular|interstitial)\b", text, re.IGNORECASE):
            neg.add("Fibrosis")
        if "Emphysema" not in pos and not re.search(r"\b(emphysema|hyperinflat|copd)\b", text, re.IGNORECASE):
            neg.add("Emphysema")
        if (
            "Nodule" not in pos
            and "Mass" not in pos
            and not re.search(r"\b(nodul|mass|lesion)\b", text, re.IGNORECASE)
        ):
            neg.add("Nodule")
            neg.add("Mass")

    if _NO_PLEURAL_RE.search(text):
        if "Effusion" not in pos and re.search(
            r"effusion|costophrenic|pleural\s+spaces?\s+(?:are\s+)?clear", text, re.I
        ):
            neg.add("Effusion")
        if "Pneumothorax" not in pos and re.search(r"pneumothorax|pleural\s+spaces?\s+(?:are\s+)?clear", text, re.I):
            neg.add("Pneumothorax")
        if "Pleural_Thickening" not in pos and not re.search(r"pleural\s+thicken", text, re.I):
            neg.add("Pleural_Thickening")

    # Mark explicit_normal only when the report explicitly declares normal exam and has zero positives.
    if (
        not pos
        and _EXPLICIT_NORMAL_EXAM_RE.search(text)
        and (
            _NORMAL_HEART_RE.search(text)
            or _CLEAR_LUNGS_RE.search(text)
            or not _CHRONIC_OR_ABNORMAL_CUE_RE.search(text)
        )
    ):
        row["explicit_normal"] = True
        for lbl in NIH14_SET:
            neg.add(lbl)

    row["neg_labels"] = sorted(neg - pos)


def load_overlay(paths: list[Path]) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for p in paths:
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                rid = str(rec["id"])
                merged.setdefault(rid, {}).update(rec)
    return merged


def merge_2d(
    data_2d_dir: Path,
    rex_overlays: list[Path],
    ml_overlays: list[Path],
    delta_overlays: list[Path],
    out_train_name: str,
    out_delta_name: str,
) -> dict[str, Any]:
    rex_map = load_overlay(rex_overlays)
    ml_map = load_overlay(ml_overlays)
    delta_map = load_overlay(delta_overlays)

    in_train = data_2d_dir / "train.jsonl"
    out_train = data_2d_dir / out_train_name

    pos_before, neg_before = Counter(), Counter()
    pos_after, neg_after = Counter(), Counter()
    exp_norm_before = 0
    exp_norm_after = 0
    n_rex_tf = 0
    n_ml_tf = 0
    n_para = 0
    n_hn_tf = 0
    total_rows = 0

    with in_train.open("r", encoding="utf-8") as fin, out_train.open("w", encoding="utf-8") as fout:
        for idx, line in enumerate(fin):
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            total_rows += 1
            rid = str(row.get("id") or row.get("image") or f"row_{idx}")

            if row.get("known_ontology") == "cxr14_rex":
                if row.get("explicit_normal"):
                    exp_norm_before += 1
                for lbl in row.get("pos_labels") or []:
                    pos_before[lbl] += 1
                for lbl in row.get("neg_labels") or []:
                    neg_before[lbl] += 1

            # Step 1: deterministic organ-level negation fix on all ReXGradient rows
            apply_deterministic_rex_negations(row)

            # Step 2: overlay Token Factory ReXGradient clinical extraction + paraphrase + hard neg
            if rid in rex_map:
                ov = rex_map[rid]
                n_rex_tf += 1
                # Union high-confidence LLM explicit negations while respecting LLM pos_labels
                llm_pos = set(ov.get("pos_labels") or []) & NIH14_SET
                llm_neg = set(ov.get("neg_labels") or []) & NIH14_SET
                row["pos_labels"] = sorted(llm_pos)
                row["neg_labels"] = sorted((set(row.get("neg_labels") or []) | llm_neg) - llm_pos)
                if ov.get("explicit_normal") and not llm_pos:
                    row["explicit_normal"] = True
                if ov.get("text_paraphrase"):
                    row["text_paraphrase"] = ov["text_paraphrase"]
                    n_para += 1
                if ov.get("hard_neg_text"):
                    row["hard_neg_text"] = ov["hard_neg_text"]
                    n_hn_tf += 1

            # Step 3: overlay Token Factory multilingual ES/PL reports + language-matched hard negatives
            if rid in ml_map:
                ov = ml_map[rid]
                n_ml_tf += 1
                for k in ("text_es", "text_pl", "hard_neg_text_es", "hard_neg_text_pl"):
                    if ov.get(k):
                        row[k] = ov[k]

            if row.get("known_ontology") == "cxr14_rex":
                if row.get("explicit_normal"):
                    exp_norm_after += 1
                for lbl in row.get("pos_labels") or []:
                    pos_after[lbl] += 1
                for lbl in row.get("neg_labels") or []:
                    neg_after[lbl] += 1

            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Merge 2D RadDelta rich descriptions
    in_delta = data_2d_dir / "train_delta_pairs.jsonl"
    out_delta = data_2d_dir / out_delta_name
    n_delta_total = 0
    n_delta_rich = 0
    if in_delta.is_file():
        with in_delta.open("r", encoding="utf-8") as fin, out_delta.open("w", encoding="utf-8") as fout:
            for idx, line in enumerate(fin):
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                n_delta_total += 1
                rid = str(row.get("id") or f"row_{idx}")
                if rid in delta_map:
                    ov = delta_map[rid]
                    if ov.get("delta_text_ab_rich") and ov.get("delta_text_ba_rich"):
                        row["delta_text_ab_rich"] = ov["delta_text_ab_rich"]
                        row["delta_text_ba_rich"] = ov["delta_text_ba_rich"]
                        n_delta_rich += 1
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    ratios_before = {k: round(pos_before[k] / max(neg_before[k], 1), 2) for k in sorted(NIH14_SET)}
    ratios_after = {k: round(pos_after[k] / max(neg_after[k], 1), 2) for k in sorted(NIH14_SET)}
    return {
        "total_2d_rows": total_rows,
        "rex_tf_overlaid": n_rex_tf,
        "ml_tf_overlaid": n_ml_tf,
        "paraphrases_added": n_para,
        "hard_negs_tf_added": n_hn_tf,
        "rex_explicit_normal_before": exp_norm_before,
        "rex_explicit_normal_after": exp_norm_after,
        "rex_pos_neg_ratio_before": ratios_before,
        "rex_pos_neg_ratio_after": ratios_after,
        "delta_2d_total": n_delta_total,
        "delta_2d_rich": n_delta_rich,
    }


def merge_3d(
    data_3d_dir: Path,
    ct3d_overlays: list[Path],
    delta3d_overlays: list[Path],
    out_train_name: str,
    out_delta_name: str,
) -> dict[str, Any]:
    ct_map = load_overlay(ct3d_overlays)
    d3_map = load_overlay(delta3d_overlays)

    in_train = data_3d_dir / "train.jsonl"
    out_train = data_3d_dir / out_train_name
    total_3d = 0
    overlaid_3d = 0
    with in_train.open("r", encoding="utf-8") as fin, out_train.open("w", encoding="utf-8") as fout:
        for idx, line in enumerate(fin):
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            total_3d += 1
            rid = str(row.get("id") or row.get("volume_path") or f"row_{idx}")
            if rid in ct_map:
                ov = ct_map[rid]
                overlaid_3d += 1
                for k in ("text_paraphrase", "hard_neg_text", "text_es", "text_pl"):
                    if ov.get(k):
                        row[k] = ov[k]
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    in_delta = data_3d_dir / "train_delta_3d.jsonl"
    out_delta = data_3d_dir / out_delta_name
    d3_total = 0
    d3_rich = 0
    if in_delta.is_file():
        with in_delta.open("r", encoding="utf-8") as fin, out_delta.open("w", encoding="utf-8") as fout:
            for idx, line in enumerate(fin):
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                d3_total += 1
                rid = str(row.get("id") or f"row_{idx}")
                if rid in d3_map:
                    ov = d3_map[rid]
                    if ov.get("delta_text_ab_rich") and ov.get("delta_text_ba_rich"):
                        row["delta_text_ab_rich"] = ov["delta_text_ab_rich"]
                        row["delta_text_ba_rich"] = ov["delta_text_ba_rich"]
                        d3_rich += 1
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "total_3d_rows": total_3d,
        "ct3d_tf_overlaid": overlaid_3d,
        "delta_3d_total": d3_total,
        "delta_3d_rich": d3_rich,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-2d-dir", type=Path, default=Path("/ai/projects/neuroai/radstral/data/sota_2d"))
    parser.add_argument("--data-3d-dir", type=Path, default=Path("/ai/projects/neuroai/radstral/data/sota_3d"))
    parser.add_argument("--rex-overlays", type=Path, nargs="*", default=[])
    parser.add_argument("--ml-overlays", type=Path, nargs="*", default=[])
    parser.add_argument("--delta-2d-overlays", type=Path, nargs="*", default=[])
    parser.add_argument("--ct3d-overlays", type=Path, nargs="*", default=[])
    parser.add_argument("--delta-3d-overlays", type=Path, nargs="*", default=[])
    parser.add_argument("--out-train-2d", default="train_v4_tf.jsonl")
    parser.add_argument("--out-delta-2d", default="train_delta_pairs_v4_tf.jsonl")
    parser.add_argument("--out-train-3d", default="train_v4_tf.jsonl")
    parser.add_argument("--out-delta-3d", default="train_delta_3d_v4_tf.jsonl")
    parser.add_argument("--stats-json", type=Path, default=None)
    args = parser.parse_args()

    stats_2d = merge_2d(
        args.data_2d_dir,
        args.rex_overlays,
        args.ml_overlays,
        args.delta_2d_overlays,
        args.out_train_2d,
        args.out_delta_2d,
    )
    stats_3d = merge_3d(
        args.data_3d_dir,
        args.ct3d_overlays,
        args.delta_3d_overlays,
        args.out_train_3d,
        args.out_delta_3d,
    )
    summary = {"data_2d": stats_2d, "data_3d": stats_3d}
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("%s", json.dumps(summary, indent=2))
    if args.stats_json:
        args.stats_json.parent.mkdir(parents=True, exist_ok=True)
        args.stats_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
