#!/usr/bin/env python3
"""Audit Radstral v4 Token-Factory-enriched training manifests for zero leakage and lexical diversity."""

from __future__ import annotations

import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ROOT = Path("/ai/projects/neuroai/radstral")
TF_DIR = ROOT / "data" / "tokenfactory_v4"
D2 = ROOT / "data" / "sota_2d"
D3 = ROOT / "data" / "sota_3d"
EXT1 = ROOT / "data" / "external_ood_eval"
EXT2 = Path("/home/neuroai/aleksander/radstral_sota_data/external_ood_eval_ext")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _extract_keys(rows: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    ids: set[str] = set()
    patients: set[str] = set()
    for r in rows:
        for k in (
            "id",
            "image",
            "image_a",
            "image_b",
            "volume_path",
            "volume_a",
            "volume_b",
            "volume_a_path",
            "volume_b_path",
        ):
            v = r.get(k)
            if v:
                ids.add(str(v))
                ids.add(Path(str(v)).name)
        pid = r.get("patient_id")
        if pid:
            patients.add(str(pid))
    return ids, patients


def main() -> None:
    train_2d = _read_jsonl(D2 / "train_v4_tf.jsonl")
    train_d2 = _read_jsonl(D2 / "train_delta_pairs_v4_tf.jsonl")
    train_3d = _read_jsonl(D3 / "train_v4_tf.jsonl")
    train_d3 = _read_jsonl(D3 / "train_delta_3d_v4_tf.jsonl")

    tr2_ids, tr2_pats = _extract_keys(train_2d + train_d2)
    tr3_ids, tr3_pats = _extract_keys(train_3d + train_d3)

    ho2 = ROOT / "data" / "heldout_eval_2d"
    ho3 = ROOT / "data" / "heldout_eval_3d_ct"
    hog = ROOT / "data" / "heldout_eval_general"

    eval_checks: dict[str, dict[str, int]] = {}
    eval_files_2d = [
        # Dev splits (sota_2d)
        D2 / "eval_nih14.jsonl",
        D2 / "eval_rocov2.jsonl",
        D2 / "eval_rexgradient.jsonl",
        D2 / "eval_delta_pairs.jsonl",
        # Frozen Held-Out Test splits
        ho2 / "eval_nih14.jsonl",
        ho2 / "eval_rocov2.jsonl",
        ho2 / "eval_delta_pairs.jsonl",
        hog / "eval_flickr8k.jsonl",
        # Frozen External 2D OOD splits
        EXT1 / "chexpert.jsonl",
        EXT1 / "vindr_cxr.jsonl",
        EXT1 / "iu_xray.jsonl",
        EXT1 / "padchest_gr.jsonl",
    ]
    eval_files_3d = [
        # Dev splits (sota_3d)
        D3 / "eval.jsonl",
        D3 / "eval_delta_3d.jsonl",
        # Frozen Held-Out 3D CT Test splits
        ho3 / "eval.jsonl",
        ho3 / "eval_delta_3d.jsonl",
        # Frozen External 3D CT & MRI OOD splits
        EXT1 / "lidc_idri.jsonl",
        EXT2 / "totalseg_mri_heldout" / "eval.jsonl",
        EXT2 / "abdomen_atlas_heldout" / "eval.jsonl",
    ]

    leaks_found = 0
    for p in eval_files_2d:
        if not p.is_file():
            continue
        rows = _read_jsonl(p)
        e_ids, e_pats = _extract_keys(rows)
        ov_id = len(tr2_ids & e_ids)
        ov_pat = len(tr2_pats & e_pats)
        key = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else f"ext/{p.parent.name}/{p.name}"
        eval_checks[key] = {
            "n_rows": len(rows),
            "id_overlap": ov_id,
            "patient_overlap": ov_pat,
        }
        leaks_found += ov_id + ov_pat

    for p in eval_files_3d:
        if not p.is_file():
            continue
        rows = _read_jsonl(p)
        e_ids, e_pats = _extract_keys(rows)
        ov_id = len(tr3_ids & e_ids)
        ov_pat = len(tr3_pats & e_pats)
        key = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else f"ext/{p.parent.name}/{p.name}"
        eval_checks[key] = {
            "n_rows": len(rows),
            "id_overlap": ov_id,
            "patient_overlap": ov_pat,
        }
        leaks_found += ov_id + ov_pat

    # Aggregate Token Factory stats
    tf_artifacts: dict[str, Any] = {}
    total_tokens = 0
    total_prompt = 0
    total_completion = 0
    total_rows_generated = 0
    model_totals: Counter[str] = Counter()

    for sf in sorted(TF_DIR.glob("*.stats.json")):
        if "pilot" in sf.name:
            continue
        d = json.loads(sf.read_text(encoding="utf-8"))
        tf_artifacts[sf.name] = d
        total_tokens += int(d.get("total_tokens", 0))
        total_prompt += int(d.get("prompt_tokens", 0))
        total_completion += int(d.get("completion_tokens", 0))
        total_rows_generated += int(d.get("total_output_rows", 0))
        for m, cnt in (d.get("per_model_ok") or {}).items():
            model_totals[m] += int(cnt)

    merge_stats_path = TF_DIR / "merge_v4_tf_stats.json"
    merge_stats = json.loads(merge_stats_path.read_text(encoding="utf-8")) if merge_stats_path.is_file() else {}

    # Count enrichment coverage directly in final manifests
    cov_2d = {
        "total": len(train_2d),
        "has_paraphrase": sum(1 for r in train_2d if r.get("text_paraphrase")),
        "has_hard_neg": sum(1 for r in train_2d if r.get("hard_neg_text")),
        "has_es": sum(1 for r in train_2d if r.get("text_es")),
        "has_pl": sum(1 for r in train_2d if r.get("text_pl")),
        "has_hn_es": sum(1 for r in train_2d if r.get("hard_neg_text_es")),
        "has_hn_pl": sum(1 for r in train_2d if r.get("hard_neg_text_pl")),
        "explicit_normal": sum(1 for r in train_2d if r.get("explicit_normal")),
    }
    cov_3d = {
        "total": len(train_3d),
        "has_paraphrase": sum(1 for r in train_3d if r.get("text_paraphrase")),
        "has_hard_neg": sum(1 for r in train_3d if r.get("hard_neg_text")),
        "has_es": sum(1 for r in train_3d if r.get("text_es")),
        "has_pl": sum(1 for r in train_3d if r.get("text_pl")),
    }
    cov_d2 = {
        "total": len(train_d2),
        "has_rich": sum(1 for r in train_d2 if r.get("delta_text_ab_rich") and r.get("delta_text_ba_rich")),
    }
    cov_d3 = {
        "total": len(train_d3),
        "has_rich": sum(1 for r in train_d3 if r.get("delta_text_ab_rich") and r.get("delta_text_ba_rich")),
    }

    report = {
        "zero_leakage_pass": leaks_found == 0,
        "total_leaks_found": leaks_found,
        "eval_overlap_checks": eval_checks,
        "coverage": {"2d": cov_2d, "3d": cov_3d, "delta_2d": cov_d2, "delta_3d": cov_d3},
        "token_factory_totals": {
            "total_output_rows": total_rows_generated,
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_completion,
            "total_tokens": total_tokens,
            "per_model_requests_ok": dict(model_totals),
        },
        "merge_stats": merge_stats,
        "artifacts": {
            k: {
                "task": v.get("task"),
                "models": v.get("models"),
                "total_output_rows": v.get("total_output_rows"),
                "requests_failed": v.get("requests_failed"),
                "diversity": v.get("diversity"),
            }
            for k, v in tf_artifacts.items()
        },
    }

    out_path = TF_DIR / "tokenfactory_audit_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("%s", json.dumps({k: v for k, v in report.items() if k != "artifacts"}, indent=2, ensure_ascii=False))
    if leaks_found > 0:
        logger.error("ERROR: Found %d leaked IDs/patients!", leaks_found)
        sys.exit(1)
    logger.info("\nALL LEAKAGE CHECKS PASSED (0 overlaps). Audit saved -> %s", out_path)


if __name__ == "__main__":
    main()
