#!/usr/bin/env python3
"""Merge Qwen3.6-35B dense structured clinical annotations into Radstral-1B v6 2D & 3D manifests.

Preserves exact 1-to-1 row order with sota_2d/train_v5.jsonl and sota_3d/train_v5.jsonl so the
frozen BGE-M3/CXR-BERT teacher embedding matrices align without recomputation!

Key v6 upgrades & data-hygiene fixes applied here:
  1. 2D ReXGradient (103,512 rows):
     - Populates full CXR-24 (`pos_labels`, `neg_labels`, `extra_pos_labels`, `extra_neg_labels`)
     - Separates hedged findings into `uncertain_labels` (masked out in PathologyPrototypeLoss!)
     - Adds dense `finding_tuples` (`entity|lat|zone|size`) for RankCLIP clinical tuple Jaccard
     - Adds `short_localized_en`, `short_localized_pl`, `hard_neg_spatial`, `hard_neg_polarity`
  2. 3D CT-RATE (8,000 rows):
     - Preserves gold CT-RATE-18 `pos_labels`/`neg_labels`, adds `uncertain_labels`, `finding_tuples`,
       `short_localized_en`, `short_localized_pl`, `hard_neg_spatial`, `hard_neg_polarity`
  3. 3D AbdomenAtlas (424 rows):
     - Fixes literal `"None"` `hard_neg_text` bug from v5 using fresh Qwen3.6 counterfactuals
     - Populates `abdomen_pos_labels` & `abdomen_neg_labels` (ABD-12) + `finding_tuples`
  4. 3D TotalSeg MRI (450 rows):
     - PURGES corrupted chest-CT `text_short`/`text_paraphrase`/`text_es`/`text_pl`/`hard_neg_text`
       discovered in v5 and replaces them with clean MRI summaries + deterministic ES organ captions
     - Populates `mri_pos_labels` & `mri_neg_labels` (MRI-Organ 8 classes)
  5. Creates self-contained `~/radstral_v6/data/{sota_2d,sota_3d}` directories
     with symlinks to images/, volumes/, and delta JSONLs so Halo loads directly from /home!
"""

from __future__ import annotations

import json
import logging
import os
from collections import Counter
from pathlib import Path
from typing import Any

SRC_2D_DIR = Path.home() / "radstral_sota_data/sota_2d"
SRC_3D_DIR = Path.home() / "radstral_sota_data/sota_3d"
DENSE_DIR = Path.home() / "radstral_v6/data/dense_annotations"
OUT_2D_DIR = Path.home() / "radstral_v6/data/sota_2d"
OUT_3D_DIR = Path.home() / "radstral_v6/data/sota_3d"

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
CXR_EXTRA10_SET = frozenset(
    {
        "Support_Devices",
        "Aortic_Enlargement",
        "Calcification",
        "ILD",
        "Lung_Opacity",
        "Fracture",
        "Mediastinal_Shift",
        "Pleural_Other",
        "Bone_Lesion",
        "Tracheal_Deviation",
    }
)
CXR24_SET = NIH14_SET | CXR_EXTRA10_SET

# Map extraction entity aliases -> canonical CXR-24 class names
CXR_ENTITY_ALIASES: dict[str, str] = {
    "Pleural_Effusion": "Effusion",
    "Pulmonary_Edema": "Edema",
    "Lung_Nodule": "Nodule",
    "Hiatal_Hernia": "Hernia",
    "Medical_Material": "Support_Devices",
    "Arterial_Calcification": "Calcification",
    "Coronary_Calcification": "Calcification",
    "Aortic_Calcification": "Calcification",
    "Interstitial_Lung_Disease": "ILD",
    "Fibrotic_Sequela": "Fibrosis",
    "Rib_Fracture": "Fracture",
}

ABD12_SET = frozenset(
    {
        "Splenomegaly",
        "Hepatomegaly",
        "Hepatic_Steatosis",
        "Liver_Lesion",
        "Kidney_Lesion",
        "Pancreas_Lesion",
        "Colon_Lesion",
        "Ascites",
        "Gallstones",
        "Aortic_Calcification",
        "Adrenal_Lesion",
        "Lymphadenopathy",
    }
)
ABD_LEGACY_MAP: dict[str, str] = {
    "liver lesion": "Liver_Lesion",
    "hepatic lesion": "Liver_Lesion",
    "kidney lesion": "Kidney_Lesion",
    "renal lesion": "Kidney_Lesion",
    "pancreas lesion": "Pancreas_Lesion",
    "pancreatic lesion": "Pancreas_Lesion",
    "colon lesion": "Colon_Lesion",
    "splenomegaly": "Splenomegaly",
    "hepatomegaly": "Hepatomegaly",
    "hepatic steatosis": "Hepatic_Steatosis",
    "ascites": "Ascites",
    "gallstones": "Gallstones",
    "aortic calcification": "Aortic_Calcification",
    "adrenal lesion": "Adrenal_Lesion",
    "lymphadenopathy": "Lymphadenopathy",
}

MRI_ORGAN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Spleen": ("spleen",),
    "Liver": ("liver",),
    "Kidney": ("kidney", "renal"),
    "Pancreas": ("pancreas", "pancreatic"),
    "Stomach": ("stomach", "gastric"),
    "Aorta": ("aorta", "aortic"),
    "Heart": ("heart", "cardiac", "myocardium"),
    "Lung": ("lung", "pulmonary"),
}
MRI_ORGAN_ES: dict[str, str] = {
    "Spleen": "bazo",
    "Liver": "hígado",
    "Kidney": "riñón",
    "Pancreas": "páncreas",
    "Stomach": "estómago",
    "Aorta": "aorta",
    "Heart": "corazón",
    "Lung": "pulmón",
}
MRI_ORGAN_PL: dict[str, str] = {
    "Spleen": "śledziona",
    "Liver": "wątroba",
    "Kidney": "nerka",
    "Pancreas": "trzustka",
    "Stomach": "żołądek",
    "Aorta": "aorta",
    "Heart": "serce",
    "Lung": "płuco",
}

CT_RATE_ENTITY_MAP: dict[str, str] = {
    "Medical_Material": "Medical material",
    "Arterial_Calcification": "Arterial wall calcification",
    "Cardiomegaly": "Cardiomegaly",
    "Pericardial_Effusion": "Pericardial effusion",
    "Coronary_Calcification": "Coronary artery wall calcification",
    "Hiatal_Hernia": "Hiatal hernia",
    "Lymphadenopathy": "Lymphadenopathy",
    "Emphysema": "Emphysema",
    "Atelectasis": "Atelectasis",
    "Lung_Nodule": "Lung nodule",
    "Lung_Opacity": "Lung opacity",
    "Fibrotic_Sequela": "Pulmonary fibrotic sequela",
    "Pleural_Effusion": "Pleural effusion",
    "Mosaic_Attenuation": "Mosaic attenuation pattern",
    "Peribronchial_Thickening": "Peribronchial thickening",
    "Consolidation": "Consolidation",
    "Bronchiectasis": "Bronchiectasis",
    "Interlobular_Septal_Thickening": "Interlobular septal thickening",
}


def clean_str(val: Any) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    if s.lower() in ("none", "null", "n/a", ""):
        return ""
    return s


def is_valid_hard_neg(hn: str, ref_en: str) -> bool:
    """Reject empty or accidental verbatim/near-verbatim echoes of the positive summary."""
    if not hn or len(hn) < 12:
        return False
    a = hn.lower().strip()
    b = ref_en.lower().strip()
    if not b:
        return True
    if a == b:
        return False
    wa = set(a.split())
    wb = set(b.split())
    if wa and wb:
        jaccard = len(wa & wb) / float(len(wa | wb))
        # A genuine spatial flip (e.g. left->right) still shares words, so only drop if nearly identical (>0.92) AND no side/zone flip
        if jaccard > 0.92:
            diff_tokens = wa ^ wb
            flip_words = {
                "left",
                "right",
                "upper",
                "lower",
                "apex",
                "base",
                "apical",
                "basilar",
                "small",
                "large",
                "no",
                "normal",
                "absent",
                "present",
                "bilateral",
                "unilateral",
            }
            if not (diff_tokens & flip_words):
                return False
    return True


def build_finding_tuples(findings: list[dict[str, Any]]) -> list[str]:
    tuples: list[str] = []
    seen: set[str] = set()
    for f in findings:
        if f.get("polarity") != "present":
            continue
        ent = str(f.get("entity") or "").strip()
        if not ent or ent == "Normal_Study":
            continue
        lat = str(f.get("laterality") or "none").strip().lower()
        zone = str(f.get("zone") or "none").strip().lower()
        size = str(f.get("size_bucket") or "none").strip().lower()
        key = f"{ent.lower()}|{lat}|{zone}|{size}"
        if key not in seen:
            seen.add(key)
            tuples.append(key)
    return tuples


def load_dense_annotations() -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    ann_2d: dict[int, dict[str, Any]] = {}
    ann_3d: dict[int, dict[str, Any]] = {}
    shard_files = sorted(DENSE_DIR.glob("dense_all_shard*.jsonl"))
    if not shard_files:
        raise FileNotFoundError(f"No dense_all_shard*.jsonl files found in {DENSE_DIR}")
    for sf in shard_files:
        with sf.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                dom = rec.get("domain")
                ridx = int(rec["row_idx"])
                ann = rec.get("annotation")
                if not isinstance(ann, dict):
                    continue
                if dom == "2d":
                    ann_2d[ridx] = ann
                elif dom == "3d":
                    ann_3d[ridx] = ann
    logging.info(
        "%s", f"Loaded dense annotations: 2D={len(ann_2d)}, 3D={len(ann_3d)} from {len(shard_files)} shard files."
    )
    return ann_2d, ann_3d


def ensure_symlink(dst: Path, src: Path) -> None:
    if dst.is_symlink() or dst.exists():
        return
    if src.exists():
        os.symlink(src, dst)


def merge_2d(ann_2d: dict[int, dict[str, Any]]) -> dict[str, Any]:
    OUT_2D_DIR.mkdir(parents=True, exist_ok=True)
    for item in ("images", "train_delta_pairs_v4_tf.jsonl", "train_delta_pairs.jsonl"):
        ensure_symlink(OUT_2D_DIR / item, SRC_2D_DIR / item)

    stats = Counter()
    in_path = SRC_2D_DIR / "train_v5.jsonl"
    out_path = OUT_2D_DIR / "train_v6.jsonl"

    with in_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for idx, line in enumerate(fin):
            if not line.strip():
                continue
            row = json.loads(line)
            stats["total_2d"] += 1

            # Clean any literal "None" hard_neg_text
            if not clean_str(row.get("hard_neg_text")):
                row["hard_neg_text"] = ""

            ann = ann_2d.get(idx)
            if ann is not None:
                stats["annotated_2d"] += 1
                findings = ann.get("findings") or []
                pos_nih = set(row.get("pos_labels") or [])
                neg_nih = set(row.get("neg_labels") or [])
                pos_ext = set(row.get("extra_pos_labels") or [])
                neg_ext = set(row.get("extra_neg_labels") or [])
                uncertain = set(row.get("uncertain_labels") or [])
                has_normal_tag = False

                for f in findings:
                    raw_ent = str(f.get("entity") or "").strip()
                    ent = CXR_ENTITY_ALIASES.get(raw_ent, raw_ent)
                    pol = str(f.get("polarity") or "").strip().lower()
                    if ent == "Normal_Study" and pol == "present":
                        has_normal_tag = True
                        continue
                    if ent not in CXR24_SET:
                        continue
                    if pol == "present":
                        if ent in NIH14_SET:
                            pos_nih.add(ent)
                            neg_nih.discard(ent)
                        else:
                            pos_ext.add(ent)
                            neg_ext.discard(ent)
                        uncertain.discard(ent)
                    elif pol == "absent":
                        if ent in NIH14_SET:
                            if ent not in pos_nih:
                                neg_nih.add(ent)
                        else:
                            if ent not in pos_ext:
                                neg_ext.add(ent)
                    elif pol == "uncertain" and ent not in pos_nih and ent not in pos_ext:
                        uncertain.add(ent)
                        neg_nih.discard(ent)
                        neg_ext.discard(ent)

                row["pos_labels"] = sorted(pos_nih)
                row["neg_labels"] = sorted(neg_nih)
                row["extra_pos_labels"] = sorted(pos_ext)
                row["extra_neg_labels"] = sorted(neg_ext)
                row["uncertain_labels"] = sorted(uncertain)
                if has_normal_tag and not pos_nih and not pos_ext and not uncertain:
                    row["explicit_normal"] = True

                tuples = build_finding_tuples(findings)
                if tuples:
                    row["finding_tuples"] = tuples
                    stats["rows_with_tuples_2d"] += 1

                s_en = clean_str(ann.get("short_localized_en"))
                s_pl = clean_str(ann.get("short_localized_pl"))
                hn_sp = clean_str(ann.get("hard_neg_spatial"))
                hn_pol = clean_str(ann.get("hard_neg_polarity"))
                if s_en:
                    row["short_localized_en"] = s_en
                    stats["has_short_loc_en_2d"] += 1
                if s_pl:
                    row["short_localized_pl"] = s_pl
                    stats["has_short_loc_pl_2d"] += 1
                if hn_sp and is_valid_hard_neg(hn_sp, s_en):
                    row["hard_neg_spatial"] = hn_sp
                    stats["has_hn_spatial_2d"] += 1
                elif hn_sp:
                    stats["dropped_echo_hn_spatial_2d"] += 1
                if hn_pol and is_valid_hard_neg(hn_pol, s_en):
                    row["hard_neg_polarity"] = hn_pol
                    if not row.get("hard_neg_text"):
                        row["hard_neg_text"] = hn_pol
                elif hn_pol:
                    stats["dropped_echo_hn_pol_2d"] += 1
                if uncertain:
                    stats["rows_with_uncertain_2d"] += 1
                for e in ("Mediastinal_Shift", "Pleural_Other", "Bone_Lesion", "Tracheal_Deviation"):
                    if e in pos_ext:
                        stats[f"pos_{e}"] += 1

            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    return dict(stats)


def merge_3d(ann_3d: dict[int, dict[str, Any]]) -> dict[str, Any]:
    OUT_3D_DIR.mkdir(parents=True, exist_ok=True)
    for item in ("volumes", "train_delta_3d_v4_tf.jsonl", "train_delta_3d.jsonl"):
        ensure_symlink(OUT_3D_DIR / item, SRC_3D_DIR / item)

    stats = Counter()
    in_path = SRC_3D_DIR / "train_v5.jsonl"
    out_path = OUT_3D_DIR / "train_v6.jsonl"

    with in_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for idx, line in enumerate(fin):
            if not line.strip():
                continue
            row = json.loads(line)
            stats["total_3d"] += 1
            ont = str(row.get("known_ontology") or "")
            if ont == "ct_rate_18":
                row["source"] = "ct_rate"
            elif ont == "totalseg_mri":
                row["source"] = "totalseg_mri"
            elif ont == "abdomen_atlas":
                row["source"] = "abdomen_atlas"

            if not clean_str(row.get("hard_neg_text")):
                row["hard_neg_text"] = ""

            ann = ann_3d.get(idx)
            if ann is not None:
                stats["annotated_3d"] += 1
                findings = ann.get("findings") or []
                tuples = build_finding_tuples(findings)
                if tuples:
                    row["finding_tuples"] = tuples
                    stats["rows_with_tuples_3d"] += 1
                s_en = clean_str(ann.get("short_localized_en"))
                s_pl = clean_str(ann.get("short_localized_pl"))
                hn_sp = clean_str(ann.get("hard_neg_spatial"))
                hn_pol = clean_str(ann.get("hard_neg_polarity"))
                if s_en:
                    row["short_localized_en"] = s_en
                if s_pl:
                    row["short_localized_pl"] = s_pl
                if hn_sp and is_valid_hard_neg(hn_sp, s_en):
                    row["hard_neg_spatial"] = hn_sp
                    stats["has_hn_spatial_3d"] += 1
                elif hn_sp:
                    stats["dropped_echo_hn_spatial_3d"] += 1
                if hn_pol and is_valid_hard_neg(hn_pol, s_en):
                    row["hard_neg_polarity"] = hn_pol
                    if not row.get("hard_neg_text"):
                        row["hard_neg_text"] = hn_pol
                elif hn_pol:
                    hn_pol = ""
                    stats["dropped_echo_hn_pol_3d"] += 1

                if ont == "ct_rate_18":
                    unc = []
                    for f in findings:
                        if str(f.get("polarity", "")).lower() == "uncertain":
                            mapped = CT_RATE_ENTITY_MAP.get(str(f.get("entity", "")))
                            if mapped:
                                unc.append(mapped)
                    if unc:
                        row["uncertain_labels"] = sorted(set(unc))
                        stats["ct_rate_uncertain"] += 1

                elif ont == "abdomen_atlas":
                    abd_pos: set[str] = set()
                    abd_neg: set[str] = set()
                    abd_unc: set[str] = set()
                    for lbl in row.get("pos_labels") or []:
                        m = ABD_LEGACY_MAP.get(str(lbl).strip().lower())
                        if m:
                            abd_pos.add(m)
                    for lbl in row.get("neg_labels") or []:
                        m = ABD_LEGACY_MAP.get(str(lbl).strip().lower())
                        if m and m not in abd_pos:
                            abd_neg.add(m)
                    for f in findings:
                        ent = str(f.get("entity") or "").strip()
                        pol = str(f.get("polarity") or "").strip().lower()
                        if ent not in ABD12_SET:
                            continue
                        if pol == "present":
                            abd_pos.add(ent)
                            abd_neg.discard(ent)
                        elif pol == "absent" and ent not in abd_pos:
                            abd_neg.add(ent)
                        elif pol == "uncertain" and ent not in abd_pos:
                            abd_unc.add(ent)
                            abd_neg.discard(ent)
                    row["abdomen_pos_labels"] = sorted(abd_pos)
                    row["abdomen_neg_labels"] = sorted(abd_neg)
                    if abd_unc:
                        row["uncertain_labels"] = sorted(abd_unc)
                    # Replace broken v5 hard_neg_text ("None") with fresh Qwen3.6 counterfactual!
                    if hn_pol:
                        row["hard_neg_text"] = hn_pol
                    stats["abdomen_fixed"] += 1

                elif ont == "totalseg_mri":
                    # CRITICAL v6 DATA FIX: purge corrupted chest-CT text fields from v5 TotalSeg MRI!
                    raw_organs = (
                        " ".join(str(x).lower() for x in (row.get("pos_labels") or []))
                        + " "
                        + str(row.get("text_long") or "").lower()
                    )
                    mri_pos: list[str] = []
                    mri_neg: list[str] = []
                    for organ, kws in MRI_ORGAN_KEYWORDS.items():
                        if any(kw in raw_organs for kw in kws):
                            mri_pos.append(organ)
                        else:
                            mri_neg.append(organ)
                    row["mri_pos_labels"] = mri_pos
                    row["mri_neg_labels"] = mri_neg
                    if s_en:
                        row["text_short"] = s_en
                        row["text_paraphrase"] = s_en
                    else:
                        row["text_short"] = row.get("text_long", "")
                        row["text_paraphrase"] = row.get("text_long", "")
                    if s_pl:
                        row["text_pl"] = s_pl
                    elif mri_pos:
                        pl_list = ", ".join(MRI_ORGAN_PL[o] for o in mri_pos)
                        row["text_pl"] = f"Wolumetryczne badanie MRI uwidaczniające struktury: {pl_list}."
                    else:
                        row["text_pl"] = ""
                    if mri_pos:
                        es_list = ", ".join(MRI_ORGAN_ES[o] for o in mri_pos)
                        row["text_es"] = (
                            f"Resonancia magnética volumétrica 3D que muestra las siguientes estructuras anatómicas: {es_list}."
                        )
                    else:
                        row["text_es"] = ""
                    row["hard_neg_text"] = hn_pol or ""
                    stats["totalseg_mri_cleaned"] += 1

            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    return dict(stats)


def main() -> None:
    ann_2d, ann_3d = load_dense_annotations()
    s2 = merge_2d(ann_2d)
    s3 = merge_3d(ann_3d)
    summary = {"2d": s2, "3d": s3}
    out_stats = Path.home() / "radstral_v6/data/v6_manifest_stats.json"
    out_stats.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logging.info("%s", "\n=== RADSTRAL v6 MANIFESTS BUILT ===")
    logging.info("%s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
