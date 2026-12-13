#!/usr/bin/env python3
"""Build unified multi-modal 20x20 spatial grounding dataset for Radstral-1B v6.

Ingests 9 open multi-modal sources (TRAIN SPLITS ONLY, zero leakage vs eval/test sets):
  1. ChestX-Det train (CXR, 13 pathologies, split into train + 300 loc_dev)
  2. SIIM Pneumothorax train (CXR, pneumothorax pos/neg)
  3. AMOS22 CT train (Abdomen CT, 14 organs, multi-window HU RGB)
  4. AMOS22 MRI train (Abdomen MRI, 14 organs, percentile-clipped RGB)
  5. UMIE KiTS23 (Abdomen CT, kidney / kidney_tumor / kidney_cyst)
  6. UMIE Brain ICH (Head CT, phase_name == 'Brain' ONLY, intracranial_hemorrhage)
  7. UMIE Lungs (Chest CT, lung_parenchyma)
  8. Brain Tumor MRI train (Brain MRI, COCO polygon masks -> brain_tumor)
  9. Kvasir-SEG train (GI Endoscopy, gastrointestinal_polyp)

Outputs under ~/radstral_v6/masks/:
  - images/<source>/<id>.jpg (560x560 RGB)
  - seg_v6_train.jsonl
  - seg_v6_loc_dev.jsonl
  - seg_v6_stats.json
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import logging
import random
from collections import Counter
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

OUT_ROOT = Path.home() / "radstral_v6/masks"
RAW_ROOT = OUT_ROOT / "raw"
IMG_DIR = OUT_ROOT / "images"
GRID = 20
IMG_SIZE = 560

CHESTX_CLASSES = [
    "atelectasis",
    "calcification",
    "cardiomegaly",
    "consolidation",
    "diffuse_nodule",
    "effusion",
    "emphysema",
    "fibrosis",
    "fracture",
    "mass",
    "nodule",
    "pleural_thickening",
    "pneumothorax",
]

AMOS_LABELS = {
    1: "spleen",
    2: "right_kidney",
    3: "left_kidney",
    4: "gallbladder",
    5: "esophagus",
    6: "liver",
    7: "stomach",
    8: "aorta",
    9: "inferior_vena_cava",
    10: "pancreas",
    11: "right_adrenal",
    12: "left_adrenal",
    13: "duodenum",
    14: "urinary_bladder",
}


def compute_dhash(img: Image.Image) -> str:
    g = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).reshape(-1)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:016x}"


def open_image_field(val: Any) -> Image.Image:
    if isinstance(val, dict) and val.get("bytes") is not None:
        return Image.open(io.BytesIO(val["bytes"]))
    if isinstance(val, (bytes, bytearray)):
        return Image.open(io.BytesIO(val))
    raise ValueError(f"Unsupported image field type: {type(val)}")


def mask_to_sparse_20x20(mask_bin: np.ndarray, grid: int = GRID) -> list[list[int]]:
    """Area-average binary mask (H, W) into (20, 20) grid and return sparse [[idx, val_u8], ...]."""
    if mask_bin.ndim == 3:
        mask_bin = mask_bin[..., 0]
    m_u8 = (mask_bin > 0).astype(np.uint8) * 255
    pil_m = Image.fromarray(m_u8, mode="L").resize((grid, grid), Image.Resampling.BOX)
    arr = np.asarray(pil_m, dtype=np.uint8).reshape(-1)
    entries = [[int(i), int(v)] for i, v in enumerate(arr) if int(v) >= 13]  # >= 5% patch coverage
    return entries


def save_rgb_560(img: Image.Image, rel_path: str) -> str:
    out_path = OUT_ROOT / rel_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = img.convert("RGB")
    if rgb.size != (IMG_SIZE, IMG_SIZE):
        rgb = rgb.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC)
    rgb.save(out_path, format="JPEG", quality=93)
    return rel_path


def ct_hu_to_rgb(slice_hu: np.ndarray) -> Image.Image:
    """3-channel radiological abdominal/chest multi-window HU -> uint8 RGB (soft-tissue, liver, bone)."""

    def _win(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
        return np.clip((x - lo) / (hi - lo), 0.0, 1.0)

    r = _win(slice_hu, -160.0, 240.0)  # soft tissue (W=400, L=40)
    g = _win(slice_hu, -40.0, 160.0)  # liver/parenchyma (W=200, L=60)
    b = _win(slice_hu, -300.0, 1100.0)  # wide bone/lung contrast
    rgb = (np.stack([r, g, b], axis=-1) * 255.0).round().astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def mri_slice_to_rgb(slice_f: np.ndarray) -> Image.Image:
    pos = slice_f[slice_f > 0]
    if pos.size < 32:
        lo, hi = float(slice_f.min()), float(slice_f.max())
    else:
        lo = float(np.percentile(pos, 1.0))
        hi = float(np.percentile(pos, 99.5))
    if hi <= lo + 1e-5:
        hi = lo + 1.0
    norm = np.clip((slice_f - lo) / (hi - lo), 0.0, 1.0)
    u8 = (norm * 255.0).round().astype(np.uint8)
    return Image.fromarray(np.stack([u8, u8, u8], axis=-1), mode="RGB")


def build_eval_leakage_blocklist() -> tuple[set[str], set[str]]:
    """Collect image_ids and dhashes from ChestX-Det test (n=553) and sota_2d eval sets."""
    blocked_ids: set[str] = set()
    blocked_hashes: set[str] = set()

    # 1. ChestX-Det test parquets
    test_pqs = sorted((Path.home() / "radstral_sota_data/.cache").rglob("*ChestX-Det*/**/test-*.parquet"))
    for pq_path in test_pqs:
        tbl = pq.read_table(pq_path, columns=["image_id", "image"])
        for row in tbl.to_pylist():
            blocked_ids.add(str(row["image_id"]))
            with contextlib.suppress(Exception):
                blocked_hashes.add(compute_dhash(open_image_field(row["image"])))

    # 2. Existing sota_2d eval / heldout CXR images
    sota_2d = Path.home() / "radstral_sota_data/sota_2d"
    for jpath in sorted(sota_2d.glob("eval*.jsonl")) + sorted(sota_2d.glob("heldout*.jsonl")):
        with jpath.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                img_rel = r.get("image")
                if not img_rel:
                    continue
                p = sota_2d / img_rel
                if p.exists():
                    try:
                        with Image.open(p) as im:
                            blocked_hashes.add(compute_dhash(im))
                    except Exception:
                        pass
    logging.info(
        "%s", f"[LeakageGuard] Blocked {len(blocked_ids)} ChestX-Det test IDs and {len(blocked_hashes)} eval dhashes."
    )
    return blocked_ids, blocked_hashes


def ingest_chestx_det(
    blocked_ids: set[str], blocked_hashes: set[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_pqs = sorted((Path.home() / "radstral_sota_data/.cache").rglob("*ChestX-Det*/**/train-*.parquet"))
    rows: list[dict[str, Any]] = []
    skipped_leak = 0
    for pq_path in train_pqs:
        tbl = pq.read_table(pq_path)
        for row in tbl.to_pylist():
            img_id = str(row["image_id"])
            if img_id in blocked_ids:
                skipped_leak += 1
                continue
            img = open_image_field(row["image"])
            dh = compute_dhash(img)
            if dh in blocked_hashes:
                skipped_leak += 1
                continue
            pos_masks: dict[str, list[list[int]]] = {}
            neg_concepts: list[str] = []
            for cls in CHESTX_CLASSES:
                has_m = bool(row.get(f"has_{cls}_mask", False))
                m_field = row.get(f"{cls}_mask")
                if has_m and m_field is not None:
                    m_img = open_image_field(m_field).convert("L")
                    sparse = mask_to_sparse_20x20(np.asarray(m_img, dtype=np.uint8))
                    if sparse:
                        pos_masks[cls] = sparse
                    else:
                        neg_concepts.append(cls)
                else:
                    neg_concepts.append(cls)
            rel = save_rgb_560(img, f"images/chestx_det/{img_id}.jpg")
            rows.append(
                {
                    "id": f"chestx_det_{img_id}",
                    "image": rel,
                    "modality": "cxr",
                    "source": "chestx_det",
                    "pos_masks": pos_masks,
                    "neg_concepts": neg_concepts,
                }
            )

    # Deterministic 300-image loc_dev split (prefer positive rows in loc_dev for rich localization metrics)
    rng = random.Random(2026)
    pos_rows = [r for r in rows if r["pos_masks"]]
    neg_rows = [r for r in rows if not r["pos_masks"]]
    rng.shuffle(pos_rows)
    rng.shuffle(neg_rows)
    loc_dev = pos_rows[:240] + neg_rows[:60]
    train_rows = pos_rows[240:] + neg_rows[60:]
    rng.shuffle(train_rows)
    logging.info("%s", f"[ChestX-Det] train={len(train_rows)}, loc_dev={len(loc_dev)}, skipped_leak={skipped_leak}")
    return train_rows, loc_dev


def ingest_siim_pneumothorax(blocked_hashes: set[str], max_total: int = 1600) -> list[dict[str, Any]]:
    pq_path = RAW_ROOT / "open_multimodal/siim_pneumothorax/data/train-00000-of-00001.parquet"
    if not pq_path.exists():
        pqs = sorted((RAW_ROOT / "open_multimodal/siim_pneumothorax").rglob("train-*.parquet"))
        pq_path = pqs[0]
    tbl = pq.read_table(pq_path).to_pylist()
    pos_items = [r for r in tbl if int(r.get("has_pneumo", 0)) == 1]
    neg_items = [r for r in tbl if int(r.get("has_pneumo", 0)) == 0]
    rng = random.Random(2027)
    rng.shuffle(pos_items)
    rng.shuffle(neg_items)
    selected = pos_items[: max_total // 2] + neg_items[: max_total // 2]
    rng.shuffle(selected)

    rows: list[dict[str, Any]] = []
    skipped = 0
    for idx, r in enumerate(selected):
        img = open_image_field(r["image"])
        if compute_dhash(img) in blocked_hashes:
            skipped += 1
            continue
        rid = hashlib.md5(str(r.get("image_id", idx)).encode()).hexdigest()[:12]
        pos_masks: dict[str, list[list[int]]] = {}
        neg_concepts: list[str] = []
        if int(r.get("has_pneumo", 0)) == 1 and r.get("mask") is not None:
            m_arr = np.asarray(open_image_field(r["mask"]).convert("L"), dtype=np.uint8)
            sparse = mask_to_sparse_20x20(m_arr)
            if sparse:
                pos_masks["pneumothorax"] = sparse
            else:
                neg_concepts.append("pneumothorax")
        else:
            neg_concepts.append("pneumothorax")
        rel = save_rgb_560(img, f"images/siim_pneumo/{rid}.jpg")
        rows.append(
            {
                "id": f"siim_{rid}",
                "image": rel,
                "modality": "cxr",
                "source": "siim_pneumothorax",
                "pos_masks": pos_masks,
                "neg_concepts": neg_concepts,
            }
        )
    logging.info(
        "%s", f"[SIIM] rows={len(rows)} (pos={sum(1 for x in rows if x['pos_masks'])}, skipped_leak={skipped})"
    )
    return rows


def ingest_amos22(subdir: str, modality: str, source: str, slices_per_vol: int) -> list[dict[str, Any]]:
    img_dir = RAW_ROOT / subdir / "train/imagesTr"
    lbl_dir = RAW_ROOT / subdir / "train/labelsTr"
    vol_paths = sorted(img_dir.glob("*.nii.gz"))
    rows: list[dict[str, Any]] = []
    all_organs = list(AMOS_LABELS.values())

    for vp in vol_paths:
        lp = lbl_dir / vp.name
        if not lp.exists():
            continue
        try:
            img_nii = nib.as_closest_canonical(nib.load(str(vp)))
            lbl_nii = nib.as_closest_canonical(nib.load(str(lp)))
            vol = img_nii.get_fdata(dtype=np.float32)
            lbl = np.asarray(lbl_nii.dataobj, dtype=np.int16)
        except Exception as exc:
            logging.info("%s", f"  [WARN] Failed to read {vp.name}: {exc}")
            continue
        if vol.ndim != 3 or lbl.shape != vol.shape:
            continue
        nz = vol.shape[2]
        # Find axial slices containing at least 1 labeled organ (labels 1..14)
        valid_z = [z for z in range(nz) if np.any((lbl[:, :, z] >= 1) & (lbl[:, :, z] <= 14))]
        if not valid_z:
            continue
        if len(valid_z) > slices_per_vol:
            idxs = np.linspace(0, len(valid_z) - 1, num=slices_per_vol).round().astype(int)
            chosen_z = [valid_z[i] for i in idxs]
        else:
            chosen_z = valid_z

        stem = vp.name.replace(".nii.gz", "")
        for z in chosen_z:
            sl_img = np.rot90(vol[:, :, z], k=1)
            sl_lbl = np.rot90(lbl[:, :, z], k=1)
            pos_masks: dict[str, list[list[int]]] = {}
            for lid, cname in AMOS_LABELS.items():
                m_bin = sl_lbl == lid
                if not m_bin.any():
                    continue
                sparse = mask_to_sparse_20x20(m_bin)
                if sparse:
                    pos_masks[cname] = sparse
            if not pos_masks:
                continue
            neg_concepts = [c for c in all_organs if c not in pos_masks]
            pil_img = ct_hu_to_rgb(sl_img) if modality == "ct" else mri_slice_to_rgb(sl_img)
            rel = save_rgb_560(pil_img, f"images/{source}/{stem}_z{z:03d}.jpg")
            rows.append(
                {
                    "id": f"{source}_{stem}_z{z:03d}",
                    "image": rel,
                    "modality": modality,
                    "source": source,
                    "pos_masks": pos_masks,
                    "neg_concepts": neg_concepts,
                }
            )
    logging.info("%s", f"[{source}] volumes={len(vol_paths)}, slices={len(rows)}")
    return rows


def ingest_umie_kits23(target_slices: int = 1500) -> list[dict[str, Any]]:
    pqs = sorted((RAW_ROOT / "umie_datasets/kits23").glob("*.parquet"))
    # First pass: collect slices with kidney_tumor (2) / kidney_cyst (3) / kidney (1) balanced across studies
    rng = random.Random(2028)
    tumor_rows: list[dict[str, Any]] = []
    kidney_rows: list[dict[str, Any]] = []
    per_study_tumor = Counter()
    per_study_kid = Counter()

    for pq_path in pqs:
        pf = pq.ParquetFile(pq_path)
        for batch in pf.iter_batches(batch_size=512, columns=["image", "mask", "study_id", "umie_id"]):
            for r in batch.to_pylist():
                sid = str(r["study_id"])
                if per_study_tumor[sid] >= 6 and per_study_kid[sid] >= 3:
                    continue
                m_arr = np.asarray(open_image_field(r["mask"]).convert("L"), dtype=np.uint8)
                has_t = bool((m_arr == 2).any())
                has_c = bool((m_arr == 3).any())
                has_k = bool((m_arr == 1).any())
                if not (has_t or has_c or has_k):
                    continue
                if (has_t or has_c) and per_study_tumor[sid] < 6:
                    pos_masks: dict[str, list[list[int]]] = {}
                    for val, cname in [(1, "kidney"), (2, "kidney_tumor"), (3, "kidney_cyst")]:
                        sp = mask_to_sparse_20x20(m_arr == val)
                        if sp:
                            pos_masks[cname] = sp
                    if "kidney_tumor" in pos_masks or "kidney_cyst" in pos_masks:
                        per_study_tumor[sid] += 1
                        uid = str(r["umie_id"]).replace(".png", "")
                        rel = save_rgb_560(open_image_field(r["image"]), f"images/umie_kits23/{uid}.jpg")
                        neg = [c for c in ("kidney", "kidney_tumor", "kidney_cyst") if c not in pos_masks]
                        tumor_rows.append(
                            {
                                "id": f"umie_kits23_{uid}",
                                "image": rel,
                                "modality": "ct",
                                "source": "umie_kits23",
                                "pos_masks": pos_masks,
                                "neg_concepts": neg,
                            }
                        )
                elif has_k and per_study_kid[sid] < 3 and len(kidney_rows) < 700:
                    sp_k = mask_to_sparse_20x20(m_arr == 1)
                    if sp_k:
                        per_study_kid[sid] += 1
                        uid = str(r["umie_id"]).replace(".png", "")
                        rel = save_rgb_560(open_image_field(r["image"]), f"images/umie_kits23/{uid}.jpg")
                        kidney_rows.append(
                            {
                                "id": f"umie_kits23_{uid}",
                                "image": rel,
                                "modality": "ct",
                                "source": "umie_kits23",
                                "pos_masks": {"kidney": sp_k},
                                "neg_concepts": ["kidney_tumor", "kidney_cyst"],
                            }
                        )
    rng.shuffle(tumor_rows)
    rng.shuffle(kidney_rows)
    n_t = min(len(tumor_rows), int(target_slices * 0.7))
    n_k = min(len(kidney_rows), target_slices - n_t)
    rows = tumor_rows[:n_t] + kidney_rows[:n_k]
    logging.info("%s", f"[UMIE KiTS23] total={len(rows)} (tumor/cyst={n_t}, kidney_only={n_k})")
    return rows


def ingest_umie_brain_ich(max_neg: int = 450) -> list[dict[str, Any]]:
    pq_path = sorted((RAW_ROOT / "umie_datasets/brain_with_intracranial_hemorrhage").glob("*.parquet"))[0]
    pf = pq.ParquetFile(pq_path)
    pos_rows: list[dict[str, Any]] = []
    neg_candidates: list[dict[str, Any]] = []
    for batch in pf.iter_batches(batch_size=512, columns=["image", "mask", "phase_name", "umie_id"]):
        for r in batch.to_pylist():
            if str(r.get("phase_name", "")) != "Brain":
                continue
            m_arr = np.asarray(open_image_field(r["mask"]).convert("L"), dtype=np.uint8)
            sp = mask_to_sparse_20x20(m_arr > 0)
            uid = str(r["umie_id"]).replace(".png", "")
            if sp:
                rel = save_rgb_560(open_image_field(r["image"]), f"images/umie_brain_ich/{uid}.jpg")
                pos_rows.append(
                    {
                        "id": f"umie_ich_{uid}",
                        "image": rel,
                        "modality": "head_ct",
                        "source": "umie_brain_ich",
                        "pos_masks": {"intracranial_hemorrhage": sp},
                        "neg_concepts": [],
                    }
                )
            else:
                neg_candidates.append(r)

    rng = random.Random(2029)
    rng.shuffle(neg_candidates)
    neg_rows: list[dict[str, Any]] = []
    for r in neg_candidates[: min(max_neg, max(200, len(pos_rows)))]:
        uid = str(r["umie_id"]).replace(".png", "")
        rel = save_rgb_560(open_image_field(r["image"]), f"images/umie_brain_ich/{uid}.jpg")
        neg_rows.append(
            {
                "id": f"umie_ich_{uid}",
                "image": rel,
                "modality": "head_ct",
                "source": "umie_brain_ich",
                "pos_masks": {},
                "neg_concepts": ["intracranial_hemorrhage"],
            }
        )
    rows = pos_rows + neg_rows
    logging.info(
        "%s", f"[UMIE Brain ICH (Brain window ONLY)] total={len(rows)} (pos={len(pos_rows)}, neg={len(neg_rows)})"
    )
    return rows


def ingest_umie_lungs() -> list[dict[str, Any]]:
    pq_path = sorted((RAW_ROOT / "umie_datasets/finding_and_measuring_lungs").glob("*.parquet"))[0]
    rows: list[dict[str, Any]] = []
    for r in pq.read_table(pq_path, columns=["image", "mask", "umie_id"]).to_pylist():
        m_arr = np.asarray(open_image_field(r["mask"]).convert("L"), dtype=np.uint8)
        sp = mask_to_sparse_20x20(m_arr > 0)
        if not sp:
            continue
        uid = str(r["umie_id"]).replace(".png", "")
        rel = save_rgb_560(open_image_field(r["image"]), f"images/umie_lungs/{uid}.jpg")
        rows.append(
            {
                "id": f"umie_lungs_{uid}",
                "image": rel,
                "modality": "ct",
                "source": "umie_lungs",
                "pos_masks": {"lung_parenchyma": sp},
                "neg_concepts": [],
            }
        )
    logging.info("%s", f"[UMIE Lungs] total={len(rows)}")
    return rows


def ingest_brain_tumor_mri() -> list[dict[str, Any]]:
    pqs = sorted((RAW_ROOT / "open_multimodal/brain_tumor_mri").rglob("train-*.parquet"))
    grouped: dict[str, dict[str, Any]] = {}
    for pq_path in pqs:
        for r in pq.read_table(pq_path, columns=["file_name", "image", "segmentation", "width", "height"]).to_pylist():
            fname = str(r["file_name"])
            if fname not in grouped:
                grouped[fname] = {
                    "image": r["image"],
                    "width": int(r["width"]),
                    "height": int(r["height"]),
                    "polys": [],
                }
            segs = r.get("segmentation") or []
            for poly in segs:
                if isinstance(poly, list) and len(poly) >= 6:
                    grouped[fname]["polys"].append(poly)

    rows: list[dict[str, Any]] = []
    for _idx, (fname, info) in enumerate(sorted(grouped.items())):
        w, h = info["width"], info["height"]
        if w <= 0 or h <= 0 or not info["polys"]:
            continue
        mask_pil = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(mask_pil)
        for poly in info["polys"]:
            pts = [(float(poly[k]), float(poly[k + 1])) for k in range(0, len(poly) - 1, 2)]
            if len(pts) >= 3:
                draw.polygon(pts, fill=255)
        sp = mask_to_sparse_20x20(np.asarray(mask_pil, dtype=np.uint8))
        if not sp:
            continue
        rid = hashlib.md5(fname.encode()).hexdigest()[:12]
        rel = save_rgb_560(open_image_field(info["image"]), f"images/brain_tumor_mri/{rid}.jpg")
        rows.append(
            {
                "id": f"brain_mri_{rid}",
                "image": rel,
                "modality": "mri",
                "source": "brain_tumor_mri",
                "pos_masks": {"brain_tumor": sp},
                "neg_concepts": [],
            }
        )
    logging.info("%s", f"[Brain Tumor MRI] total={len(rows)}")
    return rows


def ingest_kvasir_seg() -> list[dict[str, Any]]:
    pqs = sorted((RAW_ROOT / "open_multimodal/kvasir_seg").rglob("train-*.parquet"))
    rows: list[dict[str, Any]] = []
    for pq_path in pqs:
        for r in pq.read_table(pq_path, columns=["name", "image", "annotation"]).to_pylist():
            name = str(r["name"])
            m_arr = np.asarray(open_image_field(r["annotation"]).convert("L"), dtype=np.uint8)
            sp = mask_to_sparse_20x20(m_arr > 127)
            if not sp:
                continue
            rel = save_rgb_560(open_image_field(r["image"]), f"images/kvasir_seg/{name}.jpg")
            rows.append(
                {
                    "id": f"kvasir_{name}",
                    "image": rel,
                    "modality": "endoscopy",
                    "source": "kvasir_seg",
                    "pos_masks": {"gastrointestinal_polyp": sp},
                    "neg_concepts": [],
                }
            )
    logging.info("%s", f"[Kvasir-SEG] total={len(rows)}")
    return rows


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    blocked_ids, blocked_hashes = build_eval_leakage_blocklist()
    cx_train, cx_dev = ingest_chestx_det(blocked_ids, blocked_hashes)
    siim_rows = ingest_siim_pneumothorax(blocked_hashes, max_total=1600)
    amos_ct_rows = ingest_amos22("amos22_ct", "ct", "amos22_ct", slices_per_vol=9)
    amos_mri_rows = ingest_amos22("amos22_mri", "mri", "amos22_mri", slices_per_vol=20)
    kits_rows = ingest_umie_kits23(target_slices=1500)
    ich_rows = ingest_umie_brain_ich(max_neg=450)
    lungs_rows = ingest_umie_lungs()
    brain_mri_rows = ingest_brain_tumor_mri()
    kvasir_rows = ingest_kvasir_seg()

    all_train = (
        cx_train
        + siim_rows
        + amos_ct_rows
        + amos_mri_rows
        + kits_rows
        + ich_rows
        + lungs_rows
        + brain_mri_rows
        + kvasir_rows
    )
    rng = random.Random(202606)
    rng.shuffle(all_train)

    train_out = OUT_ROOT / "seg_v6_train.jsonl"
    dev_out = OUT_ROOT / "seg_v6_loc_dev.jsonl"
    with train_out.open("w", encoding="utf-8") as f:
        for r in all_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dev_out.open("w", encoding="utf-8") as f:
        for r in cx_dev:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_src = Counter(r["source"] for r in all_train)
    by_mod = Counter(r["modality"] for r in all_train)
    concept_pos = Counter()
    for r in all_train:
        for c in r["pos_masks"]:
            concept_pos[c] += 1

    stats = {
        "train_total": len(all_train),
        "loc_dev_total": len(cx_dev),
        "by_source": dict(by_src),
        "by_modality": dict(by_mod),
        "num_unique_concepts": len(concept_pos),
        "concept_pos_counts": dict(concept_pos.most_common()),
    }
    (OUT_ROOT / "seg_v6_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logging.info("%s", "\n=== UNIFIED MULTI-MODAL SEG DATASET BUILT ===")
    logging.info("%s", json.dumps(stats, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
