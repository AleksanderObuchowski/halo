#!/usr/bin/env python3
"""Build the Radstral v10 segmentation manifest using local data and CPU only."""

import logging
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageOps
from scripts.v6.build_multimodal_seg_dataset import CHESTX_CLASSES, mask_to_sparse_20x20
from scripts.v7 import build_v7_2d_and_seg_data as v7

from halo.trainers.multimodal_embedding.spatial_datasets import SpatialMaskGridDataset

OUT = v7.HOME / "radstral_v10"
CACHE = v7.SOTA / ".cache"
MANIFEST = "seg_v10_train.jsonl"
REPORT = "audit_v10_seg_manifest.json"
NIH_IMAGE = re.compile(r"(\d{8})_\d{3}")
SCHEMA = {
    "id",
    "image",
    "modality",
    "source",
    "pos_masks",
    "neg_concepts",
    "image_id",
    "patient_id",
    "pos_spatial_meta",
}
BBOX_URL = "https://raw.githubusercontent.com/mrdchry/NIH-CHEST-XRAY/HEAD/BBox_List_2017.csv"


class NearHashes:
    """Find v7 near matches (pHash distance <=3 and dHash distance <=5)."""

    def __init__(self, hashes):
        self.bands = defaultdict(set)
        for pair in hashes:
            p, d = (int(value, 16) for value in pair)
            for band in self.keys(p):
                self.bands[band].add((p, d, pair))

    @staticmethod
    def keys(p):
        return ((i, (p >> (16 * i)) & 0xFFFF) for i in range(4))

    def matches(self, pair):
        p, d = (int(value, 16) for value in pair)
        for band in self.keys(p):
            for other_p, other_d, other_pair in self.bands.get(band, ()):
                if (p ^ other_p).bit_count() <= 3 and (d ^ other_d).bit_count() <= 5:
                    yield other_pair


def patient(nih_id):
    return str(int(NIH_IMAGE.fullmatch(nih_id)[1]))


def chest_fingerprints(paths):
    by_id = {}
    for path in paths:
        for record in v7.parquet_rows(path, ["image_id", "image"]):
            if record["image_id"] in by_id:
                raise ValueError(f"Repeated ChestX-Det image ID in {path}")
            with Image.open(BytesIO(record["image"]["bytes"])) as raw:
                by_id[record["image_id"]] = v7.fingerprint(ImageOps.exif_transpose(raw).convert("RGB"))
    return by_id


def scan_nih_shard(path, targets):
    """Match ChestX-Det references against the full cached NIH14 train split."""
    index = NearHashes(targets)
    matches = defaultdict(set)
    image_ids = set()
    for row in v7.parquet_rows(path, ["image_id", "image"]):
        nih_id = row["image_id"]
        image_ids.add(nih_id)
        with Image.open(BytesIO(row["image"]["bytes"])) as image:
            hashes = v7.fingerprint(image)
        for target in index.matches(hashes):
            matches[target].add(nih_id)
    return image_ids, dict(matches)


def resolve_chest_aliases(train_hashes, test_hashes, train_map, test_map, workers):
    # Search all test images to block every matching NIH patient, including
    # ambiguous matches. Resolve missing train aliases only for unique matches.
    targets = set(test_hashes.values()) | {
        pair for image_id, pair in train_hashes.items() if image_id not in train_map
    }
    paths = sorted(CACHE.glob("datasets--timm--nih-chest-xray-14/snapshots/*/data/train-*.parquet"))
    if len(paths) != 32:
        raise ValueError(f"Expected all 32 cached NIH14 train shards, found {len(paths)}")
    nih_ids = set()
    matched = defaultdict(set)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(scan_nih_shard, path, targets) for path in paths]
        for future in futures:
            ids, hits = future.result()
            if ids & nih_ids:
                raise ValueError("Duplicate NIH14 image IDs across cached train shards")
            nih_ids.update(ids)
            for pair, aliases in hits.items():
                matched[pair].update(aliases)
    if len(nih_ids) != 86524:
        raise ValueError(f"Expected 86,524 NIH14 train IDs, found {len(nih_ids)}")
    recovered_train = {
        image_id: next(iter(matched[pair]))
        for image_id, pair in train_hashes.items()
        if image_id not in train_map and len(matched[pair]) == 1
    }
    blocked_test = {
        image_id: matched[pair] | ({test_map[image_id]} if image_id in test_map else set())
        for image_id, pair in test_hashes.items()
    }
    audit = {
        "nih14_train_shards": len(paths),
        "nih14_train_images_fingerprinted": len(nih_ids),
        "train_links_from_local_map": len(train_map),
        "test_links_from_local_map": len(test_map),
        "train_links_recovered_from_nih14_train_pixels": len(recovered_train),
        "ambiguous_missing_train_links": sum(
            len(matched[h]) > 1 for k, h in train_hashes.items() if k not in train_map
        ),
        "test_links_recovered_from_nih14_train_pixels": sum(
            bool(aliases) and k not in test_map for k, aliases in blocked_test.items()
        ),
        "test_links_unresolved": sum(not aliases for aliases in blocked_test.values()),
        "test_rows_with_multiple_nih_candidates": sum(len(a) > 1 for a in blocked_test.values()),
        "unresolved_test_image_ids": sorted(k for k, v in blocked_test.items() if not v),
    }
    return train_map | recovered_train, blocked_test, nih_ids, audit


def index_mmvp(ids, patients, hashes, dhashes, chest_to_nih):
    roots = (v7.HOME / "radstral_eval_results", v7.V6 / "results")
    manifests = sorted({path for root in roots for path in root.rglob("rad_mmvp_300_pairs.json")})
    if not manifests:
        raise FileNotFoundError("Rad-MMVP pair manifests")
    images = set()
    counts = {}
    for path in manifests:
        pairs = json.loads(path.read_text(encoding="utf-8"))
        if len(pairs) != 300:
            raise ValueError(f"Incomplete Rad-MMVP pairs in {path}")
        counts[str(path)] = len(pairs)
        for pair in pairs:
            row = pair | {"image_1": pair["img1"], "image_2": pair["img2"]}
            row_ids, row_patients = v7.identities(row, chest_to_nih)
            ids.update(row_ids)
            patients.update(row_patients)
            images.update((path.parent / row[key]).resolve() for key in ("image_1", "image_2"))
    for path in sorted(images):
        with Image.open(path) as image:
            hashes.add(v7.fingerprint(image))
            dhashes.add(v7.legacy_dhash(image))
    return counts, len(images)


def check_bbox(offline):
    """Probe the optional public annotation CSV without downloading images."""
    audit = {"url": BBOX_URL, "rows_added": 0}
    if offline:
        return audit | {"status": "disabled_by_offline_flag"}
    try:
        with urlopen(BBOX_URL, timeout=8) as response:
            payload = response.read(500_001)
    except OSError as exc:
        return audit | {"status": "public_csv_get_failed", "detail": str(exc)}
    if len(payload) > 500_000:
        raise ValueError("Unexpected NIH14 bounding-box CSV size")
    header, *annotations = csv.reader(StringIO(payload.decode("utf-8-sig")))
    if header[:2] != ["Image Index", "Finding Label"]:
        raise ValueError("Unexpected NIH14 bounding-box CSV header")
    annotated_ids = {Path(row[0]).stem for row in annotations if row}
    train_ids = {
        row["id"].partition(":")[2] for row in v7.rows(v7.OUT / v7.DATA / "train_v7.jsonl") if row["source"] == "nih14"
    }
    overlap = annotated_ids & train_ids
    return audit | {
        "status": "no_matching_v7_nih14_train_images" if not overlap else "optional_boxes_omitted",
        "csv_sha256": sha256(payload).hexdigest(),
        "csv_annotation_rows": len(annotations),
        "csv_unique_images": len(annotated_ids),
        "matching_v7_nih14_train_images": len(overlap),
    }


def sparse_masks(record, orientation):
    masks = {}
    for concept in CHESTX_CLASSES:
        field = record[f"{concept}_mask"]
        if field is None:
            continue
        with Image.open(BytesIO(field["bytes"])) as mask:
            if mask.size != (record["width"], record["height"]):
                raise ValueError(f"Mask size mismatch for {record['image_id']}: {concept}")
            # Match the raw image's displayed EXIF orientation.
            if orientation != 1:
                mask.getexif()[274] = orientation
                mask = ImageOps.exif_transpose(mask)
            sparse = mask_to_sparse_20x20(np.asarray(mask.convert("L")))
        if sparse:
            masks[concept] = sparse
    return masks


def row_hashes(image, row, provenance):
    return {v7.fingerprint(image)} | set(v7.recorded_fingerprints(row)) | provenance.get(row["id"], set())


def overlap(
    row,
    blocked_ids,
    blocked_patients,
    chest_to_nih,
    image,
    hashes,
    near,
    dhashes,
    provenance,
    extra_hashes=(),
    extra_dhash=None,
):
    ids, patients = v7.identities(row, chest_to_nih)
    pairs = row_hashes(image, row, provenance) | set(extra_hashes)
    hits = []
    if ids & blocked_ids:
        hits.append("image_id")
    if patients & blocked_patients:
        hits.append("patient_id")
    if pairs & hashes:
        hits.append("exact_paired_hash")
    if any(any(candidate != pair for candidate in near.matches(pair)) for pair in pairs):
        hits.append("near_paired_hash")
    if row["modality"] == "cxr" and (v7.legacy_dhash(image) in dhashes or extra_dhash in dhashes):
        hits.append("legacy_dhash")
    return hits


def populate_links(images):
    source = v7.V6 / v7.MASKS / "images"
    chest_dir = images / "chestx_det"
    chest_dir.mkdir(parents=True)
    for path in sorted(source.iterdir()):
        if path.is_dir() and path.name != chest_dir.name:
            v7.link(path, images / path.name)
    for path in sorted((source / chest_dir.name).iterdir()):
        if path.suffix.lower() in {".jpg", ".jpeg"}:
            v7.link(path, chest_dir / path.name)


def smoke_test(manifest, new_ids):
    dataset = SpatialMaskGridDataset(manifest, image_size=560, grid_size=20, augment=False)
    new = [i for i, row in enumerate(dataset.rows) if row["id"] in new_ids]
    existing_chest = [
        i for i, row in enumerate(dataset.rows) if row["source"] == "chestx_det" and row["id"] not in new_ids
    ]
    other = [i for i, row in enumerate(dataset.rows) if row["source"] != "chestx_det"]
    rng = random.Random(2027)
    new_count = min(len(new), 25)
    chest_count = min(len(existing_chest), 25 - new_count)
    sampled = (
        rng.sample(new, new_count)
        + rng.sample(existing_chest, chest_count)
        + rng.sample(other, 50 - new_count - chest_count)
    )
    for i in sampled:
        row, item = dataset.rows[i], dataset[i]
        if item["image"].mode != "RGB" or item["image"].size != (560, 560):
            raise ValueError(f"Unexpected image output for {row['id']}")
        if item["pos_spatial_meta"] != v7.seg_metadata(row):
            raise ValueError(f"Invalid spatial metadata for {row['id']}")
        for mask in item["pos_masks"].values():
            if mask.shape != (20, 20) or not np.isfinite(mask).all() or not (0 < mask.max() <= 1):
                raise ValueError(f"Invalid mask output for {row['id']}")
    return {
        "samples_loaded": len(sampled),
        "new_chestx_det_samples": new_count,
        "samples_by_source": Counter(dataset.rows[i]["source"] for i in sampled),
        "image_size": 560,
        "grid_size": 20,
        "augment": False,
        "dataset": type(dataset).__name__,
    }


def build(stage, workers, offline):
    snapshot = sorted((CACHE / "datasets--MedOtter--ChestX-Det/snapshots").iterdir())[0] / "data"
    train_paths = sorted(snapshot.glob("train-*.parquet"))
    test_paths = sorted(snapshot.glob("test-*.parquet"))
    mapping_path = CACHE / "chestx-det-nih-train-map.json"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    train_map = {key[6:]: value for key, value in mapping.items() if key.startswith("train_")}
    test_map = {key[5:]: value for key, value in mapping.items() if key.startswith("test_")}

    logging.info("%s", "Indexing the evaluation suite and recovering NIH14 aliases")
    with ProcessPoolExecutor(max_workers=1) as pool:
        evaluation = pool.submit(v7.evaluation_index)
        train_hashes = chest_fingerprints(train_paths)
        test_hashes = chest_fingerprints(test_paths)
        if len(train_hashes) != 3025 or len(test_hashes) != 553:
            raise ValueError(f"Unexpected ChestX-Det split sizes: {len(train_hashes)}, {len(test_hashes)}")
        if train_hashes.keys() & test_hashes.keys():
            raise ValueError("ChestX-Det train and test image IDs overlap")
        if train_map.keys() - train_hashes.keys() or test_map.keys() - test_hashes.keys():
            raise ValueError("ChestX-Det alias file lists IDs absent from their respective split")
        chest_to_nih, test_aliases, nih_ids, linkage = resolve_chest_aliases(
            train_hashes, test_hashes, train_map, test_map, workers
        )
        logging.info(
            "%s %s %s",
            "NIH14 alias scan complete:",
            linkage["train_links_recovered_from_nih14_train_pixels"],
            "train links recovered",
        )
        ids, patients, hashes, dhashes, provenance, _, _, _, _, audit = evaluation.result()

    if audit["unavailable_eval_image_paths"]:
        raise ValueError(f"Missing evaluation images: {audit['unavailable_eval_image_examples']}")
    required = (
        "eval_nih14.jsonl",
        "vindr_cxr.jsonl",
        "chexpert.jsonl",
        "iu_xray.jsonl",
        "padchest_gr.jsonl",
        "montgomery/eval.jsonl",
        "grazpedwri_dx/eval.jsonl",
        "fracatlas/test_image_only.jsonl",
        "seg_v6_loc_dev.jsonl",
        "/heldout_eval_2d/",
    )
    if missing := [key for key in required if not any(key in p for p in audit["evaluation_manifests"])]:
        raise ValueError(f"Evaluation datasets missing from v7 index: {missing}")

    chest_test_native_ids = set().union(*test_aliases.values())
    chest_test_patients = {patient(image_id) for image_id in chest_test_native_ids}
    ids.update(chest_test_native_ids)
    patients.update(chest_test_patients)
    # Re-derive loc-dev NIH aliases after recovering train links.
    for row in v7.rows(v7.V6 / v7.MASKS / "seg_v6_loc_dev.jsonl"):
        row_ids, row_patients = v7.identities(row, chest_to_nih)
        ids.update(row_ids)
        patients.update(row_patients)
    mmvp, mmvp_images = index_mmvp(ids, patients, hashes, dhashes, chest_to_nih)
    near = NearHashes(hashes)
    test_near = NearHashes(set(test_hashes.values()))

    def screen(row, image, extra_hashes=(), extra_dhash=None):
        return overlap(
            row, ids, patients, chest_to_nih, image, hashes, near, dhashes, provenance, extra_hashes, extra_dhash
        )

    masks_dir = stage / "masks"
    populate_links(masks_dir / "images")
    old_manifest = v7.OUT / v7.MASKS / "seg_v7_train.jsonl"
    old_counts = Counter()
    previous_chest_ids = set()
    retained_counts = Counter()
    legacy_dropped = defaultdict(Counter)
    legacy_dropped_rows = []
    new_ids = set()
    raw_dhashes = {}
    masks_by_class = Counter()
    drop_primary, drop_all = Counter(), Counter()
    no_annotated_masks = 0
    test_rejections = Counter()
    manifest = masks_dir / MANIFEST
    with manifest.open("w", encoding="utf-8") as output:
        with old_manifest.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                source = row["source"]
                old_counts[source] += 1
                if source != "chestx_det":
                    with Image.open(masks_dir / row["image"]) as image:
                        reasons = screen(row, image)
                        if reasons:
                            pair = v7.fingerprint(image)
                            legacy_dropped[source].update(reasons)
                            legacy_dropped_rows.append(
                                {
                                    "id": row["id"],
                                    "source": source,
                                    "reasons": reasons,
                                    "image": row["image"],
                                    "paired_hash": pair,
                                    "matching_eval_hashes": sorted(set(near.matches(pair))),
                                }
                            )
                            continue
                    output.write(line)
                    retained_counts[source] += 1
                else:
                    previous_chest_ids.add(row["id"])
        logging.info("%s", "Screening and extracting positive ChestX-Det training images")
        columns = ["image_id", "image", "width", "height"] + [f"{concept}_mask" for concept in CHESTX_CLASSES]
        for path in train_paths:
            for raw in v7.parquet_rows(path, columns):
                image_id = raw["image_id"]
                nih_id = chest_to_nih.get(image_id)
                row = {
                    "id": f"chestx_det_{image_id}",
                    "image": f"images/chestx_det/{image_id}.jpg",
                    "modality": "cxr",
                    "source": "chestx_det",
                    "pos_masks": {},
                    "neg_concepts": [],
                    "image_id": image_id,
                    "patient_id": patient(nih_id) if nih_id else None,
                    "pos_spatial_meta": {},
                }
                no_masks = not any(raw[f"{concept}_mask"] for concept in CHESTX_CLASSES)
                no_annotated_masks += no_masks
                with Image.open(BytesIO(raw["image"]["bytes"])) as original:
                    orientation = original.getexif().get(274, 1)
                    rgb = ImageOps.exif_transpose(original).convert("RGB")
                raw_pair = train_hashes[image_id]
                raw_dhash = v7.legacy_dhash(rgb)
                target = masks_dir / row["image"]
                jpeg_bytes = None
                if target.is_symlink() and orientation != 1:
                    raise ValueError(f"Legacy JPEG has unverifiable mask orientation: {target}")
                if target.is_symlink():
                    jpeg = Image.open(target)
                else:
                    resized = rgb.copy()
                    resized.thumbnail((768, 768), Image.Resampling.LANCZOS)
                    encoded = BytesIO()
                    resized.save(encoded, format="JPEG", quality=92, optimize=True)
                    jpeg_bytes = encoded.getvalue()
                    jpeg = Image.open(BytesIO(jpeg_bytes))
                with jpeg:
                    reasons = screen(row, jpeg, (raw_pair,), raw_dhash)
                    # Compare to the ChestX-Det test specifically as well as the full index.
                    if v7.identities(row, chest_to_nih)[0] & (test_hashes.keys() | chest_test_native_ids):
                        test_rejections["image_id"] += 1
                    if row["patient_id"] in chest_test_patients:
                        test_rejections["patient_id"] += 1
                    if any(
                        next(test_near.matches(pair), None) is not None for pair in (raw_pair, v7.fingerprint(jpeg))
                    ):
                        test_rejections["paired_hash"] += 1
                if nih_id is None:
                    reasons.append("missing_nih14_alias")
                elif nih_id not in nih_ids:
                    # Restrict the retained cohort to patients covered by the complete NIH train scan.
                    reasons.append("alias_outside_scanned_nih14_train")
                if no_masks:
                    reasons.append("no_annotated_mask")
                else:
                    row["pos_masks"] = sparse_masks(raw, orientation)
                    if not row["pos_masks"]:
                        reasons.append("no_mask_after_v6_coverage_threshold")
                if reasons:
                    drop_primary[reasons[0]] += 1
                    drop_all.update(reasons)
                    continue
                row["neg_concepts"] = [c for c in CHESTX_CLASSES if c not in row["pos_masks"]]
                row["pos_spatial_meta"] = v7.seg_metadata(row)
                if jpeg_bytes is not None:
                    target.write_bytes(jpeg_bytes)
                raw_dhashes[image_id] = raw_dhash
                v7.write_row(output, row)
                retained_counts[row["source"]] += 1
                masks_by_class.update(row["pos_masks"].keys())
                if row["id"] not in previous_chest_ids:
                    new_ids.add(row["id"])

    if sum(old_counts.values()) - old_counts["chestx_det"] != 8389:
        raise ValueError(f"Unexpected inherited row counts: {old_counts}")
    if sum(drop_primary.values()) + retained_counts["chestx_det"] != len(train_hashes):
        raise ValueError("ChestX-Det input, output and exclusion counts disagree")

    logging.info("%s", "Re-reading the staged manifest and screening the published JPEG bytes")
    verification = Counter(
        dict.fromkeys(("image_id", "patient_id", "exact_paired_hash", "near_paired_hash", "legacy_dhash"), 0)
    )
    chest_test_overlap = Counter(dict.fromkeys(("image_id", "patient_id", "paired_hash"), 0))
    without_patient = Counter()
    legacy_matches = defaultdict(list)
    checked_ids = set()
    legacy_matched_counts = Counter()
    for row in v7.rows(manifest):
        target = masks_dir / row["image"]
        if Path(row["image"]).is_absolute() or not target.is_file():
            raise ValueError(f"Invalid relative image path: {target}")
        if row["id"] in checked_ids:
            raise ValueError(f"Duplicate manifest ID: {row['id']}")
        checked_ids.add(row["id"])
        alias_ids, alias_patients = v7.identities(row, chest_to_nih)
        if not alias_patients:
            without_patient[row["source"]] += 1
        is_chest = row["source"] == "chestx_det"
        with Image.open(target) as image:
            if is_chest:
                if set(row) != SCHEMA or not row["pos_masks"] or not row["patient_id"]:
                    raise ValueError(f"Invalid ChestX-Det schema: {row['id']}")
                if image.format != "JPEG" or image.mode != "RGB" or max(image.size) > 768:
                    raise ValueError(f"Invalid ChestX-Det JPEG: {target}")
                raw_pair = train_hashes[row["image_id"]]
                verification.update(screen(row, image, (raw_pair,), raw_dhashes[row["image_id"]]))
                chest_test_overlap["image_id"] += bool(alias_ids & (test_hashes.keys() | chest_test_native_ids))
                chest_test_overlap["patient_id"] += bool(alias_patients & chest_test_patients)
                chest_test_overlap["paired_hash"] += any(
                    next(test_near.matches(pair), None) is not None for pair in (raw_pair, v7.fingerprint(image))
                )
            else:
                reasons = screen(row, image)
                verification.update(reasons)
                if reasons:
                    legacy_matched_counts[row["source"]] += 1
                    if len(legacy_matches[row["source"]]) < 8:
                        legacy_matches[row["source"]].append((row["id"], reasons))
    if any(verification.values()) or any(chest_test_overlap.values()):
        raise ValueError(
            f"Evaluation overlap: {verification}, ChestX-Det test: {chest_test_overlap}; "
            f"inherited matches: {dict(legacy_matched_counts)} {dict(legacy_matches)}"
        )

    chest_files = list((masks_dir / "images" / "chestx_det").iterdir())
    jpeg_files = [path for path in chest_files if not path.is_symlink()]
    owned_files = [*jpeg_files, manifest]
    disk = {
        "new_jpegs": len(jpeg_files),
        "legacy_jpeg_symlinks": sum(p.is_symlink() for p in chest_files),
        "source_directory_symlinks": sum(p.is_symlink() for p in (masks_dir / "images").iterdir()),
        "new_jpeg_bytes": sum(p.stat().st_size for p in jpeg_files),
        "manifest_bytes": manifest.stat().st_size,
        "allocated_bytes_excluding_existing_symlink_targets": sum(p.stat().st_blocks * 512 for p in owned_files),
    }
    if disk["allocated_bytes_excluding_existing_symlink_targets"] >= 250_000_000:
        raise ValueError(f"Exceeded the 250 MB disk budget: {disk}")

    audit.update(
        {
            "rows_total": sum(retained_counts.values()),
            "rows_by_source": retained_counts,
            "v7_rows_by_source": old_counts,
            "v7_non_chestx_det_rows_copied_byte_for_byte": sum(retained_counts.values())
            - retained_counts["chestx_det"],
            "v7_non_chestx_det_exclusions_by_source_and_reason": legacy_dropped,
            "v7_non_chestx_det_excluded_rows": legacy_dropped_rows,
            "v7_non_chestx_det_exclusion_policy": "Evaluation overlap checks take precedence over inheritance.",
            "chestx_det_train_parquet_rows": len(train_hashes),
            "chestx_det_original_train_annotations": len(train_hashes) - no_annotated_masks,
            "chestx_det_dropped_rows": sum(drop_primary.values()),
            "chestx_det_drop_primary_reason": drop_primary,
            "chestx_det_drop_reasons_nonexclusive": drop_all,
            "chestx_det_positive_masks_by_class": masks_by_class,
            "chestx_det_rows_new_to_v7": len(new_ids),
            "chestx_det_patient_linkage": linkage
            | {
                "alias_file": str(mapping_path),
                "distinct_test_patients_blocked": len(chest_test_patients),
                "test_nih_image_aliases_blocked": len(chest_test_native_ids),
                "train_candidates_matching_test": test_rejections,
            },
            "chestx_det_test_retained_overlaps": chest_test_overlap,
            "rad_mmvp_manifests": mmvp,
            "rad_mmvp_unique_images_fingerprinted": mmvp_images,
            "final_blocked_image_aliases": len(ids),
            "final_blocked_patient_ids": len(patients),
            "final_unique_eval_image_fingerprints": len(hashes),
            "retained_evaluation_overlaps": verification,
            "zero_leaked_ids": verification["image_id"] == 0,
            "zero_leaked_patients": verification["patient_id"] == 0,
            "zero_leaked_hashes": not any(
                verification[key] for key in ("exact_paired_hash", "near_paired_hash", "legacy_dhash")
            ),
            "legacy_retained_without_patient_id_or_derivable_alias": without_patient,
            "all_manifest_paths_verified": len(checked_ids),
            "near_hash_thresholds": {"phash_hamming_max": 3, "dhash_hamming_max": 5},
            "mask_policy": "v6 BOX downsampling with >=5% patch coverage; v7 spatial metadata helpers.",
            "patient_scope": (
                "Available evaluation patient IDs and aliases. Each retained ChestX-Det row "
                "has an NIH14 train alias. All cached NIH14 train images were checked against "
                "all 553 ChestX-Det test images; unresolved test aliases have pixel coverage "
                "but no independent patient ID. Inherited rows have v7 metadata coverage."
            ),
            "nih14_bbox": check_bbox(offline),
            "manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
            "disk_usage": disk,
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        }
    )
    return audit, new_ids


def publish(stage):
    """Populate images before publishing the verified manifest."""
    source = stage / "masks"
    target = OUT / "masks"
    if not target.exists():
        source.rename(target)
        return
    images = target / "images"
    chest_dir = images / "chestx_det"
    chest_dir.mkdir(parents=True, exist_ok=True)
    for entry in (source / "images").iterdir():
        if entry.is_symlink():
            v7.link(entry.readlink(), images / entry.name)
    for entry in (source / "images/chestx_det").iterdir():
        dest = chest_dir / entry.name
        if entry.is_symlink():
            v7.link(entry.readlink(), dest)
        else:
            entry.replace(dest)
    (source / MANIFEST).replace(target / MANIFEST)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12, help="CPU workers for NIH14 fingerprinting")
    parser.add_argument("--offline", action="store_true", help="Skip the optional NIH14 CSV probe")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".seg-v10-", dir=OUT) as temp:
        stage = Path(temp)
        audit, new_ids = build(stage, args.workers, args.offline)
        logging.info(
            "%s", f"Verified {audit['rows_by_source']['chestx_det']:,} ChestX-Det rows ({len(new_ids):,} new to v7)"
        )
        audit["smoke_test"] = smoke_test(stage / "masks" / MANIFEST, new_ids)
        with (stage / REPORT).open("w", encoding="utf-8") as report:
            json.dump(audit, report, ensure_ascii=False, indent=2, sort_keys=True)
            report.write("\n")
        publish(stage)
        (stage / REPORT).replace(OUT / REPORT)
    logging.info("%s", f"Wrote {audit['rows_total']:,} rows to {OUT / 'masks' / MANIFEST}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
