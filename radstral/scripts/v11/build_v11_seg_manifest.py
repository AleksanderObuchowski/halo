#!/usr/bin/env python3
"""Build and audit the CPU-only Radstral v11 segmentation manifest."""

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
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO, StringIO
from math import ceil, floor, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage
from scripts.v10 import build_v10_seg_manifest as v10

from halo.trainers.multimodal_embedding.spatial_datasets import SpatialMaskGridDataset

v7 = v10.v7
OUT = v7.HOME / "radstral_v11"
MANIFEST = "seg_v11_train.jsonl"
REPORT = "audit_v11_seg_manifest.json"
NIH_CARD = "https://huggingface.co/datasets/timm/nih-chest-xray-14"
BBOX_CONCEPTS = {
    "Atelectasis": "atelectasis",
    "Cardiomegaly": "cardiomegaly",
    "Effusion": "effusion",
    "Infiltrate": "infiltration",
    "Mass": "mass",
    "Nodule": "nodule",
    "Pneumonia": "pneumonia",
    "Pneumothorax": "pneumothorax",
}


def index_evaluation(workers, previous):
    snapshot = sorted((v10.CACHE / "datasets--MedOtter--ChestX-Det/snapshots").iterdir())[0] / "data"
    mapping_path = v10.CACHE / "chestx-det-nih-train-map.json"
    mapping = json.loads(mapping_path.read_text())
    train_map = {key[6:]: value for key, value in mapping.items() if key.startswith("train_")}
    test_map = {key[5:]: value for key, value in mapping.items() if key.startswith("test_")}
    with ProcessPoolExecutor(max_workers=1) as pool:
        evaluation = pool.submit(v7.evaluation_index)
        train_hashes = v10.chest_fingerprints(sorted(snapshot.glob("train-*.parquet")))
        test_hashes = v10.chest_fingerprints(sorted(snapshot.glob("test-*.parquet")))
        if (len(train_hashes), len(test_hashes)) != (3025, 553):
            raise ValueError("Unexpected ChestX-Det train or test size")
        if train_hashes.keys() & test_hashes.keys():
            raise ValueError("ChestX-Det train and test image IDs overlap")
        if train_map.keys() - train_hashes.keys() or test_map.keys() - test_hashes.keys():
            raise ValueError("ChestX-Det alias file lists IDs absent from their respective split")
        chest_to_nih, test_aliases, nih_ids, linkage = v10.resolve_chest_aliases(
            train_hashes, test_hashes, train_map, test_map, workers
        )
        ids, patients, hashes, dhashes, provenance, _, _, _, _, audit = evaluation.result()

    if audit["unavailable_eval_image_paths"]:
        raise ValueError(f"Missing evaluation images: {audit['unavailable_eval_image_examples']}")
    if any(
        audit["evaluation_manifests"].get(path, 0) < count for path, count in previous["evaluation_manifests"].items()
    ):
        raise ValueError("Evaluation manifests lost coverage compared with v10")
    test_native_ids = set().union(*test_aliases.values())
    ids.update(test_native_ids)
    patients.update(v10.patient(value) for value in test_native_ids)
    for row in v7.rows(v7.V6 / v7.MASKS / "seg_v6_loc_dev.jsonl"):
        row_ids, row_patients = v7.identities(row, chest_to_nih)
        ids.update(row_ids)
        patients.update(row_patients)
    mmvp, mmvp_images = v10.index_mmvp(ids, patients, hashes, dhashes, chest_to_nih)
    counts = {
        "final_blocked_image_aliases": len(ids),
        "final_blocked_patient_ids": len(patients),
        "final_unique_eval_image_fingerprints": len(hashes),
    }
    if any(count < previous[key] for key, count in counts.items()):
        raise ValueError(f"Rebuilt v10 evaluation index lost coverage: {counts}")

    montgomery = v7.EVAL / "montgomery"
    eval_paths = {Path(row["image_path"]).resolve() for row in v7.rows(montgomery / "eval.jsonl")}
    cxr_paths = {path.resolve() for path in (montgomery / "CXR_png").glob("MCUCXR_*.png")}
    if len(cxr_paths) != 138 or not eval_paths <= cxr_paths:
        raise ValueError("Expected the complete Montgomery CXR collection and all eval images")
    montgomery_hashes = set()
    for path in sorted(cxr_paths):
        row_ids, row_patients = v7.identities({"image": str(path)}, chest_to_nih)
        ids.update(row_ids)
        patients.update(row_patients)
        with Image.open(path) as image:
            montgomery_hashes.add(v7.fingerprint(image))
            dhashes.add(v7.legacy_dhash(image))
    added = len(montgomery_hashes - hashes)
    hashes.update(montgomery_hashes)
    near = v10.NearHashes(hashes)

    def screen(row, image, extra_hashes=(), extra_dhash=None):
        return v10.overlap(
            row, ids, patients, chest_to_nih, image, hashes, near, dhashes, provenance, extra_hashes, extra_dhash
        )

    audit.update(
        {
            "rebuilt_v10_coverage_before_explicit_montgomery": counts,
            "final_blocked_image_aliases": len(ids),
            "final_blocked_patient_ids": len(patients),
            "final_unique_eval_image_fingerprints": len(hashes),
            "final_legacy_dhashes": len(dhashes),
            "near_hash_thresholds": {"phash_hamming_max": 3, "dhash_hamming_max": 5},
            "chestx_det_patient_linkage": linkage | {"alias_file": str(mapping_path)},
            "rad_mmvp_manifests": mmvp,
            "rad_mmvp_unique_images_fingerprinted": mmvp_images,
            "montgomery": {
                "eval_manifest": str(montgomery / "eval.jsonl"),
                "image_directory": str(montgomery / "CXR_png"),
                "eval_images": len(eval_paths),
                "collection_images_fingerprinted": len(cxr_paths),
                "additional_unique_fingerprints": added,
            },
            "patient_scope": previous["patient_scope"],
        }
    )
    return screen, train_hashes, nih_ids, audit


def bbox_annotations(previous):
    with urlopen(v10.BBOX_URL, timeout=12) as response:
        payload = response.read(500_001)
    digest = sha256(payload).hexdigest()
    if digest != previous["nih14_bbox"]["csv_sha256"]:
        raise ValueError(f"NIH14 bbox CSV differs from audited version: {digest}")
    header, *records = csv.reader(StringIO(payload.decode("utf-8-sig")))
    if header[:2] != ["Image Index", "Finding Label"]:
        raise ValueError("Unexpected NIH14 bbox header")
    annotations = defaultdict(list)
    for filename, label, x, y, w, h, *_ in records:
        image_id = Path(filename).stem
        coords = tuple(map(float, (x, y, w, h)))
        if not v10.NIH_IMAGE.fullmatch(image_id) or not all(map(isfinite, coords)):
            raise ValueError(f"Invalid NIH14 annotation: {filename}")
        annotations[image_id].append((BBOX_CONCEPTS[label], coords))
    return annotations, digest, len(records)


def bbox_masks(image_id, annotations, size):
    width, height = size
    masks = {}
    for concept, (x, y, w, h) in annotations:
        if w <= 0 or h <= 0:
            raise ValueError(f"Degenerate NIH14 bounding box: {image_id}")
        x0, x1 = max(0, floor(x)), min(width, ceil(x + w))
        y0, y1 = max(0, floor(y)), min(height, ceil(y + h))
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"NIH14 bounding box outside image: {image_id}")
        if concept not in masks:
            masks[concept] = np.zeros((height, width), dtype=np.uint8)
        masks[concept][y0:y1, x0:x1] = 1
    return {concept: sparse for concept, mask in masks.items() if (sparse := v10.mask_to_sparse_20x20(mask))}


def stage_candidate(row, image, masks_dir, screen, raw_checks, rejections):
    raw = v7.fingerprint(image), v7.legacy_dhash(image)
    resized = image.convert("RGB")
    resized.thumbnail((560, 560), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    resized.save(buffer, format="JPEG", quality=90, optimize=True)
    with Image.open(BytesIO(buffer.getvalue())) as jpeg:
        reasons = screen(row, jpeg, (raw[0],), raw[1])
    if reasons:
        rejections.update(reasons)
        return False

    row["pos_spatial_meta"] = v7.seg_metadata(row)
    path = masks_dir / row["image"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buffer.getvalue())
    raw_checks[row["id"]] = raw
    return True


def add_nih14(output, masks_dir, screen, all_train_ids, previous, raw_checks):
    annotations, digest, count = bbox_annotations(previous)
    eligible = annotations.keys() & all_train_ids
    paths = sorted(v10.CACHE.glob("datasets--timm--nih-chest-xray-14/snapshots/*/data/train-*.parquet"))
    found, added, rejections = set(), 0, Counter()
    for path in paths:
        shard_ids = {row["image_id"] for row in v7.parquet_rows(path, ["image_id"])}
        candidates = eligible & shard_ids
        if not candidates:
            continue
        for record in v7.parquet_rows(path, ["image_id", "image"]):
            image_id = record["image_id"]
            if image_id not in candidates:
                continue
            found.add(image_id)
            with Image.open(BytesIO(record["image"]["bytes"])) as raw:
                if raw.size != (1024, 1024) or raw.getexif().get(274, 1) != 1:
                    raise ValueError(f"Unverified NIH14 bounding-box coordinates: {image_id}")
                image = ImageOps.exif_transpose(raw).convert("RGB")
            masks = bbox_masks(image_id, annotations[image_id], image.size)
            if not masks:
                rejections["no_mask_after_coverage_threshold"] += 1
                continue
            row = {
                "id": f"nih14_bbox:{image_id}",
                "image": f"images/nih14_bbox/{image_id}.jpg",
                "modality": "cxr",
                "source": "nih14_bbox",
                "image_id": image_id,
                "patient_id": v10.patient(image_id),
                "pos_masks": masks,
                # The box annotations provide positives without exhaustive negative labels.
                "neg_concepts": [],
            }
            if stage_candidate(row, image, masks_dir, screen, raw_checks, rejections):
                v7.write_row(output, row)
                added += 1
    if found != eligible:
        raise ValueError("NIH14 bbox candidate enumeration disagrees with full NIH14 scan")
    return {
        "status": "no_matching_official_nih14_train_images" if not found else "screened",
        "url": v10.BBOX_URL,
        "dataset_card": NIH_CARD,
        "csv_sha256": digest,
        "csv_annotation_rows": count,
        "csv_unique_images": len(annotations),
        "cached_train_shards": len(paths),
        "cached_train_ids": len(all_train_ids),
        "matching_cached_train_images": len(found),
        "rows_added": added,
        "rejected_rows": len(found) - added,
        "rejection_reasons_nonexclusive": rejections,
        "concept_map": BBOX_CONCEPTS,
    }


SHENZHEN_ROOT = "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Shenzhen-Hospital-CXR-Set"
SHENZHEN_MASKS = "https://www.kaggle.com/api/v1/datasets/download/yoctoman/shcxr-lung-mask"


def fetch(url, limit, timeout=12):
    with urlopen(url, timeout=timeout) as response:
        payload = response.read(limit + 1)
    if len(payload) > limit:
        raise ValueError(f"Oversize response: {url}")
    return payload


def split_lungs(mask):
    """Use the two complete components of the manual mask, if separable."""
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    if count != 2:
        return None
    # Label traversal order is unrelated to laterality.
    centers = sorted((x, index) for index, (_, x) in enumerate(ndimage.center_of_mass(mask, labels, [1, 2]), 1))
    (right_x, right_id), (left_x, left_id) = centers
    width = mask.shape[1]
    if not right_x < 0.45 * width or not left_x > 0.55 * width:
        return None
    areas = np.bincount(labels.ravel())[1:]
    if min(areas) < 0.05 * mask.size:
        return None
    masks = {
        "right_lung": v10.mask_to_sparse_20x20(labels == right_id),
        "left_lung": v10.mask_to_sparse_20x20(labels == left_id),
        "lung_parenchyma": v10.mask_to_sparse_20x20(mask),
    }
    return masks if all(masks.values()) else None


def add_shenzhen(output, masks_dir, screen, raw_checks, workers):
    report = {
        "source": "shenzhen_lungs",
        "rows_added": 0,
        "image_source": SHENZHEN_ROOT + "/index.html",
        "image_terms": SHENZHEN_ROOT + "/NLM-ChinaCXRSet-ReadMe.docx",
        "mask_source": "https://www.kaggle.com/datasets/yoctoman/shcxr-lung-mask",
        "mask_download": SHENZHEN_MASKS,
        "mask_license": "CC BY-NC-SA 4.0",
        "use": "Local noncommercial research. NLM asks that images stay within the research group.",
        "mask_attribution": "Stirenko et al., doi:10.1109/ELNANO.2018.8477564",
        "orientation": "Frontal CXR. R and L markers verified on CHNCXR_0662_1 and CHNCXR_0001_0.",
        "mask_policy": "Two separable manual mask components ordered by viewer-horizontal centroid.",
        "jsrt_alternative": {
            "source": "https://zenodo.org/records/7056076",
            "status": "excluded",
            "reason": "Released preview JPEGs have ground-truth outlines drawn on the radiograph.",
        },
    }
    try:
        payload = fetch(SHENZHEN_MASKS, 32_000_000)
        archive = ZipFile(BytesIO(payload))
    except (OSError, ValueError, BadZipFile) as exc:
        return report | {"status": "skipped_public_mask_download_failed", "detail": str(exc)}
    with archive:
        members = {
            match[1]: name
            for name in archive.namelist()
            if (match := re.fullmatch(r"mask/(CHNCXR_\d{4}_[01])_mask\.png", name))
        }
        report.update({"mask_archive_sha256": sha256(payload).hexdigest(), "unique_masks_in_archive": len(members)})
        if len(members) != 566:
            return report | {"status": "skipped_unexpected_mask_archive_inventory"}

        def process(item):
            image_id, name = item
            url = f"{SHENZHEN_ROOT}/CXR_png/{image_id}.png"
            for attempt in range(2):
                try:
                    image_bytes = fetch(url, 20_000_000)
                    break
                except (OSError, ValueError) as exc:
                    if attempt:
                        return image_id, ["download_failed"], str(exc)
            with Image.open(BytesIO(image_bytes)) as image, Image.open(BytesIO(archive.read(name))) as mask:
                if mask.size != image.size or image.getexif().get(274, 1) != 1:
                    return image_id, ["unverified_image_mask_alignment"], None
                pixels = np.asarray(mask.convert("L"))
                if not np.all((pixels == 0) | (pixels == 255)):
                    return image_id, ["nonbinary_manual_mask"], None
                masks = split_lungs(pixels > 0)
                if masks is None:
                    return image_id, ["inseparable_lung_mask"], None
                row = {
                    "id": f"shenzhen_lungs:{image_id.lower()}",
                    "image": f"images/cxr_lungs/{image_id}.jpg",
                    "modality": "cxr",
                    "source": "shenzhen_lungs",
                    "image_id": image_id,
                    "patient_id": image_id.rsplit("_", 1)[0],
                    "pos_masks": masks,
                    "neg_concepts": [],
                }
                reasons = Counter()
                if not stage_candidate(row, image, masks_dir, screen, raw_checks, reasons):
                    return image_id, list(reasons), None
                return row, [], None

        rejected = {}
        rejections = Counter()
        with ThreadPoolExecutor(max_workers=min(workers, 16)) as pool:
            for candidate, reasons, detail in pool.map(process, sorted(members.items())):
                if reasons:
                    rejected[candidate] = {"reasons": reasons}
                    if detail:
                        rejected[candidate]["detail"] = detail
                    rejections.update(reasons)
                else:
                    v7.write_row(output, candidate)
                    report["rows_added"] += 1
        report.update(
            {
                "status": "screened" if report["rows_added"] else "skipped_no_eligible_images",
                "rejected_rows": rejected,
                "rejection_reasons_nonexclusive": rejections,
            }
        )
    return report


def retained_chest_dhashes(rows):
    wanted = {row["image_id"] for row in rows if row["source"] == "chestx_det"}
    snapshot = sorted((v10.CACHE / "datasets--MedOtter--ChestX-Det/snapshots").iterdir())[0] / "data"
    dhashes = {}
    for path in sorted(snapshot.glob("train-*.parquet")):
        for record in v7.parquet_rows(path, ["image_id", "image"]):
            if record["image_id"] in wanted:
                with Image.open(BytesIO(record["image"]["bytes"])) as raw:
                    image = ImageOps.exif_transpose(raw).convert("RGB")
                dhashes[record["image_id"]] = v7.legacy_dhash(image)
    if dhashes.keys() != wanted:
        raise ValueError("Missing original ChestX-Det pixels for retained v10 rows")
    return dhashes


def smoke_test(manifest):
    dataset = SpatialMaskGridDataset(manifest, augment=False)
    groups = defaultdict(list)
    for index, row in enumerate(dataset.rows):
        groups[row["source"]].append(index)
    rng = random.Random(2027)
    sampled = [
        i
        for source, indices in sorted(groups.items())
        for i in rng.sample(indices, min(len(indices), 20 if source == "shenzhen_lungs" else 3))
    ]
    chosen = set(sampled)
    sampled.extend(rng.sample([i for i in range(len(dataset)) if i not in chosen], 50 - len(sampled)))
    for i in sampled:
        row, item = dataset.rows[i], dataset[i]
        if item["image"].mode != "RGB" or item["image"].size != (560, 560):
            raise ValueError(f"Unexpected image output for {row['id']}")
        if item["pos_spatial_meta"] != v7.seg_metadata(row):
            raise ValueError(f"Invalid spatial metadata for {row['id']}")
        if item["pos_masks"].keys() != row["pos_masks"].keys():
            raise ValueError(f"Incorrect mask concepts for {row['id']}")
        for mask in item["pos_masks"].values():
            if mask.shape != (20, 20) or not np.isfinite(mask).all() or not (0 < mask.max() <= 1):
                raise ValueError(f"Invalid mask output for {row['id']}")
    return {
        "samples_loaded": len(sampled),
        "image_size": 560,
        "grid_size": 20,
        "augment": False,
        "dataset": type(dataset).__name__,
        "samples_by_source": Counter(dataset.rows[i]["source"] for i in sampled),
    }


def build(stage, workers):
    v7.PL_FINDINGS.update({"pneumonia": "zapalenie płuc", "left_lung": "lewe płuco", "right_lung": "prawe płuco"})
    previous = json.loads((v10.OUT / v10.REPORT).read_text())
    legacy = v10.OUT / "masks" / v10.MANIFEST
    payload = legacy.read_bytes()
    if sha256(payload).hexdigest() != previous["manifest_sha256"]:
        raise ValueError("Inherited manifest does not match the v10 audit")
    rows = list(v7.rows(legacy))
    if len(rows) != 8839:
        raise ValueError("Expected 8,839 audited v10 rows")
    umie = [row for row in rows if row["source"] == "umie_lungs"]
    if len(umie) != 267 or any(
        row["modality"] != "ct" or set(row["pos_masks"]) != {"lung_parenchyma"} for row in umie
    ):
        raise ValueError("Unexpected UMIE lung modality or label set")
    for row in umie:
        v7.spatial(row["pos_masks"]["lung_parenchyma"])

    logging.info("%s", "Rebuilding the v10 evaluation blocklist and explicitly adding Montgomery")
    screen, train_hashes, nih_ids, audit = index_evaluation(workers, previous)
    logging.info("%s", f"Evaluation index ready with {audit['final_unique_eval_image_fingerprints']:,} fingerprints")
    masks_dir = stage / "masks"
    images_dir = masks_dir / "images"
    images_dir.mkdir(parents=True)
    for directory in sorted((legacy.parent / "images").iterdir()):
        if directory.is_dir():
            (images_dir / directory.name).symlink_to(directory.resolve(), target_is_directory=True)
    manifest = masks_dir / MANIFEST
    raw_checks = {}
    with manifest.open("wb") as stream:
        stream.write(payload)
        if not payload.endswith(b"\n"):
            stream.write(b"\n")
    with manifest.open("a", encoding="utf-8") as output:
        audit["nih14_bbox"] = add_nih14(output, masks_dir, screen, nih_ids, previous, raw_checks)
        logging.info("%s", f"NIH14 bbox rows added: {audit['nih14_bbox']['rows_added']:,}")
        audit["cxr_lungs"] = add_shenzhen(output, masks_dir, screen, raw_checks, workers)
        logging.info("%s", f"Shenzhen lung rows added: {audit['cxr_lungs']['rows_added']:,}")

    chest_dhashes = retained_chest_dhashes(rows)
    counts, concepts = Counter(), Counter()
    by_source = defaultdict(Counter)
    verification = Counter(
        dict.fromkeys(("image_id", "patient_id", "exact_paired_hash", "near_paired_hash", "legacy_dhash"), 0)
    )
    seen = set()
    for row in v7.rows(manifest):
        relative = Path(row["image"])
        path = masks_dir / relative
        if relative.is_absolute() or ".." in relative.parts or row["id"] in seen:
            raise ValueError(f"Invalid manifest path or duplicate row: {row['id']}")
        seen.add(row["id"])
        source = row["source"]
        counts[source] += 1
        concepts.update(row["pos_masks"].keys())
        by_source[source].update(row["pos_masks"].keys())
        raw = raw_checks.get(row["id"])
        if source == "chestx_det":
            raw = train_hashes[row["image_id"]], chest_dhashes[row["image_id"]]
        with Image.open(path) as image:
            if row["id"] in raw_checks:
                if image.format != "JPEG" or max(image.size) > 560 or image.mode != "RGB":
                    raise ValueError(f"Invalid new JPEG: {path}")
                if set(row) != v10.SCHEMA or row["pos_spatial_meta"] != v7.seg_metadata(row):
                    raise ValueError(f"Invalid new row metadata: {row['id']}")
            raw_hashes, raw_dhash = ((raw[0],), raw[1]) if raw else ((), None)
            reasons = screen(row, image, raw_hashes, raw_dhash)
            if reasons:
                raise ValueError(f"Evaluation overlap after staging {row['id']}: {reasons}")

    if len(seen) != len(rows) + len(raw_checks):
        raise ValueError("Inherited and added row counts do not match manifest")
    audit.update(
        {
            "rows_total": len(seen),
            "inherited_rows": len(rows),
            "rows_by_source": counts,
            "masks_by_concept": concepts,
            "masks_by_source_and_concept": by_source,
            "umie_lungs": {
                "status": "axial_ct_union_preserved",
                "rows": len(umie),
                "verified_sparse_union_masks": len(umie),
                "visually_checked_axial_ct_ids": [umie[i]["id"] for i in (0, 133, 266)],
            },
            "retained_evaluation_overlaps": verification,
            "zero_leaked_hashes": True,
            "zero_leaked_ids": True,
            "zero_leaked_patients": True,
            "all_manifest_paths_verified": len(seen),
            "v10_manifest_sha256": previous["manifest_sha256"],
            "manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
            "new_jpeg_bytes": sum(
                (masks_dir / row["image"]).stat().st_size for row in v7.rows(manifest) if row["id"] in raw_checks
            ),
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        }
    )
    audit["smoke_test"] = smoke_test(manifest)
    return audit


def publish(stage):
    source = stage / "masks"
    target = OUT / "masks"
    if not target.exists():
        source.rename(target)
    else:
        images = target / "images"
        images.mkdir(parents=True, exist_ok=True)
        for directory in (source / "images").iterdir():
            destination = images / directory.name
            if directory.is_symlink():
                v7.link(directory.readlink(), destination)
            else:
                destination.mkdir(exist_ok=True)
                for image in directory.iterdir():
                    image.replace(destination / image.name)
        (source / MANIFEST).replace(target / MANIFEST)
    (stage / REPORT).replace(OUT / REPORT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16, help="CPU and download worker limit")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".seg-v11-", dir=OUT) as temp:
        stage = Path(temp)
        audit = build(stage, args.workers)
        (stage / REPORT).write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
        publish(stage)
    logging.info("%s", f"Wrote {audit['rows_total']:,} rows to {OUT / 'masks' / MANIFEST}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
