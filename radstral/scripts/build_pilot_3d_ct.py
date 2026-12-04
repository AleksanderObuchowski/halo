#!/usr/bin/env python3
"""Build a patient-disjoint, 16-frame CT-RATE pilot from the official splits."""

import argparse
import csv
import json
import math
import os
import re
import shutil
import stat
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

# Keep downloads in their per-volume temporary directories, without an Xet cache.
os.environ["HF_HUB_DISABLE_XET"] = "1"

import cv2
import nibabel as nib
import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import GatedRepoError
from tqdm import tqdm

REPO = "ibrahimhamamci/CT-RATE"
REVISION = "7d13bc33e987314ed0fbf285ae324fbcab6c99b3"
OUTPUT = Path(__file__).resolve().parents[2] / "data" / "pilot_3d_ct"
SEED = 20261203
DISK_LIMIT = 15_000_000_000
SHAPE = (16, 3, 336, 336)
WINDOWS = (("lung", -1350, 150), ("mediastinum", -160, 240), ("bone", -500, 1300))
SPLITS = {"train": ("train", "train", 320, 1500, 2), "eval": ("valid", "validation", 120, 300, 1)}
VOLUME_NAME = re.compile(r"((train|valid)_\d+)_([a-z]+)_\d+\.nii\.gz")
EXCLUSION = re.compile(r"\b((?:train|valid)_\d+(?:_[a-z]+(?:_\d+)?)?)(?!\w)")


@dataclass(frozen=True)
class Volume:
    id: str
    patient_id: str
    path: str
    size: int
    findings: str
    impressions: str
    positives: tuple[bool, ...]
    slope: float
    intercept: float


def download(path, directory):
    return Path(hf_hub_download(REPO, path, repo_type="dataset", revision=REVISION, token=True, local_dir=directory))


def read_table(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path.name} is missing {required - set(reader.fieldnames or ())}")
        rows = {}
        for row in reader:
            name = Path(row["VolumeName"].strip()).name
            name = name if name.endswith(".nii.gz") else f"{name}.nii.gz"
            if name in rows:
                raise ValueError(f"{path.name} has duplicate VolumeName {name}")
            rows[name] = row
        return rows, tuple(field for field in reader.fieldnames if field != "VolumeName")


def load_candidates(api, split, csv_split, directory):
    metadata, _ = read_table(
        download(f"dataset/metadata/{csv_split}_metadata.csv", directory),
        {"VolumeName", "RescaleSlope", "RescaleIntercept"},
    )
    reports, _ = read_table(
        download(f"dataset/radiology_text_reports/{csv_split}_reports.csv", directory),
        {"VolumeName", "Findings_EN", "Impressions_EN"},
    )
    annotations, labels = read_table(
        download(f"dataset/multi_abnormality_labels/{split}_predicted_labels.csv", directory),
        {"VolumeName"},
    )
    if len(labels) != 18 or len(set(labels)) != 18:
        raise ValueError(f"Expected 18 unique CT-RATE labels for {split}, got {labels}")

    excluded_path = download(f"dataset/metadata/no_chest_{split}.txt", directory)
    excluded = set(EXCLUSION.findall(excluded_path.read_text(encoding="utf-8-sig")))
    if not excluded or any(not item.startswith(f"{split}_") for item in excluded):
        raise ValueError(f"Unexpected exclusion list format in {excluded_path.name}")

    # The official directories identify anonymized patients, then studies, then
    # reconstructions. The split prefix is part of the released patient ID.
    candidates = {}
    files = api.list_repo_tree(
        REPO, path_in_repo=f"dataset/{split}", recursive=True, repo_type="dataset", revision=REVISION, token=True
    )
    missing_report = {"", "nan", "none", "not given", "not given.", "n/a"}
    for entry in files:
        name = Path(entry.path).name
        match = VOLUME_NAME.fullmatch(name)
        if not match or match[2] != split:
            continue
        patient = match[1]
        study = f"{patient}_{match[3]}"
        volume_id = name.removesuffix(".nii.gz")
        if entry.path != f"dataset/{split}/{patient}/{study}/{name}":
            raise ValueError(f"Unexpected volume path {entry.path}")
        if excluded.intersection((patient, study, volume_id)):
            continue
        if name not in reports or name not in annotations or name not in metadata:
            continue
        report = reports[name]
        findings, impressions = (report[key].strip() for key in ("Findings_EN", "Impressions_EN"))
        if any(section.casefold() in missing_report for section in (findings, impressions)):
            continue
        row = metadata[name]
        try:
            slope, intercept = float(row["RescaleSlope"]), float(row["RescaleIntercept"])
            values = tuple(float(annotations[name][label]) for label in labels)
        except (ValueError, TypeError):
            continue
        if not (math.isfinite(slope) and slope > 0 and math.isfinite(intercept)):
            continue
        if not all(value in (0, 1) for value in values):
            continue
        candidate = Volume(
            volume_id,
            patient,
            entry.path,
            entry.size,
            findings,
            impressions,
            tuple(map(bool, values)),
            slope,
            intercept,
        )
        previous = candidates.get(patient)
        if previous is None or (candidate.size, candidate.id) < (previous.size, previous.id):
            candidates[patient] = candidate
    return sorted(candidates.values(), key=lambda volume: volume.id), labels


def stratify(candidates, count, rng, max_difference=1, pair_weight=0.0):
    """Approximate source prevalence while guaranteeing coverage of rare positives."""
    if len(candidates) < count:
        raise ValueError(f"Need {count} patients, found {len(candidates)}")
    candidates = [candidates[i] for i in rng.permutation(len(candidates))]
    labels = np.asarray([volume.positives for volume in candidates], dtype=np.float64)
    totals = labels.sum(axis=0)
    if np.any(totals == 0):
        raise ValueError("Eligible patients do not cover all CT-RATE abnormalities")
    targets = np.minimum(totals, np.maximum(2, np.rint(totals * count / len(candidates))))
    counts = np.zeros_like(targets)
    available = np.ones(len(candidates), dtype=bool)
    pair_support = np.zeros(len(candidates), dtype=np.int64)
    abnormal = labels.any(axis=1)
    selected = []
    for _ in range(count):
        weights = (targets - counts) / targets
        # Unrepresented labels take priority, with rarer labels weighted more.
        weights += (counts == 0) * (len(targets) + 1) / np.sqrt(targets)
        scores = np.einsum("ij,j->i", labels, weights)
        if pair_weight:
            scores += pair_weight * np.log1p(pair_support)
        scores[~available] = -np.inf
        index = int(scores.argmax())
        selected.append(candidates[index])
        available[index] = False
        counts += labels[index]
        if pair_weight:
            difference = np.count_nonzero(labels != labels[index], axis=1)
            matches = (difference >= 1) & (difference <= max_difference)
            pair_support += matches
            if max_difference == 1 and abnormal[index]:
                pair_support += matches & abnormal
    if np.any(counts == 0):
        raise ValueError("Stratified selection did not cover all 18 abnormalities")
    return sorted(selected, key=lambda volume: volume.id)


def label_names(labels, mask):
    return [label for label, active in zip(labels, mask, strict=True) if active]


def summary(positives):
    if not positives:
        return "No CT-RATE abnormalities identified."
    return f"Chest CT with {', '.join(label.lower() for label in positives)}."


def make_record(volume, labels, rng):
    positives = label_names(labels, volume.positives)
    negatives = [label for label in labels if label not in positives]
    if positives:
        flipped = positives[int(rng.integers(len(positives)))]
        remaining = [label for label in positives if label != flipped]
        hard_negative = f"No {flipped.lower()}."
        if remaining:
            hard_negative = f"{summary(remaining)} {hard_negative}"
    else:
        hard_negative = summary([negatives[int(rng.integers(len(negatives)))]])
    return {
        "id": volume.id,
        "patient_id": volume.patient_id,
        "volume_path": f"volumes/{volume.id}.npz",
        "modality": "3D chest CT",
        "text_long": f"Findings: {volume.findings}\nImpressions: {volume.impressions}",
        "text_short": summary(positives),
        "pos_labels": positives,
        "neg_labels": negatives,
        "known_ontology": "ct_rate_18",
        "hard_neg_text": hard_negative,
    }


class InsufficientPairsError(ValueError):
    pass


def make_pairs(records, labels, count, max_difference, rng):
    positives = [set(record["pos_labels"]) for record in records]
    candidates = []
    for first, second in combinations(range(len(records)), 2):
        a, b = positives[first], positives[second]
        if 1 <= len(a ^ b) <= max_difference:
            candidates.append((first, second))
    if len(candidates) < count:
        raise InsufficientPairsError(f"Need {count} eligible pairs, found {len(candidates)}")

    shuffled = [candidates[i] for i in rng.permutation(len(candidates))]
    if max_difference == 1:
        shuffled.sort(key=lambda pair: not (positives[pair[0]] and positives[pair[1]]))
    pairs = []
    for first, second in shuffled[:count]:
        if rng.integers(2):
            first, second = second, first
        a, b = records[first], records[second]
        added = positives[second] - positives[first]
        removed = positives[first] - positives[second]
        pairs.append(
            {
                "id": f"{a['id']}__{b['id']}",
                "volume_a_id": a["id"],
                "volume_b_id": b["id"],
                "volume_a_path": a["volume_path"],
                "volume_b_path": b["volume_path"],
                "added_labels": [label for label in labels if label in added],
                "removed_labels": [label for label in labels if label in removed],
                "num_differences": len(added) + len(removed),
            }
        )
    return pairs


def convert(path, slope, intercept):
    source = nib.load(path)
    if len(source.shape) != 3:
        raise ValueError(f"Expected a 3D NIfTI, got {source.shape}")
    proxy = source.dataobj
    header_scale = (proxy.slope, proxy.inter)
    csv_scale = (slope, intercept)
    if header_scale != (1.0, 0.0):
        # NiBabel already applies proxy scaling when reading the data.
        if csv_scale != (1.0, 0.0) and not np.allclose(header_scale, csv_scale):
            raise ValueError(f"Conflicting NIfTI and CSV scaling {header_scale} vs {csv_scale}")
        slope, intercept = 1.0, 0.0
    canonical = nib.as_closest_canonical(source)
    raw = np.asarray(canonical.dataobj)
    indices = np.rint(np.linspace(0.1, 0.9, SHAPE[0]) * (raw.shape[2] - 1)).astype(int)
    if len(np.unique(indices)) != SHAPE[0]:
        raise ValueError(f"Insufficient axial slices for {SHAPE[0]} distinct frames: {raw.shape}")
    frames = np.empty(SHAPE, dtype=np.uint8)
    for frame, z in enumerate(indices):
        # RAS patient x becomes image columns and anterior appears at the top.
        hu = raw[:, :, z].T[::-1].astype(np.float32) * slope + intercept
        if not np.isfinite(hu).all():
            raise ValueError(f"Nonfinite HU values in slice {z}")
        for channel, (_, low, high) in enumerate(WINDOWS):
            windowed = np.clip((hu - low) * (255.0 / (high - low)), 0, 255)
            resized = cv2.resize(windowed, SHAPE[2:][::-1], interpolation=cv2.INTER_AREA)
            frames[frame, channel] = np.rint(resized).astype(np.uint8)
    return frames


def verify_volume(path):
    with np.load(path, allow_pickle=False) as archive:
        frames = archive["frames"]
    if frames.shape != SHAPE or frames.dtype != np.uint8:
        raise ValueError(f"{path.name} has invalid shape or dtype: {frames.shape}, {frames.dtype}")
    histogram = np.stack([np.bincount(frames[:, i].ravel(), minlength=256) for i in range(3)])
    if np.any(np.count_nonzero(histogram, axis=1) < 2):
        raise ValueError(f"{path.name} contains a constant channel")
    return histogram


def process(volume, work, destination):
    with tempfile.TemporaryDirectory(prefix="scan-", dir=work) as directory:
        raw = download(volume.path, directory)
        frames = convert(raw, volume.slope, volume.intercept)
    # The raw download and its Hub bookkeeping are gone before compression.
    path = destination / f"{volume.id}.npz"
    np.savez_compressed(path, frames=frames)
    return verify_volume(path)


def pixel_stats(histogram):
    values = np.arange(256, dtype=np.float64)
    result = {}
    for (name, low, high), counts in zip(WINDOWS, histogram, strict=True):
        present = np.flatnonzero(counts)
        mean = float(counts @ values / counts.sum())
        std = float(np.sqrt(counts @ ((values - mean) ** 2) / counts.sum()))
        result[name] = {
            "hu_window": [low, high],
            "min": int(present[0]),
            "max": int(present[-1]),
            "mean": mean,
            "std": std,
        }
    return result


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def validate_budget(stage, volumes, workers):
    # Allow for ZIP overhead and rounded-up filesystem allocation per volume.
    archive_bound = len(volumes) * (math.prod(SHAPE) + 65536)
    active_raw = sum(sorted((volume.size for volume in volumes), reverse=True)[:workers])
    existing = sum(path.stat().st_blocks * 512 for path in stage.rglob("*") if stat.S_ISREG(path.stat().st_mode))
    bound = archive_bound + active_raw + existing + 16 * 1024**2
    if bound > DISK_LIMIT or bound > shutil.disk_usage(stage).free:
        raise ValueError(f"Insufficient disk budget for at most {bound:,} bytes")
    return bound


def build(output, workers):
    api = HfApi()
    api.auth_check(REPO, repo_type="dataset", token=True)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    rng = np.random.default_rng(SEED)
    with tempfile.TemporaryDirectory(prefix=".pilot-3d-ct-", dir=output.parent) as temp:
        stage = Path(temp)
        result = stage / "dataset"
        destination = result / "volumes"
        destination.mkdir(parents=True)
        cohorts, records_by_split, pairs_by_split = {}, {}, {}
        ontology = None
        for split, (source_split, csv_split, size, pair_count, max_diff) in SPLITS.items():
            candidates, labels = load_candidates(api, source_split, csv_split, stage / "metadata")
            if ontology is not None and set(ontology) != set(labels):
                raise ValueError("Train and evaluation label ontologies differ")
            ontology = labels if ontology is None else ontology
            for pair_weight in (0.0, 0.25, 1.0, 2.0):
                selected = stratify(candidates, size, rng, max_diff, pair_weight)
                records = [make_record(volume, labels, rng) for volume in selected]
                try:
                    pairs = make_pairs(records, ontology, pair_count, max_diff, rng)
                except InsufficientPairsError:
                    if pair_weight == 2.0:
                        raise
                else:
                    break
            if len({record["patient_id"] for record in records}) != size:
                raise ValueError(f"Patient duplication in {split}")
            cohorts[split] = selected
            records_by_split[split] = records
            pairs_by_split[split] = pairs
            tqdm.write(f"{split}: selected {size} of {len(candidates)} eligible patients")

        train_ids = {volume.patient_id for volume in cohorts["train"]}
        eval_ids = {volume.patient_id for volume in cohorts["eval"]}
        if train_ids & eval_ids:
            raise ValueError("CT-RATE patients overlap between train and eval")
        volumes = cohorts["train"] + cohorts["eval"]
        budget = validate_budget(stage, volumes, workers)
        histograms = {split: np.zeros((3, 256), dtype=np.int64) for split in cohorts}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {
                pool.submit(process, volume, stage, destination): (split, volume.id)
                for split, cohort in cohorts.items()
                for volume in cohort
            }
            try:
                for future in tqdm(as_completed(jobs), total=len(jobs), unit="scan"):
                    split, volume_id = jobs[future]
                    try:
                        histograms[split] += future.result()
                    except Exception as exc:
                        raise RuntimeError(f"Failed to process {volume_id}: {exc}") from exc
            finally:
                for future in jobs:
                    future.cancel()

        stats = {
            "source_dataset": REPO,
            "source_revision": REVISION,
            "seed": SEED,
            "patient_id_overlap": len(train_ids & eval_ids),
            "labels": list(ontology),
            "frame_shape": list(SHAPE),
            "dtype": "uint8",
            "peak_disk_bytes_bound": budget,
            "disk_limit_bytes": DISK_LIMIT,
            "archive_bytes": sum(path.stat().st_size for path in destination.iterdir()),
            "pixel_stats": pixel_stats(sum(histograms.values())),
            "splits": {},
        }
        for split, records in records_by_split.items():
            pairs = pairs_by_split[split]
            write_jsonl(result / f"{split}.jsonl", records)
            write_jsonl(result / f"{split}_delta_3d.jsonl", pairs)
            counts = Counter(label for record in records for label in record["pos_labels"])
            positives = {record["id"] for record in records if record["pos_labels"]}
            stats["splits"][split] = {
                "source_split": SPLITS[split][0],
                "volumes": len(records),
                "unique_patients": len({record["patient_id"] for record in records}),
                "positive_counts": {label: counts[label] for label in ontology},
                "zero_positive_volumes": len(records) - len(positives),
                "pairs": len(pairs),
                "pair_difference_counts": dict(sorted(Counter(pair["num_differences"] for pair in pairs).items())),
                "sick_vs_sick_pairs": sum(
                    pair["volume_a_id"] in positives and pair["volume_b_id"] in positives for pair in pairs
                ),
                "pixel_stats": pixel_stats(histograms[split]),
            }
        (result / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        result.rename(output)
    print(json.dumps(stats, indent=2))  # noqa: T201


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, choices=range(4, 7), default=4)
    args = parser.parse_args()
    try:
        build(args.output, args.workers)
    except GatedRepoError as exc:
        parser.exit(1, f"CT-RATE denied access for the configured Hugging Face token.\n{exc}\n")


if __name__ == "__main__":
    main()
