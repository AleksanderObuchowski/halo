#!/usr/bin/env python3
"""Build the full CPU-only CT-RATE 3D dataset into data/full_3d_ct.

Build order from a clean checkout (requires HF_TOKEN with ibrahimhamamci/CT-RATE access):
  1. python radstral/scripts/build_pilot_3d_ct.py
  2. python radstral/scripts/build_full_3d_ct.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_DISABLE_XET"] = "1"

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import build_pilot_3d_ct as pilot
import numpy as np
from huggingface_hub import HfApi, constants, get_token, hf_hub_download
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "data/pilot_3d_ct"
OUTPUT = ROOT / "data/full_3d_ct"


def _resolve_hf_token() -> str:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        token = get_token()
    if not token:
        raise RuntimeError(
            "HuggingFace token required to download gated CT-RATE. Set HF_TOKEN or run `hf auth login`."
        )
    return token.strip()


ARCHIVE_LIMIT = 10_000_000_000
STAGING_LIMIT = 20_000_000_000
TRAIN_COUNT = 2800
PAIR_COUNT = 15000
ABDOMEN = {
    "status": "skipped",
    "reason": "Neither Hugging Face repository exposes directly downloadable NIfTI volumes.",
    "YongchengYAO/TotalSegmentator-CT-Lite": {"image_zip_bytes": 22596940315},
    "AbdomenAtlas/AbdomenAtlas3.0Mini": {
        "image_tarballs": 40,
        "image_tarball_bytes_range": [11753945108, 16387546207],
    },
}


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def link_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def patient_ids(records):
    return {record["patient_id"] for record in records}


def positive_counts(records, labels):
    counts = Counter(label for record in records for label in record["pos_labels"])
    return {label: counts[label] for label in labels}


def select_volumes(candidates, reused, labels, excluded):
    remaining = sorted(
        (volume for volume in candidates if volume.patient_id not in excluded),
        key=lambda volume: (volume.size, volume.id),
    )
    needed = TRAIN_COUNT - len(reused)
    counts = positive_counts(reused, labels)
    # Keep the smallest reconstruction per patient, then add the smallest
    # positive patients needed to reach a meaningful floor for every class.
    selected = {}
    for index, label in enumerate(labels):
        for volume in remaining:
            if counts[label] >= 64:
                break
            if volume.positives[index] and volume.patient_id not in selected:
                selected[volume.patient_id] = volume
                for name in pilot.label_names(labels, volume.positives):
                    counts[name] += 1
        if counts[label] < 64:
            raise ValueError(f"Too few eligible positives for {label}")
    for volume in remaining:
        if len(selected) >= needed:
            break
        selected.setdefault(volume.patient_id, volume)
    if len(selected) != needed:
        raise ValueError(f"Expected {needed} new patients, selected {len(selected)}")
    return list(selected.values())


def make_pairs(records, labels, rng):
    bits = {label: 1 << index for index, label in enumerate(labels)}
    encoded = np.array([sum(bits[label] for label in row["pos_labels"]) for row in records], dtype=np.uint32)
    differences = np.array([mask.bit_count() for mask in range(1 << len(labels))], dtype=np.uint8)
    groups = {1: defaultdict(list), 2: defaultdict(list)}
    for first in range(len(records) - 1):
        xor = encoded[first] ^ encoded[first + 1 :]
        distances = differences[xor]
        for offset in np.flatnonzero((distances == 1) | (distances == 2)):
            groups[int(distances[offset])][int(xor[offset])].append((first, first + 1 + int(offset)))

    # Cycle through distinct changed-label sets, without duplicate unordered pairs.
    chosen = []
    for distance, buckets in groups.items():
        queues = deque()
        for mask in rng.permutation(list(buckets)):
            bucket = buckets[mask]
            rng.shuffle(bucket)
            queues.append(bucket)
        for _ in range(PAIR_COUNT // 2):
            if not queues:
                raise ValueError(f"Insufficient pairs with {distance} label changes")
            bucket = queues.popleft()
            chosen.append(bucket.pop())
            if bucket:
                queues.append(bucket)
    rng.shuffle(chosen)

    positives = [set(record["pos_labels"]) for record in records]
    pairs = []
    balance = 0
    for first, second in chosen:
        delta = len(positives[second]) - len(positives[first])
        if balance * delta > 0 or (balance * delta == 0 and rng.integers(2)):
            first, second = second, first
            delta = -delta
        balance += delta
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


def clean_cache():
    hub = Path(constants.HF_HUB_CACHE)
    for root in (hub, hub / ".locks"):
        for repo in (pilot.REPO, *(key for key in ABDOMEN if "/" in key)):
            path = root / ("datasets--" + repo.replace("/", "--"))
            if path.exists():
                shutil.rmtree(path)


def validate(result, train, evaluation, pairs, eval_pairs, labels):
    splits = {"train": train, "eval": evaluation}
    overlap = patient_ids(train) & patient_ids(evaluation)
    if overlap:
        raise ValueError(f"Train/eval patient overlap: {overlap}")
    stats = {
        "source_dataset": pilot.REPO,
        "source_revision": pilot.REVISION,
        "seed": pilot.SEED,
        "patient_id_overlap": len(overlap),
        "frame_shape": list(pilot.SHAPE),
        "dtype": "uint8",
        "abdomen": ABDOMEN,
        "splits": {},
    }
    archives = set()
    for split, rows in splits.items():
        expected = TRAIN_COUNT if split == "train" else 120
        if len(rows) != expected or len(patient_ids(rows)) != expected:
            raise ValueError(f"Unexpected volume or patient count for {split}")
        index = {record["id"]: record for record in rows}
        split_pairs = pairs if split == "train" else eval_pairs
        for row in rows:
            archive = result / row["volume_path"]
            if archive in archives or not archive.is_file():
                raise ValueError(f"Duplicate or missing archive: {archive}")
            archives.add(archive)
        seen = set()
        for pair in split_pairs:
            a, b = (index[pair[f"volume_{side}_id"]] for side in ("a", "b"))
            key = frozenset((a["id"], b["id"]))
            added = set(b["pos_labels"]) - set(a["pos_labels"])
            removed = set(a["pos_labels"]) - set(b["pos_labels"])
            if (
                a["patient_id"] == b["patient_id"]
                or key in seen
                or pair["volume_a_path"] != a["volume_path"]
                or pair["volume_b_path"] != b["volume_path"]
                or set(pair["added_labels"]) != added
                or set(pair["removed_labels"]) != removed
                or pair["num_differences"] != len(added) + len(removed)
                or pair["num_differences"] not in (1, 2)
            ):
                raise ValueError(f"Invalid {split} pair: {pair['id']}")
            seen.add(key)
        stats["splits"][split] = {
            "volumes": len(rows),
            "unique_patients": len(patient_ids(rows)),
            "positive_counts": positive_counts(rows, labels),
            "pairs": len(split_pairs),
            "pair_difference_counts": dict(Counter(p["num_differences"] for p in split_pairs)),
            "added_label_events": sum(len(p["added_labels"]) for p in split_pairs),
            "removed_label_events": sum(len(p["removed_labels"]) for p in split_pairs),
            "patients_in_pairs": len({volume for pair in seen for volume in pair}),
        }
    if len(pairs) != PAIR_COUNT or set((result / "volumes").glob("*.npz")) != archives:
        raise ValueError("Unexpected pair count or archive inventory")
    for filename in ("eval.jsonl", "eval_delta_3d.jsonl"):
        if (result / filename).read_bytes() != (PILOT / filename).read_bytes():
            raise ValueError(f"{filename} differs from pilot")
    stats["volumes"] = len(archives)
    stats["unique_patients"] = len(patient_ids(train) | patient_ids(evaluation))
    stats["archive_bytes"] = sum(path.stat().st_size for path in archives)
    return stats


def build(workers):
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    token = _resolve_hf_token()
    api = HfApi(token=token)
    api.auth_check(pilot.REPO, repo_type="dataset", token=token)
    pilot.cv2.setNumThreads(1)
    rng = np.random.default_rng(pilot.SEED)
    reused = read_jsonl(PILOT / "train.jsonl")
    evaluation = read_jsonl(PILOT / "eval.jsonl")
    eval_pairs = read_jsonl(PILOT / "eval_delta_3d.jsonl")
    if len(reused) != 320 or len(patient_ids(reused)) != 320:
        raise ValueError("Expected 320 unique pilot training patients")
    if patient_ids(reused) & patient_ids(evaluation):
        raise ValueError("Pilot train/eval overlap")

    def download(path, directory):
        for attempt in range(5):
            try:
                return Path(
                    hf_hub_download(
                        pilot.REPO,
                        path,
                        repo_type="dataset",
                        revision=pilot.REVISION,
                        token=token,
                        local_dir=directory,
                    )
                )
            except (OSError, RuntimeError) as error:
                if attempt == 4:
                    raise
                print(f"Retrying {path} after {type(error).__name__}", flush=True)  # noqa: T201
                time.sleep(2**attempt)

    # Reuse the pilot's CSV joins, exclusion rules, conversion and raw cleanup.
    os.environ["HF_TOKEN"] = token
    pilot.download = download
    clean_cache()
    with tempfile.TemporaryDirectory(prefix=".full-3d-ct-", dir=OUTPUT.parent) as temp:
        stage = Path(temp)
        result = stage / "dataset"
        destination = result / "volumes"
        destination.mkdir(parents=True)
        for filename in ("eval.jsonl", "eval_delta_3d.jsonl"):
            shutil.copyfile(PILOT / filename, result / filename)
        for row in reused + evaluation:
            link_or_copy(PILOT / row["volume_path"], result / row["volume_path"])

        print("Indexing CT-RATE training reconstructions", flush=True)  # noqa: T201
        candidates, labels = pilot.load_candidates(api, "train", "train", stage / "metadata")
        selected = select_volumes(candidates, reused, labels, patient_ids(reused + evaluation))
        raw_bound = sum(sorted((volume.size for volume in selected), reverse=True)[:workers])
        bound = ARCHIVE_LIMIT + raw_bound + 256 * 1024**2
        if bound >= STAGING_LIMIT or bound > shutil.disk_usage(stage).free:
            raise ValueError(f"Staging budget too small for {bound:,} bytes")
        train = reused + [pilot.make_record(volume, labels, rng) for volume in selected]
        pairs = make_pairs(train, labels, rng)

        archive_bytes = sum(path.stat().st_size for path in destination.iterdir())
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(pilot.process, volume, stage, destination): volume for volume in selected}
            try:
                for job in tqdm(as_completed(jobs), total=len(jobs), unit="scan", mininterval=15):
                    volume = jobs[job]
                    job.result()
                    archive_bytes += (destination / f"{volume.id}.npz").stat().st_size
                    if archive_bytes >= ARCHIVE_LIMIT:
                        raise ValueError("Compressed archive budget exceeded")
            finally:
                for job in jobs:
                    job.cancel()
        pilot.write_jsonl(result / "train.jsonl", train)
        pilot.write_jsonl(result / "train_delta_3d.jsonl", pairs)

        stats = validate(result, train, evaluation, pairs, eval_pairs, labels)
        stats["raw_nifti_files_remaining"] = sum(1 for _ in stage.rglob("*.nii.gz"))
        if stats["raw_nifti_files_remaining"]:
            raise ValueError("Raw files remain in staging")
        clean_cache()
        stats["hf_dataset_cache_cleaned"] = True
        stats["staging_budget_bytes"] = bound
        stats["eval_manifest_sha256"] = {
            filename: hashlib.sha256((result / filename).read_bytes()).hexdigest()
            for filename in ("eval.jsonl", "eval_delta_3d.jsonl")
        }
        stats_path = result / "stats.json"
        stats_path.touch()
        stats["disk_usage"] = subprocess.check_output(["du", "-sh", str(result)], text=True).split()[0]
        stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        result.rename(OUTPUT)
    print(json.dumps(stats, indent=2))  # noqa: T201


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(6, 9), default=8)
    build(parser.parse_args().workers)
