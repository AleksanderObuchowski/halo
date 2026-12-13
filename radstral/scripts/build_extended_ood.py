"""Build revision-pinned external held-out volumes with released-identifier overlap audits."""

import argparse
import fcntl
import json
import logging
import re
import shutil
import tarfile
import tempfile
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path

import build_sota_3d as sota
import numpy as np
from external_ood_metrics import read_jsonl, save_json
from huggingface_hub import HfApi

LOGGER = logging.getLogger(__name__)
MRI_REVISION = "b4e84f6393a327585a6a3b9218f7722e84a5374f"
# The pinned MR-Lite and original TotalSegmentator maps both assign left to 26 and 28.
MR_MASK_LABELS = [
    *sota.MR_LABELS[:25],
    "left iliac artery",
    "right iliac artery",
    "left iliac vein",
    "right iliac vein",
    *sota.MR_LABELS[29:],
]
ABD_REVISION = "f94cd3f4b9aa046e681f00b21a880af39c511146"
ABD_WINDOWS = ((-150, 250), (-60, 140), (-500, 1000))
LESION_COLUMNS = {
    "liver lesion": "total liver lesion volume (cm^3)",
    "pancreas lesion": "total pancreatic lesion volume (cm^3)",
    "kidney lesion": "total kidney lesion volume (cm^3)",
    "colon lesion": "total colon lesion volume (cm^3)",
}
REPORT_COLUMNS = ("fusion narrative report", "narrative report", "fusion structured report", "structured report")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def key(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def copy_member(source, path):
    with source, path.open("wb") as target:
        shutil.copyfileobj(source, target)


def source_archive(api, repo, revision, path, work, size=None):
    raw = work / path
    if size is None:
        size = api.get_paths_info(repo, [path], repo_type="dataset", revision=revision)[0].size
    if raw.is_file() and raw.stat().st_size == size:
        return raw
    # Stage downloads so an interrupted sparse file cannot be used as a complete archive.
    with tempfile.TemporaryDirectory(prefix="fetch-", dir=work) as staged:
        downloaded = sota.download_archive(repo, path, staged, revision, size)
        raw.parent.mkdir(parents=True, exist_ok=True)
        downloaded.replace(raw)
    return raw


def volume_record(name, scan, report, labels, **metadata):
    return {
        "id": scan,
        "patient_id": scan,
        "volume_path": f"{name}/volumes/{scan}.npz",
        "report": report,
        "labels": labels,
        **metadata,
    }


def build_mri(api, output, work, blocked, train_reports, count, seed, workers):
    name = "totalseg_mri_heldout"
    work.mkdir(parents=True, exist_ok=True)
    metadata = sota.download(sota.MRI, "meta.csv", work, MRI_REVISION)
    images_file = source_archive(api, sota.MRI, MRI_REVISION, "Images.zip", work)
    masks_file = sota.download(sota.MRI, "Masks.zip", work, MRI_REVISION)
    meta = {r["image_id"]: r for r in sota.table(metadata, ";") if r["split"] in ("test", "train")}
    rng = np.random.default_rng(seed)
    (output / name / "volumes").mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(images_file) as images, zipfile.ZipFile(masks_file) as masks:
        image_members, mask_members = sota.zip_members(images), sota.zip_members(masks)
        options = sorted((meta.keys() & image_members.keys() & mask_members.keys()) - blocked)
        # Prefer the official internal test set, then draw from unused cases in its official train split.
        candidates = [
            str(scan)
            for split in ("test", "train")
            for scan in rng.permutation([scan for scan in options if meta[scan]["split"] == split])
        ]

        def convert(scan):
            with tempfile.TemporaryDirectory(prefix="mri-", dir=work) as directory:
                mask = Path(directory) / "mask.nii.gz"
                copy_member(masks.open(mask_members[scan]), mask)
                present = set(np.unique(np.asarray(sota.pilot.nib.load(mask).dataobj))) - {0}
                if not present or not present <= set(range(1, len(MR_MASK_LABELS) + 1)):
                    LOGGER.warning("%s: excluded invalid or empty merged anatomy mask", scan)
                    return None, "invalid_mask"
                labels = {label: int(i in present) for i, label in enumerate(MR_MASK_LABELS, 1)}
                regions = [label for label, region_ids in sota.MR_REGIONS if present & region_ids]
                anatomy = ", ".join(label for label, positive in labels.items() if positive)
                scope = f" of the {' and '.join(regions)}" if regions else ""
                report = f"Volumetric MRI{scope}. Segmented anatomy includes {anatomy}."
                if key(report) in train_reports:
                    return None, "training_caption"
                row = volume_record(name, scan, report, labels, upstream_split=meta[scan]["split"])
                raw = Path(directory) / "image.nii.gz"
                copy_member(images.open(image_members[scan]), raw)
                try:
                    sota.save_frames(output / row["volume_path"], sota.generic_frames(raw))
                except ValueError as exc:
                    LOGGER.warning("%s: excluded invalid image: %s", scan, exc)
                    return None, "invalid_image"
                return row, None

        rows = []
        rejected = Counter()
        with ThreadPoolExecutor(workers) as pool:
            while candidates and len(rows) < count:
                batch = candidates[: count - len(rows)]
                del candidates[: len(batch)]
                for row, reason in pool.map(convert, batch):
                    if reason is None:
                        rows.append(row)
                    else:
                        rejected[reason] += 1

    return rows, {
        "source": sota.MRI,
        "revision": MRI_REVISION,
        "upstream_split_counts": dict(Counter(row["upstream_split"] for row in rows)),
        "rejected": dict(rejected),
        "caption_origin": "Deterministic captions derived from the merged segmentation masks",
        "label_meaning": "Presence of segmented anatomy in the full scan field of view",
        "label_sets": {"primary_min_5_pos_and_neg": primary(rows, MR_MASK_LABELS), "all": MR_MASK_LABELS},
        "preprocessing": "Training builder percentile windows and axial slice sampling",
    }


def primary(rows, labels):
    return [
        label
        for label in labels
        if sum(row["labels"].get(label) == 1 for row in rows) >= 5
        and sum(row["labels"].get(label) == 0 for row in rows) >= 5
    ]


def lesion_labels(row):
    labels = {}
    for label, column in LESION_COLUMNS.items():
        try:
            value = float(row[column])
        except (TypeError, ValueError):
            continue
        if np.isfinite(value) and value >= 0:
            labels[label] = int(value > 0)
    return labels


def build_abdomen(api, output, work, blocked, train_reports, training_shards, count, seed, workers):
    name = "abdomen_atlas_heldout"
    work.mkdir(parents=True, exist_ok=True)
    metadata = sota.download(sota.ABD, "AbdomenAtlas3.0MiniWithMeta.csv", work, ABD_REVISION)
    split = sota.download(sota.ABD, "TrainTestIDS/OOD_test.csv", work, ABD_REVISION)
    eligible = set(re.findall(r"BDMAP_\d+", split.read_text())) - blocked
    options = {}
    for row in sota.table(metadata):
        scan = row["BDMAP ID"]
        if scan not in eligible:
            continue
        for column in REPORT_COLUMNS:
            report = row[column].strip()
            if report.casefold() not in ("", "none", "nan", "n/a"):
                if key(report) not in train_reports:
                    options[scan] = volume_record(name, scan, report, lesion_labels(row), report_column=column)
                break

    def coverage(row_group):
        return sum(sum(row["labels"].get(label) == 1 for row in row_group) >= 5 for label in LESION_COLUMNS)

    candidates = []
    for shard in api.list_repo_tree(sota.ABD, "image_only", repo_type="dataset", revision=ABD_REVISION):
        if shard.path in training_shards or not shard.path.endswith(".tar.gz"):
            continue
        low, high = re.findall(r"BDMAP_\d+", shard.path)
        scans = sorted(scan for scan in options if low <= scan <= high)
        if len(scans) >= count:
            candidates.append((-coverage([options[scan] for scan in scans]), shard.size, shard.path, scans))
    if not candidates:
        raise ValueError("No unseen AbdomenAtlas shard has enough eligible official OOD-test scans")
    _, size, path, scans = min(candidates)
    # Retain positives for rare labels, then sample the remaining cases without replacement.
    rng = np.random.default_rng(seed)
    positive = [scan for scan in scans if any(options[scan]["labels"].values())]
    rest = [scan for scan in scans if not any(options[scan]["labels"].values())]
    chosen = set((list(rng.permutation(positive)) + list(rng.permutation(rest)))[:count])
    LOGGER.info("AbdomenAtlas shard %s with %d selected scans", path, len(chosen))
    archive_path = source_archive(api, sota.ABD, ABD_REVISION, path, work, size)
    (output / name / "volumes").mkdir(parents=True, exist_ok=True)
    raw_dir = work / "nifti"
    raw_dir.mkdir(exist_ok=True)
    raw_paths = {}
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            match = re.search(r"BDMAP_\d+", member.name)
            if not (match and match[0] in chosen and member.isfile() and member.name.endswith(".nii.gz")):
                continue
            scan = match[0]
            if scan in raw_paths:
                raise ValueError(f"Multiple CT volumes for {scan}")
            raw_paths[scan] = raw_dir / f"{scan}.nii.gz"
            copy_member(archive.extractfile(member), raw_paths[scan])
    if raw_paths.keys() != chosen:
        raise ValueError(f"Missing AbdomenAtlas volumes: {sorted(chosen - raw_paths.keys())}")

    def convert(scan):
        row = options[scan]
        frames = sota.generic_frames(raw_paths[scan], ABD_WINDOWS)
        sota.save_frames(output / row["volume_path"], frames)
        return dict(row, upstream_split="OOD_test", archive=path, nifti_sha256=digest(raw_paths[scan]))

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(convert, sorted(chosen)))
    return rows, {
        "source": sota.ABD,
        "revision": ABD_REVISION,
        "upstream_split": "OOD_test",
        "eval_shards": [path],
        "training_shards": training_shards,
        "overlapping_shards": len(set(training_shards) & {path}),
        "raw_nifti_dir": str(raw_dir.resolve()),
        "caption_origin": "Official AbdomenAtlas annotation-derived RadGPT reports",
        "report_columns": dict(Counter(row["report_column"] for row in rows)),
        "cohort_sampling": "Lesion-positive cases prioritized before seeded sampling of remaining cases",
        "label_sets": {"primary_min_5_pos_and_neg": primary(rows, LESION_COLUMNS), "all": list(LESION_COLUMNS)},
        "hu_windows": ABD_WINDOWS,
    }


def publish(output, name, rows, metadata, train, train_reports, count):
    ids, patients = ({row[field] for row in rows} for field in ("id", "patient_id"))
    train_ids, train_patients = ({row[field] for row in train} for field in ("id", "patient_id"))
    audit = {
        "train_volume_id_overlap": len(ids & train_ids),
        "train_patient_id_overlap": len(patients & train_patients),
        "train_either_id_overlap": len((ids | patients) & (train_ids | train_patients)),
        "train_normalized_report_overlap_rows": sum(key(row["report"]) in train_reports for row in rows),
    }
    if len(rows) != count or len(ids) != count or len(patients) != count or any(audit.values()):
        raise ValueError(f"Invalid cohort or overlapping IDs for {name}: {len(rows)}, {audit}")
    for row in rows:
        path = output / row["volume_path"]
        sota.audit_archive(path, 24)
        row["volume_sha256"] = digest(path)
    manifest = output / name / "eval.jsonl"
    sota.write_jsonl(manifest, rows)
    stats = dict(
        metadata,
        **audit,
        volumes=len(rows),
        unique_volume_ids=len(ids),
        unique_released_patient_keys=len(patients),
        identity_audit_scope=(
            "Released scan IDs used as patient keys in sota_3d/train.jsonl. "
            "No independent person-level crosswalk is available."
        ),
        positive_counts={
            label: sum(row["labels"].get(label) == 1 for row in rows) for label in metadata["label_sets"]["all"]
        },
        eval_manifest_sha256=digest(manifest),
        frame_shape=sota.SHAPE,
        frame_dtype="uint8",
    )
    save_json(output / name / "stats.json", stats)
    return stats


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, default=sota.DATA / "sota_3d/train.jsonl")
    parser.add_argument("--count", type=int, help="Override the cohort size (MRI 116, AbdomenAtlas 120)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--datasets", nargs="+", choices=(names := ("totalseg_mri_heldout", "abdomen_atlas_heldout")), default=names
    )
    args = parser.parse_args()
    if (args.count is not None and args.count < 2) or args.workers < 1:
        parser.error("count must be at least two and workers must be positive")
    api = HfApi()
    sota.pilot.cv2.setNumThreads(1)
    train = read_jsonl(args.train_manifest)
    training_stats = args.train_manifest.with_name("stats.json")
    training_shards = json.loads(training_stats.read_text())["abdomen_atlas_shards"]
    blocked = {row[field] for row in train for field in ("id", "patient_id")}
    train_reports = {key(row[field]) for row in train for field in ("text_long", "text_short") if row.get(field)}
    train_sha = digest(args.train_manifest)
    provenance = {
        "train_manifest": str(args.train_manifest.resolve()),
        "train_manifest_sha256": train_sha,
        "train_rows": len(train),
        "train_volume_ids": len({row["id"] for row in train}),
        "train_patient_ids": len({row["patient_id"] for row in train}),
        "seed": args.seed,
    }
    results = {}
    for name in args.datasets:
        count = args.count or (116 if name == "totalseg_mri_heldout" else 120)
        if name == "totalseg_mri_heldout":
            rows, stats = build_mri(
                api,
                args.out_dir,
                args.work_dir / "TotalSegmentator-MR-Lite",
                blocked,
                train_reports,
                count,
                args.seed,
                args.workers,
            )
        else:
            rows, stats = build_abdomen(
                api,
                args.out_dir,
                args.work_dir / "AbdomenAtlas3.0Mini",
                blocked,
                train_reports,
                training_shards,
                count,
                args.seed,
                args.workers,
            )
        results[name] = publish(args.out_dir, name, rows, stats | provenance, train, train_reports, count)
        LOGGER.info("Built and audited %s (%d volumes)", name, len(rows))
    with (args.work_dir / "stats.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name in set(names) - results.keys():
            path = args.out_dir / name / "stats.json"
            if path.is_file():
                previous = json.loads(path.read_text())
                if all(previous.get(field) == value for field, value in provenance.items()):
                    results[name] = previous
        save_json(args.out_dir / "stats.json", provenance | {"datasets": dict(sorted(results.items()))})


if __name__ == "__main__":
    main()
