#!/usr/bin/env python3
"""Build the CPU-only Phase 3 volumetric dataset and audit its train split."""

import argparse
import csv
import fcntl
import json
import logging
import os
import re
import shutil
import tarfile
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_DISABLE_XET"] = "1"

import build_full_3d_ct as full
import build_pilot_3d_ct as pilot
import httpx
import numpy as np
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url

LOG = logging.getLogger(__name__)
DATA = Path(__file__).resolve().parents[3] / "data"
CT = pilot.REPO
RAD = "RadGenome/RadGenome-ChestCT"
ABD = "AbdomenAtlas/AbdomenAtlas3.0Mini"
MRI = "YongchengYAO/TotalSegmentator-MR-Lite"
SHAPE = (24, 3, 336, 336)
FOLDERS = {"ct_rate_18": "ct_rate", "abdomen_atlas": "abdomen_atlas", "totalseg_mri": "totalseg_mri"}


def write_jsonl(path, rows):
    temporary = path.with_suffix(".tmp")
    pilot.write_jsonl(temporary, rows)
    temporary.replace(path)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def download(repo, path, directory, revision):
    for attempt in range(3):
        try:
            return Path(hf_hub_download(repo, path, repo_type="dataset", revision=revision, local_dir=directory))
        except (OSError, RuntimeError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def download_archive(repo, path, directory, revision, size):
    """Fetch large public archives in verified byte ranges into a single local file."""
    url = hf_hub_url(repo, path, repo_type="dataset", revision=revision)
    target = Path(directory) / Path(path).name
    chunk = 32 * 1024**2
    with (
        httpx.Client(follow_redirects=True, timeout=60, headers={"Accept-Encoding": "identity"}) as client,
        target.open("wb") as stream,
    ):
        stream.truncate(size)
        fd = stream.fileno()

        def fetch(start):
            end = min(start + chunk, size) - 1
            expected = f"bytes {start}-{end}/{size}"
            for attempt in range(4):
                try:
                    with client.stream("GET", url, headers={"Range": f"bytes={start}-{end}"}) as response:
                        response.raise_for_status()
                        if response.status_code != 206 or response.headers.get("content-range") != expected:
                            raise ValueError(f"{path}: received unexpected Content-Range")
                        offset = start
                        for block in response.iter_raw(chunk_size=1024**2):
                            if offset + len(block) > end + 1 or os.pwrite(fd, block, offset) != len(block):
                                raise OSError(f"{path}: invalid range write at offset {offset}")
                            offset += len(block)
                        if offset != end + 1:
                            raise OSError(f"{path}: incomplete range starting at {start}")
                    return
                except (httpx.HTTPError, OSError):
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)

        with ThreadPoolExecutor(max_workers=20) as pool:
            for i, _ in enumerate(pool.map(fetch, range(0, size, chunk)), start=1):
                if i % 64 == 0:
                    LOG.info(f"{Path(path).name}: {min(i * chunk, size):,}/{size:,} bytes")
    return target


def link(source, destination):
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() and destination.resolve() == source.resolve():
        return
    try:
        destination.symlink_to(source.resolve())
    except FileExistsError:
        if not destination.is_symlink() or destination.resolve() != source.resolve():
            raise


def eval_paths(rows, pairs):
    return {row["volume_path"] for row in rows} | {
        pair[f"volume_{side}_path"] for pair in pairs for side in ("a", "b")
    }


def reuse(output, phase2, excluded):
    rows = []
    for existing in full.read_jsonl(phase2 / "train.jsonl"):
        if existing["patient_id"] in excluded:
            continue
        row = dict(existing, volume_path=f"volumes/ct_rate/{existing['id']}.npz")
        link(phase2 / existing["volume_path"], output / row["volume_path"])
        rows.append(row)
    if len(rows) != len(full.patient_ids(rows)):
        raise ValueError("Phase 2 training split has repeated patient IDs")
    return rows


class FixedTree:
    """Expose the corrected tree with the naming expected by the pilot CSV join."""

    def __init__(self, api):
        self.api = api

    def list_repo_tree(self, repo, *, path_in_repo, **kwargs):
        for entry in self.api.list_repo_tree(repo, path_in_repo="dataset/train_fixed", **kwargs):
            yield SimpleNamespace(
                path=entry.path.replace("dataset/train_fixed/", "dataset/train/", 1), size=getattr(entry, "size", 0)
            )


def ct_index(api, work):
    path = work / "ct_index.json"
    if path.exists():
        indexed = json.loads(path.read_text())
        if indexed["revision"] != pilot.REVISION:
            raise ValueError("CT-RATE checkpoint revision differs from builder revision")
        return [pilot.Volume(**row) for row in indexed["candidates"]], indexed["labels"]
    candidates, labels = pilot.load_candidates(FixedTree(api), "train", "train", work / "ct_metadata")
    candidates = [
        replace(volume, path=volume.path.replace("dataset/train/", "dataset/train_fixed/", 1)) for volume in candidates
    ]
    write_json(path, {"revision": pilot.REVISION, "labels": labels, "candidates": [vars(v) for v in candidates]})
    return candidates, labels


def save_frames(path, frames):
    if frames.shape != SHAPE or frames.dtype != np.uint8:
        raise ValueError(f"{path.name}: unexpected shape or dtype")
    if any(int(channel.min()) == int(channel.max()) for channel in frames.transpose(1, 0, 2, 3)):
        raise ValueError(f"{path.name}: constant channel")
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, frames=frames)
    temporary.replace(path)


def process_ct(volume, output, scratch):
    with tempfile.TemporaryDirectory(prefix="ct-", dir=scratch) as directory:
        raw = download(CT, volume.path, directory, pilot.REVISION)
        # train_fixed embeds the HU rescale in the NIfTI proxy.
        frames = pilot.convert(raw, 1.0, 0.0)
    save_frames(output / f"volumes/ct_rate/{volume.id}.npz", frames)


def run_jobs(pool, candidates, workers, limit, process, accept, deadline=float("inf"), source="CT-RATE"):
    queue = iter(candidates)
    pending = {}
    succeeded = 0

    def fill():
        while len(pending) < min(workers, limit - succeeded) and time.monotonic() < deadline:
            candidate = next(queue, None)
            if candidate is None:
                break
            pending[pool.submit(process, candidate)] = candidate

    fill()
    while pending:
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for job in done:
            candidate = pending.pop(job)
            try:
                job.result()
            except Exception as error:
                LOG.warning(f"{source} failure {candidate.id}: {type(error).__name__}: {error}")
            else:
                succeeded += 1
                accept(candidate)
        fill()
    return succeeded


def scale_ct(api, output, work, scratch, reused, excluded, workers, target):
    candidates, labels = ct_index(api, work)
    blocked = excluded | full.patient_ids(reused)
    candidates = sorted((v for v in candidates if v.patient_id not in blocked), key=lambda v: (v.size, v.id))
    existing = [v for v in candidates if (output / f"volumes/ct_rate/{v.id}.npz").is_file()]
    completed = {v.patient_id: v for v in existing}
    remaining = [v for v in candidates if v.patient_id not in completed]
    benchmark_file = work / "ct_benchmark.json"
    checkpoint = work / "ct_progress.json"
    previous = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
    elapsed = previous.get("elapsed_seconds", 0.0)
    segment_started = time.monotonic()

    def accept(volume):
        completed[volume.patient_id] = volume
        if len(completed) % 250 == 0:
            flush()

    def flush():
        write_json(
            checkpoint,
            {
                "completed": sorted(v.id for v in completed.values()),
                "elapsed_seconds": elapsed + time.monotonic() - segment_started,
            },
        )
        LOG.info(f"CT-RATE checkpoint: {len(reused) + len(completed)} patients")

    def convert(volume):
        process_ct(volume, output, scratch)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        if benchmark_file.exists():
            benchmark = json.loads(benchmark_file.read_text())
        else:
            start = time.monotonic()
            # Sample over the planned size range, including later, larger scans.
            band = min(len(remaining), target - len(reused))
            if band < 20:
                raise ValueError("Expected at least 20 eligible candidates for throughput benchmark")
            sample = [remaining[i] for i in np.linspace(0, band - 1, 20, dtype=int)]
            n = run_jobs(pool, sample, workers, 20, convert, accept)
            seconds = time.monotonic() - start
            if n != 20:
                raise RuntimeError(f"Only {n}/20 benchmark scans converted")
            rate = n / seconds
            max_count = target - len(reused)
            planned = max_count if max_count / rate <= 9000 else min(max_count, int(7200 * rate))
            benchmark = {
                "volumes": n,
                "seconds": seconds,
                "volumes_per_second": rate,
                "workers": workers,
                "planned_total_patients": len(reused) + planned,
                "budget_seconds": 9000 if planned == max_count else 7200,
            }
            write_json(benchmark_file, benchmark)
            LOG.info(f"CT-RATE benchmark: {benchmark}")
            flush()
        elapsed = max(elapsed, benchmark["seconds"])
        segment_started = time.monotonic()
        calibration = 250
        if "sustained_volumes_per_second" not in benchmark:
            before = len(completed)
            remaining = [v for v in remaining if v.patient_id not in completed]
            n = run_jobs(pool, remaining, workers, calibration, convert, accept)
            seconds = time.monotonic() - segment_started
            rate = n / seconds
            max_count = target - len(reused)
            finish = elapsed + seconds + (max_count - len(completed)) / rate
            budget = 9000 if finish <= 9000 else 7200
            planned = min(target, len(reused) + len(completed) + int(max(0, budget - elapsed - seconds) * rate))
            # Continue until the time limit if the estimate falls below the requested floor.
            planned = min(target, max(5000, planned))
            benchmark.update(
                {
                    "sustained_volumes": len(completed) - before,
                    "sustained_workers": workers,
                    "sustained_seconds": seconds,
                    "sustained_volumes_per_second": rate,
                    "planned_total_patients": planned,
                    "budget_seconds": budget,
                }
            )
            write_json(benchmark_file, benchmark)
            LOG.info(f"CT-RATE sustained throughput: {benchmark}")
            flush()
        remaining = [v for v in candidates if v.patient_id not in completed]
        need = min(target, benchmark["planned_total_patients"]) - len(reused) - len(completed)
        deadline = segment_started + max(0, benchmark["budget_seconds"] - elapsed)
        try:
            run_jobs(pool, remaining, workers, max(0, need), convert, accept, deadline)
        finally:
            flush()

    rows = list(reused)
    for volume in sorted(completed.values(), key=lambda v: v.id):
        seed = pilot.SEED + int(volume.patient_id.split("_")[1])
        row = pilot.make_record(volume, labels, np.random.default_rng(seed))
        row["volume_path"] = f"volumes/ct_rate/{volume.id}.npz"
        rows.append(row)
    return rows, labels, benchmark


def table(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream, delimiter=delimiter)


def compact(text):
    return " ".join(text.split())


def sentences(text):
    return re.split(r"(?<=[.!?])\s+(?=[A-Z])", compact(text))


def regional_reports(path):
    reports = defaultdict(dict)
    names = {
        "lung": "Lung",
        "pleura": "Pleura",
        "heart": "Heart",
        "mediastinum": "Mediastinum",
        "abdomen": "Abdomen",
        "upper abdomen": "Abdomen",
        "trachea and bronchie": "Airways",
    }
    for row in table(path):
        anatomy = compact(row["Anatomy"]).casefold()
        finding = compact(row["Sentence"])
        if not anatomy or not finding:
            continue
        volume = Path(row["Volumename"]).name.removesuffix(".nii.gz")
        label = names.get(anatomy, anatomy.replace("/", " / ").capitalize())
        reports[volume].setdefault(label, finding)
    by_study = defaultdict(list)
    by_patient = defaultdict(set)
    for volume in reports:
        study = volume.rsplit("_", 1)[0]
        by_study[study].append(volume)
        by_patient[study.rsplit("_", 1)[0]].add(study)
    priority = {label: i for i, label in enumerate(dict.fromkeys(names.values()))}

    def join(row):
        volume = row["id"]
        method = "volume"
        if volume not in reports:
            alternatives = by_study.get(volume.rsplit("_", 1)[0])
            method = "same_study"
            if not alternatives:
                studies = by_patient.get(row["patient_id"], set())
                # A different study can describe different pathology.
                return [], "other_study_only" if studies else "missing"
            volume = max(sorted(alternatives), key=lambda candidate: len(reports[candidate]))
        ordered = sorted(reports[volume], key=lambda name: (priority.get(name, len(priority)), "/" in name, name))
        return [f"{name}: {' '.join(sentences(reports[volume][name])[:3])}" for name in ordered[:6]], method

    return join


def generic_frames(path, windows=None):
    image = pilot.nib.as_closest_canonical(pilot.nib.load(path))
    if len(image.shape) != 3:
        raise ValueError(f"{path.name}: expected a 3D scan, got {image.shape}")
    raw = np.asarray(image.dataobj, dtype=np.float32)
    if not np.isfinite(raw).all():
        raise ValueError(f"{path.name}: nonfinite image values")
    if windows is None:
        p1, p5, p15, p95, p99 = np.percentile(raw, [1, 5, 15, 95, 99])
        windows = ((p1, p99), (p5, p95), (p15, p99))
    if any(high <= low for low, high in windows):
        raise ValueError(f"{path.name}: degenerate window")
    indices = np.rint(np.linspace(0.1, 0.9, SHAPE[0]) * (raw.shape[2] - 1)).astype(int)
    frames = np.empty(SHAPE, dtype=np.uint8)
    for frame, z in enumerate(indices):
        plane = raw[:, :, z].T[::-1]
        for channel, (low, high) in enumerate(windows):
            windowed = np.clip((plane - low) * (255.0 / (high - low)), 0, 255)
            resized = pilot.cv2.resize(windowed, SHAPE[2:][::-1], interpolation=pilot.cv2.INTER_AREA)
            frames[frame, channel] = np.rint(resized).astype(np.uint8)
    return frames


def record(scan, ontology, modality, long_text, short_text, positives, negatives, hard_negative=None):
    return {
        "id": scan,
        "patient_id": scan,
        "volume_path": f"volumes/{FOLDERS[ontology]}/{scan}.npz",
        "modality": modality,
        "known_ontology": ontology,
        "text_long": long_text,
        "text_short": short_text,
        "pos_labels": positives,
        "neg_labels": negatives,
        "hard_neg_text": hard_negative,
    }


def archive_rows(path):
    return full.read_jsonl(path) if path.exists() else []


def abdomen(api, revision, output, work, excluded):
    checkpoint = work / "abdomen.jsonl"
    rows = {r["id"]: r for r in archive_rows(checkpoint)}
    metadata = download(ABD, "AbdomenAtlas3.0MiniWithMeta.csv", work, revision)
    allowed = set()
    for split in ("IID_train", "OOD_train"):
        split_file = download(ABD, f"TrainTestIDS/{split}.csv", work / "abdomen_metadata", revision)
        allowed.update(re.findall(r"BDMAP_\d+", split_file.read_text()))
    metadata = {r["BDMAP ID"]: r for r in table(metadata) if r["BDMAP ID"] in allowed - excluded}

    def report(row):
        for column in ("fusion narrative report", "narrative report", "fusion structured report", "structured report"):
            value = row[column].strip()
            if value.casefold() not in ("", "none", "nan", "n/a"):
                return value
        return ""

    lesion_columns = {
        "liver": "total liver lesion volume (cm^3)",
        "pancreas": "total pancreatic lesion volume (cm^3)",
        "kidney": "total kidney lesion volume (cm^3)",
        "colon": "total colon lesion volume (cm^3)",
    }
    if not metadata or not set(lesion_columns.values()) <= next(iter(metadata.values())).keys():
        raise ValueError("Missing AbdomenAtlas lesion-volume metadata columns")
    eligible = {key: value for key, value in metadata.items() if report(value)}
    shards = sorted(
        api.list_repo_tree(ABD, "image_only", repo_type="dataset", revision=revision),
        key=lambda entry: (entry.size, entry.path),
    )
    selected = []
    for shard in shards:
        low, high = re.findall(r"BDMAP_\d+", shard.path)
        scans = {key for key in eligible if low <= key <= high}
        if len(scans) >= 200:
            selected.append((shard, scans))
        if len(selected) == 2:
            break
    if len(selected) != 2:
        raise ValueError("Could not find two AbdomenAtlas shards with at least 200 reported training scans each")
    for shard, scans in selected:
        remaining = scans - rows.keys()
        if not remaining:
            continue
        LOG.info(f"AbdomenAtlas: {shard.path}, {len(remaining)} eligible scans, {shard.size:,} download bytes")
        with tempfile.TemporaryDirectory(prefix="abdomen-shard-", dir=work) as directory:
            shard_path = download_archive(ABD, shard.path, directory, revision, shard.size)
            with tarfile.open(shard_path, mode="r|gz") as archive:
                for member in archive:
                    match = re.search(r"BDMAP_\d+", member.name)
                    if not member.isfile() or not member.name.endswith(".nii.gz") or match is None:
                        continue
                    scan = match[0]
                    if scan not in remaining:
                        continue
                    raw = Path(directory) / "volume.nii.gz"
                    with archive.extractfile(member) as source, raw.open("wb") as target:
                        shutil.copyfileobj(source, target)
                    row = metadata[scan]
                    positives, negatives = [], []
                    for organ, column in lesion_columns.items():
                        try:
                            volume = float(row[column])
                        except (TypeError, ValueError):
                            continue
                        if np.isfinite(volume) and volume >= 0:
                            (positives if volume > 0 else negatives).append(f"{organ} lesion")
                    long = report(row)
                    short = " ".join(sentences(re.split(r"\bimpressions?\s*:", long, flags=re.I)[-1])[:2])
                    hard = f"Abdominal CT without {positives[0]}." if positives else None
                    entry = record(scan, "abdomen_atlas", "3D abdominal CT", long, short, positives, negatives, hard)
                    path = output / entry["volume_path"]
                    try:
                        if not path.is_file():
                            save_frames(path, generic_frames(raw, ((-150, 250), (-60, 140), (-500, 1000))))
                    except (ValueError, OSError) as error:
                        LOG.warning(f"AbdomenAtlas failure {scan}: {error}")
                    else:
                        rows[scan] = entry
                        remaining.remove(scan)
                        if len(rows) % 25 == 0:
                            write_jsonl(checkpoint, rows.values())
                            LOG.info(f"AbdomenAtlas checkpoint: {len(rows)} volumes")
                    finally:
                        raw.unlink(missing_ok=True)
            write_jsonl(checkpoint, rows.values())
        if remaining:
            LOG.warning(f"AbdomenAtlas: {len(remaining)} eligible scans missing or invalid in {shard.path}")
    return [shard.path for shard, _ in selected]


MR_LABELS = [
    "spleen",
    "right kidney",
    "left kidney",
    "gallbladder",
    "liver",
    "stomach",
    "pancreas",
    "right adrenal gland",
    "left adrenal gland",
    "left lung",
    "right lung",
    "esophagus",
    "small bowel",
    "duodenum",
    "colon",
    "urinary bladder",
    "prostate",
    "sacrum",
    "vertebrae",
    "intervertebral discs",
    "spinal cord",
    "heart",
    "aorta",
    "inferior vena cava",
    "portal and splenic veins",
    "right iliac artery",
    "left iliac artery",
    "left iliac vein",
    "right iliac vein",
    "left humerus",
    "right humerus",
    "left scapula",
    "right scapula",
    "left clavicle",
    "right clavicle",
    "left femur",
    "right femur",
    "left hip",
    "right hip",
    "left gluteus maximus",
    "right gluteus maximus",
    "left gluteus medius",
    "right gluteus medius",
    "left gluteus minimus",
    "right gluteus minimus",
    "left paraspinal muscles",
    "right paraspinal muscles",
    "left iliopsoas",
    "right iliopsoas",
    "brain",
]
MR_REGIONS = [
    ("brain", {50}),
    ("chest", {10, 11, 22}),
    ("abdomen", {1, 2, 3, 5, 7}),
    ("pelvis", {16, 17, 26, 27, 38, 39}),
    ("spine", {19, 20, 21}),
]


def zip_members(archive):
    result = {}
    for member in archive.namelist():
        match = re.fullmatch(r"(s\d+)(?:_[^.]*)?\.nii\.gz", Path(member).name)
        if match and not member.startswith("__MACOSX/"):
            if match[1] in result:
                raise ValueError(f"Duplicate MRI archive ID: {match[1]}")
            result[match[1]] = member
    if not result:
        raise ValueError(f"No MRI NIfTIs found in {archive.filename}")
    return result


def total_mri(api, revision, output, work, excluded, workers):
    checkpoint = work / "mri.jsonl"
    rows = {r["id"]: r for r in archive_rows(checkpoint)}
    target = 450
    if len(rows) >= target:
        return
    metadata = download(MRI, "meta.csv", work, revision)
    eligible = {r["image_id"] for r in table(metadata, ";") if r["split"] == "train"} - excluded
    with tempfile.TemporaryDirectory(prefix="mri-zip-", dir=work) as directory:
        LOG.info("TotalSegmentator MRI: downloading images and combined masks")
        archives = {
            entry.path: entry.size for entry in api.list_repo_tree(MRI, repo_type="dataset", revision=revision)
        }
        with ThreadPoolExecutor(max_workers=2) as pool:
            image_job = pool.submit(download_archive, MRI, "Images.zip", directory, revision, archives["Images.zip"])
            mask_job = pool.submit(download, MRI, "Masks.zip", directory, revision)
            image_path, mask_path = image_job.result(), mask_job.result()
        with zipfile.ZipFile(image_path) as images, zipfile.ZipFile(mask_path) as masks:
            image_members, mask_members = zip_members(images), zip_members(masks)
            groups = defaultdict(list)
            raw = Path(directory) / "mask.nii.gz"
            for scan in sorted(eligible & image_members.keys() & mask_members.keys()):
                with masks.open(mask_members[scan]) as source, raw.open("wb") as target_file:
                    shutil.copyfileobj(source, target_file)
                mask = np.asarray(pilot.nib.load(raw).dataobj).ravel()
                labels = set(np.unique(mask)) - {0}
                if not labels or not labels <= set(range(1, len(MR_LABELS) + 1)):
                    continue
                region = tuple(name for name, ids in MR_REGIONS if labels & ids)
                groups[region].append((scan, labels))
            raw.unlink(missing_ok=True)
            rng = np.random.default_rng(pilot.SEED)
            for group in groups.values():
                rng.shuffle(group)
            candidates = [
                SimpleNamespace(id=group[i][0], labels=group[i][1], regions=region)
                for i in range(max(map(len, groups.values())))
                for region, group in sorted(groups.items())
                if i < len(group) and group[i][0] not in rows
            ]

            def convert(item):
                scan = item.id
                path = output / f"volumes/totalseg_mri/{scan}.npz"
                if not path.is_file():
                    with tempfile.TemporaryDirectory(prefix="scan-", dir=directory) as scan_dir:
                        raw = Path(scan_dir) / "volume.nii.gz"
                        with images.open(image_members[scan]) as source, raw.open("wb") as target_file:
                            shutil.copyfileobj(source, target_file)
                        frames = generic_frames(raw)
                    save_frames(path, frames)

            def accept(item):
                anatomy = [MR_LABELS[int(i) - 1] for i in sorted(item.labels)]
                regions = ", ".join(item.regions)
                short = f"3D MRI of the {regions}." if regions else f"3D MRI showing {', '.join(anatomy[:3])}."
                long = f"3D volumetric MRI showing the following segmented structures: {', '.join(anatomy)}."
                rows[item.id] = record(item.id, "totalseg_mri", "3D MRI", long, short, anatomy, [])
                if len(rows) % 25 == 0:
                    write_jsonl(checkpoint, rows.values())
                    LOG.info(f"TotalSegmentator MRI checkpoint: {len(rows)} volumes")

            with ThreadPoolExecutor(max_workers=min(workers, 12)) as pool:
                run_jobs(pool, candidates, min(workers, 12), target - len(rows), convert, accept, source="MRI")
            write_jsonl(checkpoint, rows.values())


def supplement(api, output, work, excluded, workers):
    revisions = {repo: api.dataset_info(repo).sha for repo in (RAD, ABD, MRI)}
    revision_file = work / "supplement_sources.json"
    if revision_file.exists():
        revisions = json.loads(revision_file.read_text())["revisions"]
    else:
        write_json(revision_file, {"revisions": revisions})
    with ThreadPoolExecutor(max_workers=3) as pool:
        region = pool.submit(download, RAD, "dataset/radgenome_files/train_region_report.csv", work, revisions[RAD])
        aa = pool.submit(abdomen, api, revisions[ABD], output, work, excluded)
        mr = pool.submit(total_mri, api, revisions[MRI], output, work, excluded, workers)
        write_json(
            revision_file, {"revisions": revisions, "region_csv": str(region.result()), "abdomen_shards": aa.result()}
        )
        mr.result()


PAIR_COUNTS = {"sick_vs_sick": 17_500, "normal_vs_sick": 7_500}


def delta_text(added, removed):
    clauses = []
    if added:
        clauses.append("shows " + ", ".join(label.lower() for label in added))
    if removed:
        clauses.append("lacks " + ", ".join(label.lower() for label in removed))
    return f"Compared with the reference chest CT, the target scan {' and '.join(clauses)}."


def pair_choices(buckets, rng):
    # Visit all sources and matches with no pair-level Cartesian materialization.
    rng.shuffle(buckets)
    for _, left, right in sorted(buckets, key=lambda bucket: bucket[0]):
        for i in range(len(right)):
            for j, a in enumerate(left):
                yield a, right[(i + j) % len(right)]


def pair_priority(delta, axes, changes, desired):
    counts = [changes[bit] for bit in axes[delta]]
    return abs(len(counts) - desired), max(counts), min(counts)


def make_delta(rows, labels):
    """Match one abnormality for sick pairs and distribute changes across the ontology."""
    bits = {label: 1 << i for i, label in enumerate(labels)}
    encoded = [sum(bits[label] for label in row["pos_labels"]) for row in rows]
    groups = defaultdict(list)
    for index, mask in enumerate(encoded):
        groups[mask].append(index)
    rng = np.random.default_rng(pilot.SEED)
    for values in groups.values():
        rng.shuffle(values)
    result = []
    for kind, total in PAIR_COUNTS.items():
        changes = Counter()
        seen = set()
        buckets = defaultdict(list)
        two_bits = [a | b for a, b in combinations(bits.values(), 2)]
        for mask, indexes in groups.items():
            if mask == 0:
                continue
            if kind == "normal_vs_sick":
                for bit in bits.values():
                    if mask & bit:
                        buckets[bit].append((mask.bit_count(), groups[0], indexes))
            else:
                for delta in [*bits.values(), *two_bits]:
                    other = mask ^ delta
                    if other > mask and other in groups:
                        buckets[delta].append((delta.bit_count(), indexes, groups[other]))

        generators = {delta: pair_choices(bucket, rng) for delta, bucket in buckets.items() if bucket}
        axes = {delta: tuple(bit for bit in bits.values() if delta & bit) for delta in generators}
        for number in range(total):
            desired = 2 if kind == "sick_vs_sick" and number % 4 == 0 else 1

            key_function = partial(pair_priority, axes=axes, changes=changes, desired=desired)
            while generators:
                delta = min(generators, key=key_function)
                candidate = next(generators[delta], None)
                if candidate is None:
                    del generators[delta]
                    continue
                a, b = candidate
                key = (min(a, b), max(a, b))
                if key not in seen:
                    seen.add(key)
                    break
            else:
                raise ValueError(f"Only {number}/{total} unique pairs available for {kind}")
            for changed in bits.values():
                if (encoded[a] ^ encoded[b]) & changed:
                    changes[changed] += 1
            if kind == "sick_vs_sick" and rng.integers(2):
                a, b = b, a
            first, second = rows[a], rows[b]
            added = [name for name, bit in bits.items() if encoded[b] & bit and not encoded[a] & bit]
            removed = [name for name, bit in bits.items() if encoded[a] & bit and not encoded[b] & bit]
            result.append(
                {
                    "id": f"{first['id']}__{second['id']}",
                    "volume_a_id": first["id"],
                    "volume_b_id": second["id"],
                    "volume_a_path": first["volume_path"],
                    "volume_b_path": second["volume_path"],
                    "added_labels": added,
                    "removed_labels": removed,
                    "num_differences": len(added) + len(removed),
                    "pair_type": kind,
                    "delta_text_ab": delta_text(added, removed),
                    "delta_text_ba": delta_text(removed, added),
                }
            )
        if any(not changes[bit] for bit in bits.values()):
            raise ValueError(f"{kind} does not cover every label")
    rng.shuffle(result)
    return result


def audit_archive(path, slices):
    with zipfile.ZipFile(path) as archive, archive.open("frames.npy") as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError(f"{path}: unexpected NPY header version")
        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
        if shape != (slices, *SHAPE[1:]) or dtype != np.uint8:
            raise ValueError(f"{path}: invalid archive shape or dtype")


def audit(output, eval_manifests, labels, reused_ids):
    train = full.read_jsonl(output / "train.jsonl")
    pairs = full.read_jsonl(output / "train_delta_3d.jsonl")
    patients = full.patient_ids(train)
    overlaps = {name: len(patients & full.patient_ids(full.read_jsonl(path))) for name, path in eval_manifests.items()}
    if any(overlaps.values()) or len(patients) != len(train):
        raise ValueError(f"Non-disjoint or repeated training patients: {overlaps}")
    evaluation = full.read_jsonl(output / "eval.jsonl")
    eval_pairs = full.read_jsonl(output / "eval_delta_3d.jsonl")
    dev = eval_manifests["dev"].parent
    for name in {"eval.jsonl", "eval_delta_3d.jsonl"} | eval_paths(evaluation, eval_pairs):
        path = output / name
        if not path.is_symlink() or path.resolve() != (dev / name).resolve():
            raise ValueError(f"Incorrect evaluation symlink: {path}")
    evaluation_paths = {row["volume_path"] for row in evaluation}
    for path in evaluation_paths:
        audit_archive(output / path, 16)
    if not eval_paths([], eval_pairs) <= evaluation_paths:
        raise ValueError("An eval pair refers outside the dev eval manifest")
    by_path = {}
    seen_ids = set()
    for row in train:
        path = output / row["volume_path"]
        if row["volume_path"] in by_path or row["id"] in seen_ids:
            raise ValueError(f"Repeated training ID or path: {row['id']}")
        seen_ids.add(row["id"])
        by_path[row["volume_path"]] = row
        audit_archive(path, 16 if row["id"] in reused_ids else 24)
        if row["known_ontology"] == "ct_rate_18":
            positives, negatives = set(row["pos_labels"]), set(row["neg_labels"])
            if positives & negatives or positives | negatives != set(labels):
                raise ValueError(f"Invalid CT-RATE ontology: {row['id']}")
    pair_types = Counter()
    changes = {kind: Counter() for kind in PAIR_COUNTS}
    seen = set()
    for pair in pairs:
        names = [pair[f"volume_{side}_path"] for side in ("a", "b")]
        a, b = (by_path[name] for name in names)
        key = frozenset(names)
        pa, pb = set(a["pos_labels"]), set(b["pos_labels"])
        added, removed = pair["added_labels"], pair["removed_labels"]
        kind = "sick_vs_sick" if pa and pb else "normal_vs_sick"
        if (
            len(key) != 2
            or key in seen
            or pa == pb
            or pair["pair_type"] != kind
            or a["known_ontology"] != "ct_rate_18"
            or b["known_ontology"] != "ct_rate_18"
            or pair["volume_a_id"] != a["id"]
            or pair["volume_b_id"] != b["id"]
            or set(added) != pb - pa
            or set(removed) != pa - pb
            or pair["delta_text_ab"] != delta_text(added, removed)
            or pair["delta_text_ba"] != delta_text(removed, added)
        ):
            raise ValueError(f"Invalid RadDelta pair: {pair['id']}")
        seen.add(key)
        pair_types[kind] += 1
        changes[kind].update(added + removed)
    if pair_types != PAIR_COUNTS or any(set(counts) != set(labels) for counts in changes.values()):
        raise ValueError("Incorrect RadDelta split or missing label changes")
    return {
        "train_patient_overlap": overlaps,
        "evaluated_patient_ids": {
            name: len(full.patient_ids(full.read_jsonl(path))) for name, path in eval_manifests.items()
        },
        "dev_eval_volumes": len(evaluation),
        "dev_eval_pairs": len(eval_pairs),
        "train_delta_pairs": len(pairs),
        "pair_types": dict(pair_types),
        "pair_label_changes": {kind: dict(counts) for kind, counts in changes.items()},
    }


def finalize(output, work, eval_manifests, reused):
    ct = full.read_jsonl(work / "ct.jsonl")
    abd = full.read_jsonl(work / "abdomen.jsonl")
    mri = full.read_jsonl(work / "mri.jsonl")
    labels = json.loads((work / "ct_index.json").read_text())["labels"]
    benchmark = json.loads((work / "ct_benchmark.json").read_text())
    ct_elapsed_seconds = json.loads((work / "ct_progress.json").read_text())["elapsed_seconds"]
    source = json.loads((work / "supplement_sources.json").read_text())
    join = regional_reports(Path(source["region_csv"]))
    coverage = Counter()
    for row in ct:
        row["region_reports"], method = join(row)
        coverage[method] += 1
    joined = coverage["volume"] + coverage["same_study"]
    pairs = make_delta(ct, labels)
    train = ct + abd + mri
    (output / "stats.json").unlink(missing_ok=True)
    write_jsonl(output / "train.jsonl", train)
    write_jsonl(output / "train_delta_3d.jsonl", pairs)
    stats = audit(output, eval_manifests, labels, {row["id"] for row in reused})
    local_files = [
        path.stat()
        for path in output.rglob("*")
        if path.is_file() and not path.is_symlink() and work not in path.parents
    ]
    stats.update(
        {
            "source_revisions": {CT: pilot.REVISION, **source["revisions"]},
            "train_volumes": len(train),
            "unique_train_patient_ids": len(full.patient_ids(train)),
            "train_volumes_by_source": {CT: len(ct), ABD: len(abd), MRI: len(mri)},
            "ct_rate_reused": len(reused),
            "ct_rate_new": len(ct) - len(reused),
            "ct_rate_benchmark": benchmark,
            "ct_rate_elapsed_seconds": ct_elapsed_seconds,
            "requested_counts_met": {
                "ct_rate_8000_target": len(ct) >= 8000,
                "ct_rate_5000_budget_floor": len(ct) >= 5000,
                "abdomen_atlas_approximate_400_to_600": 400 <= len(abd) <= 600,
                "totalsegmentator_mri_400_to_500": 400 <= len(mri) <= 500,
            },
            "ct_rate_positive_counts": full.positive_counts(ct, labels),
            "ct_rate_negative_counts": {
                label: len(ct) - count for label, count in full.positive_counts(ct, labels).items()
            },
            "radgenome_join": {
                "volumes_with_regions": joined,
                "coverage_pct": 100 * joined / len(ct),
                "matches": dict(coverage),
            },
            "abdomen_atlas_shards": source["abdomen_shards"],
            "train_archive_bytes_including_symlink_targets": sum(
                (output / row["volume_path"]).stat().st_size for row in train
            ),
            "dataset_bytes_excluding_symlink_targets_and_build_state": sum(info.st_size for info in local_files),
            "dataset_allocated_bytes_excluding_symlink_targets_and_build_state": sum(
                info.st_blocks * 512 for info in local_files
            ),
            "identity_audit_scope": "Exact released patient IDs; no cross-dataset identity crosswalk is available.",
        }
    )
    write_json(output / "stats.json", stats)
    print(json.dumps(stats, indent=2), flush=True)  # noqa: T201


def setup(data, output):
    phase2 = data / "full_3d_ct"
    eval_manifests = {
        "dev": phase2 / "eval.jsonl",
        "heldout": data / "heldout_eval_3d_ct/eval.jsonl",
    }
    eval_sets = {name: full.read_jsonl(path) for name, path in eval_manifests.items()}
    excluded = set().union(*(full.patient_ids(rows) for rows in eval_sets.values()))
    pairs = full.read_jsonl(phase2 / "eval_delta_3d.jsonl")
    for path in {"eval.jsonl", "eval_delta_3d.jsonl"} | eval_paths(eval_sets["dev"], pairs):
        link(phase2 / path, output / path)
    for folder in FOLDERS.values():
        (output / "volumes" / folder).mkdir(parents=True, exist_ok=True)
    return eval_manifests, excluded, reuse(output, phase2, excluded)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--ct-target", type=int, default=8000)
    parser.add_argument("--stage", choices=("all", "ct", "supplement", "finalize"), default="all")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    data = args.data.resolve()
    output = (args.output or data / "sota_3d").resolve()
    work = output / ".build"
    work.mkdir(parents=True, exist_ok=True)
    pilot.SHAPE = SHAPE
    pilot.cv2.setNumThreads(1)
    api = HfApi()
    with ExitStack() as stack:
        global_lock = stack.enter_context((work / "dataset.lock").open("a"))
        mode = fcntl.LOCK_EX if args.stage in ("all", "finalize") else fcntl.LOCK_SH
        fcntl.flock(global_lock, mode | fcntl.LOCK_NB)
        lock = stack.enter_context((work / f"{args.stage}.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        eval_manifests, excluded, reused = setup(data, output)
        if args.stage in ("all", "ct"):
            with tempfile.TemporaryDirectory(prefix="ct-raw-", dir=work) as scratch:
                ct, labels, benchmark = scale_ct(
                    api, output, work, scratch, reused, excluded, args.workers, args.ct_target
                )
            write_jsonl(work / "ct.jsonl", ct)
        if args.stage in ("all", "supplement"):
            supplement(api, output, work, excluded, args.workers)
        if args.stage in ("all", "finalize"):
            finalize(output, work, eval_manifests, reused)


if __name__ == "__main__":
    main()
