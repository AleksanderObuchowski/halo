"""Build revision-pinned external radiograph and CT evaluation manifests."""

import argparse
import csv
import json
import logging
import os
import random
import re
import shutil
import tempfile
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import cv2
import imagehash
import nibabel as nib
import numpy as np
import pyarrow.parquet as pq
import requests
from build_full_2d import HashIndex
from build_pilot_3d_ct import WINDOWS
from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_download, hf_hub_url
from PIL import Image, ImageOps
from requests.adapters import HTTPAdapter
from scipy import ndimage
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

SOURCES = {
    "chexpert": ("danjacobellis/chexpert", "ca5a840e438b5d2d0fa07f560782f196b38a84aa", "validation"),
    "iu_xray": ("simwit/iu-xray", "9039d02c84de90e7d5377aef6db85806dd608742", "test"),
    "vindr_cxr": ("sunday-hao/vindr-cxr-testset", "8a094b209bf9ca10706ca4f8e6457f541ad8070a", "test"),
    "padchest_gr": ("JasonZZ0601/PadChest-GR-Xray", "1026c0085e1c625067b41fe31be7fae07a0ac4bd", "test"),
    "lidc_idri": ("YongchengYAO/LIDC-IDRI-Lite", "9b9d1950f9c1b91a2623f6175da98443ea9f9db9", "collection sample"),
}

CHEXPERT_14 = (
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
)
CHEXPERT_5 = ("Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion")
LIDC_LABELS = ("Lung nodule", "Lung nodule at least 8 mm")
FRAME_SHAPE = (24, 3, 336, 336)


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def normalized(text):
    return " ".join(re.findall(r"\w+", (text or "").casefold()))


def http_session():
    session = requests.Session()
    session.mount(
        "https://",
        HTTPAdapter(max_retries=Retry(total=5, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))),
    )
    return session


def download_zip_tail(url, start, destination):
    size = get_hf_file_metadata(url, token=False).size
    if size is None or size <= start:
        raise ValueError("Invalid archive length for mask suffix")
    span = 32 << 20

    def write_range(bounds):
        first, end = bounds
        headers = {"Range": f"bytes={first}-{end - 1}"}
        expected = f"bytes {first}-{end - 1}/{size}"
        with http_session() as session, session.get(url, headers=headers, stream=True, timeout=(15, 180)) as response:
            response.raise_for_status()
            if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError("Server returned the wrong archive range")
            offset = first
            for chunk in response.iter_content(chunk_size=4 << 20):
                count = os.pwrite(stream.fileno(), chunk, offset)
                if count != len(chunk):
                    raise OSError("Short write while saving the LIDC mask archive")
                offset += count
            if offset != end:
                raise OSError("Incomplete LIDC mask archive range")

    with destination.open("wb") as stream:
        stream.truncate(size)
        ranges = ((i, min(i + span, size)) for i in range(start, size, span))
        with ThreadPoolExecutor(max_workers=12) as pool:
            list(pool.map(write_range, ranges))


class TrainingAudit:
    def __init__(self, manifests):
        pairs = defaultdict(set)
        only_phash = set()
        self.texts = set()
        self.ids = set()
        self.patients = set()
        self.manifests = {}
        for path in manifests:
            raw = path.read_bytes()
            self.manifests[str(path.resolve())] = sha256(raw).hexdigest()
            for line in raw.splitlines():
                row = json.loads(line)
                self.ids.update(str(row[key]) for key in ("image_id", "id", "study_id") if row.get(key))
                if row.get("patient_id") and row.get("source"):
                    self.patients.add((row["source"], str(row["patient_id"])))
                for key in ("text_long", "text_short", "text", "report"):
                    if row.get(key):
                        self.texts.add(normalized(row[key]))
                for prefix in ("", "source_"):
                    phash = row.get(f"{prefix}phash")
                    dhash = row.get(f"{prefix}dhash") or row.get("dhash")
                    if phash and dhash:
                        pairs[int(phash, 16)].add(int(dhash, 16))
                    elif phash:
                        only_phash.add(int(phash, 16))
        self.pairs = pairs
        self.phash = HashIndex(pairs, radius=5)
        self.only_phash = HashIndex(only_phash, radius=2)

    def matches(self, image):
        phash = int(str(imagehash.phash(image)), 16)
        if self.only_phash.matches(phash):
            return True
        dhash = int(str(imagehash.dhash(image)), 16)
        return any(
            (phash ^ candidate).bit_count() <= self.phash.radius
            and any((dhash ^ other).bit_count() <= 5 for other in self.pairs[candidate])
            for block, key in self.phash.keys(phash)
            for candidate in block.get(key, ())
        )


class DatasetBuild:
    def __init__(self, name, output, scratch, audit, *, reuse_lidc=False, lidc_existing_only=False, mask_archive=None):
        self.name = name
        self.repo, self.revision, self.split = SOURCES[name]
        self.output = output
        self.scratch = scratch
        self.reuse_lidc = reuse_lidc or lidc_existing_only
        self.lidc_existing_only = lidc_existing_only
        self.mask_archive = mask_archive
        self.audit = audit
        self.files = []
        self.rejected = Counter()

    def download(self, name):
        return Path(
            hf_hub_download(self.repo, name, repo_type="dataset", revision=self.revision, local_dir=self.scratch)
        )

    def parquet(self, name, path=None, columns=None):
        self.files.append(name)
        path = path or self.download(name)
        try:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=8, columns=columns):
                yield from batch.to_pylist()
        finally:
            path.unlink()

    def save_image(self, image_id, data, report=None, patient=None):
        if image_id in self.audit.ids or (self.name, str(patient)) in self.audit.patients:
            self.rejected["training_identity"] += 1
            return None
        if report and normalized(report) in self.audit.texts:
            self.rejected["training_report"] += 1
            return None
        with Image.open(BytesIO(data)) as original:
            image = ImageOps.exif_transpose(original)
            if image.mode in ("I", "I;16", "I;16B"):
                pixels = np.asarray(image, dtype=np.float32)
                span = float(np.ptp(pixels))
                image = Image.fromarray(((pixels - pixels.min()) * (255 / max(span, 1))).astype(np.uint8))
            image = image.convert("RGB")
            if self.audit.matches(image):
                self.rejected["training_perceptual_hash"] += 1
                return None
            image.thumbnail((768, 768), Image.Resampling.LANCZOS)
            if self.audit.matches(image):
                self.rejected["training_resized_perceptual_hash"] += 1
                return None
            jpeg = BytesIO()
            image.save(jpeg, format="JPEG", quality=92)
            jpeg.seek(0)
            with Image.open(jpeg) as decoded:
                if self.audit.matches(decoded):
                    self.rejected["training_jpeg_perceptual_hash"] += 1
                    return None
            relative = Path(self.name) / "images" / f"{image_id}.jpg"
            path = self.output / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(jpeg.getbuffer())
        return str(relative)

    def chexpert(self):
        rows = []
        source_rows = list(self.parquet("data/validation-00000-of-00001.parquet"))
        if len(source_rows) != 234:
            raise ValueError(f"Expected 234 CheXpert images, got {len(source_rows)}")
        for idx, row in enumerate(source_rows):
            parts = row["Path"].split("/")
            patient = next(part for part in parts if part.startswith("patient"))
            image = self.save_image(f"{idx:04d}", row["image"]["bytes"], patient=patient)
            if image:
                labels = {key: {0: None, 1: None, 2: 0, 3: 1}[row[key]] for key in CHEXPERT_14}
                rows.append({"id": row["Path"], "patient_id": patient, "image": image, "labels": labels})
        return rows, {
            "label_sets": {"all": CHEXPERT_14, "competition": CHEXPERT_5},
            "uncertain_and_unlabeled": "excluded per label",
        }

    def iu_xray(self):
        rows = []
        seen_reports, seen_images = set(), set()
        for idx, row in enumerate(self.parquet("data/test-00000-of-00001.parquet")):
            report = row["report"]
            key = normalized(report)
            data = row["image"]["bytes"]
            digest = sha256(data).hexdigest()
            if not key or key in seen_reports or digest in seen_images:
                self.rejected["empty_or_duplicate_report_or_image"] += 1
                continue
            image = self.save_image(f"{idx:04d}", data, report)
            if image:
                rows.append(
                    {
                        "id": f"iu-{idx:04d}",
                        "image": image,
                        "report": report,
                        "findings": row["findings"],
                        "impression": row["impression"],
                    }
                )
                seen_reports.add(key)
                seen_images.add(digest)
        if idx != 568:
            raise ValueError(f"Expected 569 IU-Xray test rows, got {idx + 1}")
        return rows, {"deduplication": "normalized report and image SHA-256, first retained row"}

    def vindr_cxr(self):
        self.files.append("test.csv")
        with self.download("test.csv").open(newline="") as stream:
            annotations = defaultdict(set)
            for row in csv.DictReader(stream):
                annotations[row["image_id"]].add(row["class_name"].strip())
        files = HfApi().list_repo_files(self.repo, repo_type="dataset", revision=self.revision)
        names = {Path(file).stem: file for file in files if file.endswith(".png")}
        if len(names) != 3000 or names.keys() != annotations.keys():
            raise ValueError("VinDr test.csv does not match the 3,000 PNGs")
        self.files.extend(sorted(names.values()))

        def process(item):
            image_id, name = item
            url = hf_hub_url(self.repo, name, repo_type="dataset", revision=self.revision)
            with http_session() as session, session.get(url, timeout=(15, 90)) as response:
                response.raise_for_status()
                return image_id, self.save_image(image_id, response.content)

        with ThreadPoolExecutor(max_workers=24) as pool:
            images = [(key, image) for key, image in pool.map(process, sorted(names.items())) if image]
        counts = Counter(label for key, _ in images for label in annotations[key])
        labels = sorted(label for label, count in counts.items() if count >= 20 and label.casefold() != "no finding")
        return [
            {"id": key, "image": image, "labels": {label: int(label in annotations[key]) for label in labels}}
            for key, image in images
        ], {"label_sets": {"all": labels}, "minimum_positives": 20, "original_images": 3000}

    def padchest_gr(self):
        studies = {}
        names = [f"data/test/test-{i:05d}-of-00040.parquet" for i in range(40)]
        with ThreadPoolExecutor(max_workers=6) as pool:
            for offset in range(0, len(names), 6):
                batch = names[offset : offset + 6]
                for name, path in zip(batch, pool.map(self.download, batch), strict=True):
                    for row in self.parquet(name, path, columns=["image", "PatientID", "sentence_en"]):
                        data = row["image"]
                        if not data:
                            self.rejected["missing_current_image"] += 1
                            continue
                        digest = sha256(data).hexdigest()
                        if digest not in studies:
                            image = self.save_image(digest, data, patient=row["PatientID"])
                            studies[digest] = (image, row["PatientID"], {})
                        sentence = row["sentence_en"]
                        if sentence and normalized(sentence):
                            studies[digest][2][normalized(sentence)] = sentence.strip()
        rows = []
        seen = set()
        for digest, (image, patient, sentences) in studies.items():
            report = " ".join(sentences.values())
            key = normalized(report)
            if not image or not key or key in seen or key in self.audit.texts or len(rows) == 1500:
                if image:
                    (self.output / image).unlink()
                self.rejected["duplicate_empty_excluded_or_over_limit_study"] += 1
                continue
            seen.add(key)
            rows.append({"id": digest, "image": image, "patient_id": patient, "report_en": report})
        return rows, {
            "language": "en",
            "report_unit": "unique English sentences grouped by image SHA-256 in physical shard order",
            "source": "Hugging Face English mirror physical test Parquets. Official BIMCV bilingual release requires an access request.",
            "access_request": "https://bimcv.cipf.es/bimcv-projects/padchest-gr/",
        }

    def lidc_idri(self):
        from remotezip import RemoteZip  # noqa: PLC0415

        patients = set()
        buckets = Counter()
        rng = random.Random(42)
        per_stratum = 44 if self.lidc_existing_only else 48
        limits = dict.fromkeys(("no_nodule", "under_8_mm", "at_least_8_mm"), per_stratum)
        urls = {}
        image_parts = {}
        mask_parts = {}
        for part in range(1, 9):
            name = f"data-part{part:03d}.zip"
            self.files.append(name)
            urls[part] = hf_hub_url(self.repo, name, repo_type="dataset", revision=self.revision)

        def list_zip(url):
            with http_session() as session, RemoteZip(url, session=session, timeout=(15, 90)) as archive:
                return archive.infolist()

        with ThreadPoolExecutor(max_workers=8) as pool:
            inventories = list(pool.map(list_zip, urls.values()))
        for part, entries in enumerate(inventories, start=1):
            for entry in entries:
                series = Path(entry.filename).name.removesuffix(".nii.gz")
                if entry.filename.startswith("Images/") and entry.filename.endswith(".nii.gz"):
                    image_parts[series] = part, entry.filename
                if entry.filename.startswith("Masks/") and entry.filename.endswith(".nii.gz"):
                    mask_parts[series] = part, entry
        if image_parts.keys() != mask_parts.keys():
            raise ValueError("LIDC image and mask series differ")
        if len({part for part, _ in mask_parts.values()}) != 1:
            raise ValueError("Unexpected LIDC mask archive layout")
        mask_part = next(iter(mask_parts.values()))[0]
        first_mask_offset = min(entry.header_offset for _, entry in mask_parts.values())
        mask_zip = self.mask_archive or self.scratch / "mask-tail.zip"
        if self.mask_archive is None:
            download_zip_tail(urls[mask_part], first_mask_offset, mask_zip)

        candidates = sorted(image_parts)
        rng.shuffle(candidates)
        selected = defaultdict(list)
        local = self.scratch / "mask.nii.gz"
        try:
            with zipfile.ZipFile(mask_zip) as archive:
                for series in candidates:
                    patient = re.search(r"LIDC-IDRI-\d{4}", series, re.I)
                    if patient is None:
                        raise ValueError(f"Unknown LIDC patient ID format: {series}")
                    patient = patient.group(0)
                    if patient in patients or patient in self.audit.ids or series in self.audit.ids:
                        continue
                    if self.lidc_existing_only:
                        existing = self.output / self.name / "volumes" / f"{series}.npz"
                        if reusable_lidc_frames(existing) is None:
                            continue
                    with archive.open(mask_parts[series][1].filename) as source, local.open("wb") as target:
                        shutil.copyfileobj(source, target)
                    diameter = mask_extent(nib.load(local))
                    bucket = "no_nodule" if not diameter else "under_8_mm" if diameter < 8 else "at_least_8_mm"
                    if buckets[bucket] >= limits[bucket]:
                        continue
                    part, member = image_parts[series]
                    selected[part].append((series, patient, member, diameter, bucket))
                    patients.add(patient)
                    buckets[bucket] += 1
                    if len(patients) == sum(limits.values()):
                        break
        finally:
            if self.mask_archive is None:
                mask_zip.unlink()
            local.unlink(missing_ok=True)
        logger.info("LIDC mask strata %s", dict(buckets))
        if self.lidc_existing_only and any(buckets[name] != per_stratum for name in limits):
            raise ValueError(f"Existing LIDC assets do not support {per_stratum} scans per stratum: {buckets}")

        def extract(item):
            part, cases = item
            output = []
            local = self.scratch / f"scan-{cases[0][0]}.nii.gz"
            with ExitStack() as context:
                archive = None
                for series, patient, member, diameter, bucket in cases:
                    relative = Path(self.name) / "volumes" / f"{series}.npz"
                    target = self.output / relative
                    frames = reusable_lidc_frames(target) if self.reuse_lidc else None
                    if frames is None:
                        if self.lidc_existing_only:
                            raise ValueError(f"Selected LIDC asset failed validation: {target.name}")
                        if archive is None:
                            session = context.enter_context(http_session())
                            archive = context.enter_context(RemoteZip(urls[part], session=session, timeout=(15, 180)))
                        with archive.open(member) as source, local.open("wb") as output_stream:
                            shutil.copyfileobj(source, output_stream)
                        try:
                            frames = ct_frames(local)
                        finally:
                            local.unlink()
                        if frames is None:
                            self.rejected["insufficient_axial_slices"] += 1
                            continue
                        target.parent.mkdir(parents=True, exist_ok=True)
                        stage = target.with_suffix(f".{os.getpid()}.tmp")
                        with stage.open("wb") as stream:
                            np.savez_compressed(stream, frames=frames)
                        stage.replace(target)
                    output.append(
                        {
                            "id": series,
                            "patient_id": patient,
                            "volume_path": str(relative),
                            "bucket": bucket,
                            "max_axis_extent_mm": diameter,
                            "labels": dict(zip(LIDC_LABELS, (int(diameter > 0), int(diameter >= 8)), strict=True)),
                        }
                    )
            return output

        jobs = []
        for part, cases in sorted(selected.items()):
            chunk_size = 1 if self.reuse_lidc else (len(cases) + 2) // 3
            jobs.extend((part, cases[i : i + chunk_size]) for i in range(0, len(cases), chunk_size))
        with ThreadPoolExecutor(max_workers=24) as pool:
            rows = [row for part in pool.map(extract, jobs) for row in part]
        buckets = Counter(row["bucket"] for row in rows)
        if len(rows) < 120:
            raise ValueError(f"Only {len(rows)} LIDC samples collected: {buckets}")
        return rows, {
            "label_sets": {"all": LIDC_LABELS},
            "buckets": buckets,
            "frame_shape": FRAME_SHAPE,
            "windows_hu": WINDOWS,
            "size_metric": "longest axis-aligned component extent in mm",
            "selection_seed": 42,
            "selection": "seeded per-stratum sample of verified converted assets after archive transfer delays"
            if self.lidc_existing_only
            else "seeded per-stratum sample of the pinned collection",
            "license": "CC BY 3.0",
            "malignancy": "unavailable in Lite masks",
        }

    def run(self):
        rows, metadata = getattr(self, self.name)()
        if not rows:
            raise ValueError(f"{self.name} produced no evaluation rows")
        path = self.output / f"{self.name}.jsonl"
        staged = path.with_suffix(".tmp")
        with staged.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        staged.replace(path)
        keys = rows[0].get("labels", {})
        counts = {
            key: {
                "positive": sum(row["labels"][key] == 1 for row in rows),
                "negative": sum(row["labels"][key] == 0 for row in rows),
                "unknown": sum(row["labels"][key] is None for row in rows),
            }
            for key in keys
        }
        stats = dict(
            repo=self.repo,
            revision=self.revision,
            split=self.split,
            files=self.files,
            count=len(rows),
            rejected=dict(self.rejected),
            label_distribution=counts,
            training_manifests_sha256=self.audit.manifests,
            **metadata,
        )
        write_json(self.output / f"{self.name}.stats.json", stats)
        logger.info("%s: %d rows, %s excluded", self.name, len(rows), self.rejected)
        return stats


def reusable_lidc_frames(path):
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as archive:
                frames = archive["frames"]
            if frames.shape == FRAME_SHAPE and frames.dtype == np.uint8:
                return frames
        except (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile):
            pass
    return None


def mask_extent(mask):
    data = np.asarray(mask.dataobj) > 0
    if not data.any():
        return 0.0
    limits = [np.flatnonzero(data.any(axis=tuple(i for i in range(3) if i != axis))) for axis in range(3)]
    crop = tuple(slice(indices[0], indices[-1] + 1) for indices in limits)
    bounds = ndimage.find_objects(ndimage.label(data[crop])[0])
    zooms = mask.header.get_zooms()[:3]
    extent = max(
        (max((axis.stop - axis.start) * zoom for axis, zoom in zip(box, zooms, strict=True)) for box in bounds if box),
        default=0.0,
    )
    return float(extent)


def ct_frames(path):
    raw = np.asarray(nib.as_closest_canonical(nib.load(path)).dataobj)
    indices = np.rint(np.linspace(0.1, 0.9, FRAME_SHAPE[0]) * (raw.shape[2] - 1)).astype(int)
    if len(set(indices)) != FRAME_SHAPE[0]:
        return None
    frames = np.empty(FRAME_SHAPE, dtype=np.uint8)
    for frame, z in enumerate(indices):
        hu = raw[:, :, z].T[::-1].astype(np.float32)
        if not np.isfinite(hu).all():
            raise ValueError(f"Nonfinite HU at axial slice {z}")
        for channel, (_, low, high) in enumerate(WINDOWS):
            window = np.clip((hu - low) * (255.0 / (high - low)), 0, 255)
            resized = cv2.resize(window, FRAME_SHAPE[2:][::-1], interpolation=cv2.INTER_AREA)
            frames[frame, channel] = np.rint(resized).astype(np.uint8)
    return frames


def save_stats(output, audit, results, failures):
    for name in SOURCES.keys() - results.keys() - failures.keys():
        path = output / f"{name}.stats.json"
        if path.exists():
            cached = json.loads(path.read_text())
            if cached.get("training_manifests_sha256") == audit.manifests:
                results[name] = cached
    write_json(
        output / "stats.json",
        {
            "datasets": results,
            "failures": failures,
            "pending": sorted(SOURCES.keys() - results.keys() - failures.keys()),
            "training_overlap_audit": {
                "manifests_sha256": audit.manifests,
                "paired_phash_and_dhash_hamming_radius": 5,
                "unpaired_phash_hamming_radius": 2,
                "checks": [
                    "available source identifiers",
                    "exact normalized report",
                    "original, resized, and finalized JPEG image hashes",
                ],
                "scope": "Listed Radstral training manifests. LIDC uses independent LIDC-IDRI instead of CT-RATE.",
            },
        },
    )


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ood-dir", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, action="append", required=True)
    parser.add_argument("--datasets", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument(
        "--reuse-lidc-volumes",
        action="store_true",
        help="Reuse valid NPZ assets from an interrupted build at the same LIDC revision.",
    )
    parser.add_argument(
        "--lidc-existing-only",
        action="store_true",
        help="Build a balanced 132-series cohort from valid converted LIDC assets.",
    )
    parser.add_argument(
        "--lidc-mask-archive", type=Path, help="Reuse a previously downloaded LIDC mask ZIP or sparse mask suffix."
    )
    args = parser.parse_args()
    args.ood_dir.mkdir(parents=True, exist_ok=True)
    audit = TrainingAudit(args.train_manifest)

    def build(name):
        with tempfile.TemporaryDirectory(prefix=f".external-{name}-", dir=args.ood_dir.resolve().parent) as tmp:
            return DatasetBuild(
                name,
                args.ood_dir,
                Path(tmp),
                audit,
                reuse_lidc=args.reuse_lidc_volumes,
                lidc_existing_only=args.lidc_existing_only,
                mask_archive=args.lidc_mask_archive,
            ).run()

    results = {}
    failures = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(build, name): name for name in args.datasets}
        for future in as_completed(futures):
            name = futures[future]
            try:
                results[name] = future.result()
            except Exception as error:
                failures[name] = str(error)
                logger.exception("Build failed for %s", name)
    save_stats(args.ood_dir, audit, results, failures)
    if failures:
        raise RuntimeError(f"Dataset builds failed: {sorted(failures)}")


if __name__ == "__main__":
    main()
