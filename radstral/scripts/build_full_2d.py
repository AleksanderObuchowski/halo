#!/usr/bin/env python3
"""Build the full 2D dataset on CPU into data/full_2d and verify zero train/eval overlap.

Build order from a clean checkout:
  1. python radstral/scripts/build_pilot_2d.py   # builds data/pilot_2d (NIH14 + ROCOv2; optional ChestX-Det/GRAZPEDWRI/FracAtlas via RADSTRAL_SUPPLEMENTARY_POOL)
  2. python radstral/scripts/build_full_2d.py    # builds data/full_2d (adds ReXGradient-160K if HF_TOKEN has access, expands NIH14/ROCOv2 + 60k RadDelta pairs)
Public 2D training images (including ChestX-Det, GRAZPEDWRI-DX, FracAtlas) are also directly downloadable from
https://huggingface.co/datasets/AleksanderObuchowski/Radstral-Train-Public.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import json
import random
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from itertools import combinations
from pathlib import Path
from threading import Event, Thread

import build_pilot_2d as pilot
import imagehash
import numpy as np
import pyarrow.parquet as pq
import requests
from huggingface_hub import get_token
from PIL import Image, ImageOps

REX = "rajpurkarlab/ReXGradient-160K"
REX_REVISION = "b9277dd929190931f5a8b6ae19f3e3c8aae2f1f7"
REX_BASE = f"https://huggingface.co/datasets/{REX}/resolve/{REX_REVISION}"


def _resolve_hf_token() -> str:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        token = get_token()
    if not token:
        raise RuntimeError(
            "HuggingFace token required to download gated ReXGradient-160K. Set HF_TOKEN or run `hf auth login`."
        )
    return token.strip()


PILOT = pilot.ROOT / "data/pilot_2d"
CXR_CLASSES = pilot.CLASSES
FRONTAL = {"PA", "AP", "AP PORTABLE", "AP SUPINE", "FRONTAL"}
EVAL_FILES = ("eval_nih14", "eval_rocov2", "eval_delta_pairs", "eval_rexgradient")
HASH_FIELDS = ("phash", "source_phash", "dhash", "source_dhash")


class HashIndex:
    """An exact Hamming lookup. At radius r, at least one of r+1 blocks agrees."""

    def __init__(self, values, radius=5):
        self.radius = radius
        self.slices = [(i * 64 // (radius + 1), (i + 1) * 64 // (radius + 1)) for i in range(radius + 1)]
        self.blocks = [defaultdict(list) for _ in self.slices]
        for value in set(values):
            for block, key in self.keys(value):
                block[key].append(value)

    def keys(self, value):
        for block, (lo, hi) in zip(self.blocks, self.slices, strict=False):
            yield block, (value >> lo) & ((1 << (hi - lo)) - 1)

    def matches(self, value):
        for block, key in self.keys(value):
            if any((value ^ other).bit_count() <= self.radius for other in block.get(key, ())):
                return True
        return False


def hash_values(row, name):
    return [int(row[field], 16) for field in (name, f"source_{name}") if row.get(field)]


def image_hashes(image, prefix=""):
    return {f"{prefix}phash": str(imagehash.phash(image)), f"{prefix}dhash": str(imagehash.dhash(image))}


def identities(row):
    return {str(row[key]).strip() for key in ("patient_id",) if row.get(key) is not None}


class Holdout:
    def __init__(self, rows):
        self.patients = set().union(*(identities(row) for row in rows))
        self.ids = {row["id"] for row in rows}
        self.groups = {row["group"] for row in rows}
        self.hashes = {
            name: {value for row in rows for value in hash_values(row, name)} for name in ("phash", "dhash")
        }
        self.indices = {name: HashIndex(values) for name, values in self.hashes.items()}

    def identity_match(self, row):
        return bool(self.patients & identities(row) or row["id"] in self.ids or row["group"] in self.groups)

    def hash_match(self, row):
        return any(index.matches(value) for name, index in self.indices.items() for value in hash_values(row, name))


def render(stage, holdout, record, source):
    if holdout and holdout.identity_match(record):
        return None, "eval_identity"
    if source is None:
        return None, "unreadable_image"
    try:
        with Image.open(BytesIO(source) if isinstance(source, bytes) else source) as original:
            image = ImageOps.exif_transpose(original)
            if image.mode.startswith("I;16") or image.mode == "I":
                pixels = np.asarray(image)
                ceiling = int(pixels.max())
                if ceiling > 255:
                    pixels = np.clip(pixels * (255.0 / ceiling), 0, 255)
                image = Image.fromarray(pixels.astype(np.uint8))
            image = image.convert("RGB")
        record.update(image_hashes(image, "source_"))
        image.thumbnail((512, 512), Image.Resampling.LANCZOS)
        output = BytesIO()
        image.save(output, "JPEG", quality=90)
        with Image.open(output) as saved:
            record.update(image_hashes(saved))
    except (OSError, ValueError, Image.DecompressionBombError):
        return None, "unreadable_image"
    if holdout and holdout.hash_match(record):
        return None, "eval_image_hash"
    record["image"] = f"images/{record['source']}/{record['image_id']}.jpg"
    (stage / record["image"]).write_bytes(output.getvalue())
    return record, None


def copy_pilot(stage):
    evaluation = []
    for name in EVAL_FILES[:-1]:
        shutil.copyfile(PILOT / f"{name}.jsonl", stage / f"{name}.jsonl")
        if name == "eval_delta_pairs":
            continue
        for row in pilot.read_jsonl(stage / f"{name}.jsonl"):
            path = stage / row["image"]
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(PILOT / row["image"], path)
            # Add the available JPEG dHash to the in-memory holdout without
            # changing the pilot data or the copied manifest.
            with Image.open(path) as image:
                row.setdefault("dhash", str(imagehash.dhash(image)))
            evaluation.append(row)
    return evaluation


PATTERNS = (
    r"atelectas\w*",
    r"cardiomegal\w*|enlarged (?:heart|cardiac silhouette)",
    r"consolidat\w*|airspace disease",
    r"(?:pulmonary|interstitial|alveolar) edema|edema",
    r"(?:pleural )?effusions?",
    r"emphysem\w*",
    r"(?:pulmonary |interstitial )?fibrosis|fibrotic changes?",
    r"(?:hiatal |diaphragmatic )?hernias?",
    r"(?:pulmonary |airspace )?infiltrat\w*",
    r"(?:(?:pulmonary|lung|hilar|mediastinal) )?mass(?:es)?",
    r"(?:pulmonary |lung )?nodul(?:e|es|ar opacit(?:y|ies))",
    r"pleural thicken\w*",
    r"pneumoni(?:a|as)",
    r"pneumothora(?:x|ces|xes)",
)
MENTIONS = re.compile(
    "|".join(f"(?P<{label}>\\b(?:{pattern})\\b)" for label, pattern in zip(CXR_CLASSES, PATTERNS, strict=False)), re.I
)
BOUNDARY = re.compile(r"[.;:\n]|\b(?:but|however|although|except|whereas|with)\b", re.I)
NEGATION = re.compile(
    r"\b(?:no(?! (?:change|interval|significant change|increase|decrease)\b)|without|"
    r"negative for|resolved|absent|free of|clear of|resolution of|"
    r"no evidence of|no longer (?:seen|present)|not (?:seen|present|demonstrated))\b",
    re.I,
)
UNCERTAIN = re.compile(
    r"\b(?:cannot (?:exclude|rule out)|difficult to exclude|possible|possibly|questionable|"
    r"suspect(?:ed)?|may represent|could represent|concerning for|versus|vs\.?)\b",
    re.I,
)
POST_NEG = re.compile(
    r"^\s+(?:(?:is|are|has|have)\s+)?(?:resolved|absent|not (?:seen|present|identified|"
    r"demonstrated)|no longer (?:seen|present))\b",
    re.I,
)
NORMAL = re.compile(
    r"\b(?:normal chest(?: radiograph| x-ray)?|no acute cardiopulmonary "
    r"(?:abnormalit(?:y|ies)|disease|process|findings)|no active cardiopulmonary disease)\b",
    re.I,
)


def assertions(findings, impression):
    present, absent, uncertain = set(), set(), set()
    for section in (findings, impression):
        for clause in BOUNDARY.split(section):
            for match in MENTIONS.finditer(clause):
                prefix = clause[: match.start()]
                suffix = clause[match.end() :]
                if UNCERTAIN.search(prefix) or re.match(r"\s+(?:cannot be excluded|is possible)\b", suffix, re.I):
                    uncertain.add(match.lastgroup)
                elif NEGATION.search(prefix) or POST_NEG.match(suffix):
                    absent.add(match.lastgroup)
                else:
                    present.add(match.lastgroup)
    # Contradictory or uncertain reports do not establish an absent finding.
    return sorted(present - absent), sorted(absent - present - uncertain), present | uncertain


def counterfactual(pos, neg, selector):
    if pos:
        flipped = pos[selector % len(pos)]
        others = [label for label in pos if label != flipped]
        denial = f"No evidence of {pilot.phrase([flipped])}."
        return f"The radiograph shows {pilot.phrase(others)}. {denial}" if others else denial
    if neg:
        return f"The radiograph demonstrates {pilot.phrase([neg[selector % len(neg)]])}."
    return None


def rex_members(session):
    for split, stem in (("validation", "valid"), ("train", "train")):
        response = session.get(f"{REX_BASE}/metadata/{stem}_metadata_view_position.json", timeout=(20, 180))
        response.raise_for_status()
        for row in response.json().values():
            findings = (row["Findings"] or "").strip()
            impression = (row["Impression"] or "").strip()
            if not (findings and impression and row["PatientID"] and row["StudyInstanceUid"]):
                continue
            views = [
                (path, view.upper().strip())
                for path, view in zip(row["ImagePath"], row["ImageViewPosition"], strict=True)
                if path and view
            ]
            if split == "validation":
                views = [(path, view) for path, view in views if view in FRONTAL]
            if not views:
                continue
            yield split, row["PatientID"], row["StudyInstanceUid"], findings, impression, views


def rex_key(path):
    parts = Path(path).parts
    root = parts.index("deid_png")
    return parts[root + 1], parts[root + 4], parts[-1]


def rex_candidates(session):
    by_member = {}
    counts = Counter()
    for split, patient, study, findings, impression, views in rex_members(session):
        path, view = min(views, key=lambda item: (item[1] not in FRONTAL, item))
        image_id = sha256(f"{patient}/{study}".encode()).hexdigest()[:32]
        pos, neg, suspected = assertions(findings, impression)
        explicit_normal = bool(NORMAL.search(impression)) and not suspected
        record = {
            "id": f"rexgradient:{image_id}",
            "image_id": image_id,
            "source": "rexgradient",
            "source_split": split,
            "patient_id": patient,
            "study_id": study,
            "group": f"rexgradient:{patient}",
            "modality": "radiograph",
            "view": view,
            "pos_labels": pos,
            "neg_labels": neg,
            "known_ontology": "cxr14_rex",
            "text_long": f"Findings: {findings}\nImpression: {impression}",
            "text_short": impression,
            "hard_neg_text": (
                counterfactual(pos, neg, int(image_id, 16))
                or ("The radiograph shows acute pulmonary edema." if explicit_normal else None)
            ),
            "explicit_normal": explicit_normal,
        }
        if split == "train" and record["hard_neg_text"] is None:
            continue
        key = rex_key(path)
        if key in by_member:
            raise ValueError(f"Duplicate ReXGradient image metadata for {key}")
        by_member[key] = record
        counts[split] += 1
    print(f"Eligible ReXGradient studies by official split: {dict(counts)}", flush=True)  # noqa: T201
    return by_member


def archive_ranges():
    part_sizes = [15_496_275_782] * 9 + [15_496_275_784]
    span = 64 * 2**20
    for part, size in enumerate(part_sizes):
        for start in range(0, size, span):
            yield part, start, min(size, start + span) - 1


def fetch_range(headers, part, start, end, stop):
    url = f"{REX_BASE}/deid_png.part{part:02d}"
    payload = bytearray()
    for attempt in range(5):
        if stop.is_set():
            return payload
        offset = start + len(payload)
        try:
            with requests.get(
                url, headers={**headers, "Range": f"bytes={offset}-{end}"}, stream=True, timeout=(15, 45)
            ) as response:
                response.raise_for_status()
                expected = f"bytes {offset}-{end}/"
                if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(expected):
                    raise OSError(f"Invalid ReXGradient byte range for part {part:02d}")
                for chunk in response.iter_content(chunk_size=2**20):
                    if stop.is_set():
                        return payload
                    payload.extend(chunk)
            if len(payload) == end - start + 1:
                return payload
        except requests.RequestException:
            if len(payload) == end - start + 1:
                return payload
            if attempt == 4:
                raise
        stop.wait(2**attempt)
    raise OSError(f"Incomplete ReXGradient byte range for part {part:02d}")


def stream_archive(headers, sink, stop, errors, transfers):
    """Prefetch bounded HTTP byte ranges and deliver them in archive order."""
    ranges = iter(archive_ranges())
    pending = deque()
    try:
        with sink, ThreadPoolExecutor(max_workers=transfers) as readers:

            def submit():
                location = next(ranges, None)
                if location is not None:
                    pending.append((location, readers.submit(fetch_range, headers, *location, stop)))

            for _ in range(transfers):
                submit()
            try:
                while pending and not stop.is_set():
                    (part, start, _), future = pending.popleft()
                    payload = future.result()
                    submit()
                    if stop.is_set():
                        break
                    if start == 0:
                        print(f"Streaming ReXGradient archive part {part:02d}", flush=True)  # noqa: T201
                    sink.write(payload)
            finally:
                stop.set()
                for _, future in pending:
                    future.cancel()
    except BrokenPipeError:
        # The consumer closes the pipe after attaining both study targets.
        pass
    except Exception as error:
        errors.append(error)


def build_rex(stage, executor, counts, eval_target, train_target, transfers=8):
    with requests.Session() as session:
        session.headers["Authorization"] = "Bearer " + _resolve_hf_token()
        candidates = rex_candidates(session)
        stop, errors = Event(), []
        proc = subprocess.Popen(["zstd", "-qdc"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        producer = Thread(
            target=stream_archive, args=(dict(session.headers), proc.stdin, stop, errors, transfers), daemon=True
        )
        producer.start()
        pending = deque()
        evaluation, train = [], []
        seen_studies = set()
        queued_studies = set()
        matched = Counter()

        def collect():
            record, reason = pending.popleft().result()
            if record is None:
                counts[reason] += 1
                return
            rows, limit = (
                (evaluation, eval_target) if record["source_split"] == "validation" else (train, train_target)
            )
            if len(rows) == limit or record["study_id"] in seen_studies:
                (stage / record["image"]).unlink()
                return
            rows.append(record)
            seen_studies.add(record["study_id"])
            if len(rows) % 5000 == 0 or len(rows) == limit:
                print(f"ReXGradient {record['source_split']}: {len(rows):,} encoded", flush=True)  # noqa: T201

        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|", bufsize=2**20) as archive:
                for member in archive:
                    if not member.isfile() or not member.name.endswith(".png"):
                        continue
                    key = rex_key(member.name)
                    record = candidates.pop(key, None)
                    if record is None:
                        continue
                    split = record["source_split"]
                    matched[split] += 1
                    if record["study_id"] in queued_studies:
                        continue
                    if (
                        split == "validation"
                        and len(evaluation) < eval_target
                        or split == "train"
                        and len(train) < train_target
                    ):
                        queued_studies.add(record["study_id"])
                        # Hold a small bounded queue of PNGs while CPU workers encode.
                        pending.append(
                            executor.submit(render, stage, None, record, archive.extractfile(member).read())
                        )
                    if len(pending) >= 16:
                        collect()
                    if len(evaluation) >= eval_target and len(train) >= train_target:
                        break
                while pending:
                    collect()
        finally:
            stop.set()
            proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
            producer.join()
    if errors:
        raise RuntimeError("ReXGradient archive download failed") from errors[0]
    print(f"ReXGradient archive matches: {dict(matched)}", flush=True)  # noqa: T201
    if len(evaluation) != eval_target or len(train) < train_target:
        raise RuntimeError(f"ReXGradient archive yielded {len(evaluation)} eval and {len(train)} train images")
    return evaluation, train


def nih_record(row):
    record = pilot.nih_record(row, "train")
    selector = int.from_bytes(sha256(record["image_id"].encode()).digest()[:4])
    pos = record["pos_labels"]
    if pos:
        findings = pilot.phrase(pos)
        record["text_long"] = (
            f"On this chest radiograph, the findings include {findings}.",
            f"Chest radiographic findings include {findings}.",
            f"Review of the chest radiograph demonstrates {findings}.",
            f"The chest radiograph is notable for {findings}.",
        )[selector % 4]
        record["text_short"] = (
            findings.capitalize() + ".",
            f"Evidence of {findings}.",
            f"Radiographic findings of {findings}.",
        )[selector % 3]
    else:
        normal = (
            "No acute cardiopulmonary abnormality.",
            "No radiographic evidence of acute chest disease.",
            "Normal chest radiograph.",
            "No abnormal findings on the chest radiograph.",
        )
        record["text_short"] = normal[selector % len(normal)]
        record["text_long"] = f"Chest radiograph reviewed. {record['text_short']}"
    record["hard_neg_text"] = counterfactual(pos, record["neg_labels"], selector)
    return record


def load_shard(stage, holdout, path, source, normal_keys):
    builder = nih_record if source == "nih14" else lambda row: pilot.roco_record(row, "train")
    schema = (
        ["image_id", "patient_id", "labels", "label_names", "fold"]
        if source == "nih14"
        else ["image_id", "caption", "cui"]
    )
    accepted, rejected = [], Counter()
    with pq.ParquetFile(path) as parquet:
        for i in range(parquet.num_row_groups):
            rows = parquet.read_row_group(i, columns=schema).to_pylist()
            candidates = []
            for offset, raw in enumerate(rows):
                if source == "nih14" and not raw["labels"] and raw["image_id"] not in normal_keys:
                    rejected["normal_candidate_cap"] += 1
                    continue
                record = builder(raw)
                if record is None:
                    rejected["modality_or_caption_filter"] += 1
                    continue
                if holdout.identity_match(record):
                    rejected["eval_identity"] += 1
                    continue
                record.setdefault("known_ontology", None)
                candidates.append((offset, record))
            if not candidates:
                continue
            images = parquet.read_row_group(i, columns=["image"])["image"]
            for offset, record in candidates:
                image = images[offset].as_py()
                record, reason = render(stage, holdout, record, image["bytes"] if image else None)
                if record:
                    accepted.append(record)
                else:
                    rejected[reason] += 1
    return accepted, rejected


def build_shards(stage, cache, executor, holdout, repo, total, cap, rejected):
    source = "nih14" if repo == pilot.NIH else "rocov2"
    order = list(range(total))
    rng = random.Random(f"{pilot.SEED}/{source}/full")
    rng.shuffle(order)
    paths = list(executor.map(lambda i: pilot.download(cache, repo, "train", i, total), order))
    normal_keys = set()
    if source == "nih14":
        normal_by_patient, sick_patients, sick = defaultdict(list), set(), 0
        for path in paths:
            with pq.ParquetFile(path) as parquet:
                for batch in parquet.iter_batches(columns=["image_id", "patient_id", "labels"]):
                    for row in batch.to_pylist():
                        if str(row["patient_id"]) in holdout.patients:
                            continue
                        patient = row["patient_id"]
                        if row["labels"]:
                            sick += 1
                            sick_patients.add(patient)
                        else:
                            normal_by_patient[patient].append(row["image_id"])
        normal_only, additional = [], []
        for patient, images in normal_by_patient.items():
            rng.shuffle(images)
            if patient not in sick_patients:
                normal_only.append(images.pop())
            additional.extend(images)
        rng.shuffle(normal_only)
        rng.shuffle(additional)
        normal_order = normal_only + additional
        # Preserve one exam from as many normal-only patients as the cap allows.
        normal_keys = set(normal_order[: sick // 3 + 2000])
        print(  # noqa: T201
            f"NIH train has {sick:,} abnormal and {len(normal_order):,} normal rows "
            f"from {len(sick_patients | normal_by_patient.keys()):,} patients before hash filtering",
            flush=True,
        )
    records, hashes, ids = [], set(), set()
    for start in range(0, len(paths), executor._max_workers):
        batch = paths[start : start + executor._max_workers]
        for path, (rows, counts) in zip(
            batch, executor.map(lambda p: load_shard(stage, holdout, p, source, normal_keys), batch), strict=False
        ):
            rejected.update(counts)
            for record in rows:
                if record["id"] in ids:
                    raise ValueError(f"Duplicate source ID: {record['id']}")
                ids.add(record["id"])
                if cap is not None and len(records) >= cap or source == "rocov2" and record["phash"] in hashes:
                    (stage / record["image"]).unlink()
                    rejected["cap_or_duplicate"] += 1
                    continue
                records.append(record)
                hashes.add(record["phash"])
            print(f"{source}: {len(records):,} kept after {path.name}", flush=True)  # noqa: T201
        if cap is not None and len(records) >= cap:
            break
    if source == "nih14":
        normal_count = sum(bool(row["pos_labels"]) for row in records) // 3
        accepted_normal = {row["image_id"] for row in records if not row["pos_labels"]}
        chosen = set([image for image in normal_order if image in accepted_normal][:normal_count])
        kept = []
        for record in records:
            if record["pos_labels"] or record["image_id"] in chosen:
                kept.append(record)
            else:
                (stage / record["image"]).unlink()
                rejected["normal_cap"] += 1
        records = kept
    return records


def build_local(stage, executor, holdout, removed):
    kept, seen_hashes = [], set()
    for source in pilot.LOCAL_SOURCES:
        candidates = pilot.local_candidates(source)
        for record, _ in candidates:
            record["known_ontology"] = None
        for record, reason in executor.map(lambda item: render(stage, holdout, *item), candidates):
            if record is None:
                removed[source][reason] += 1
            elif len(kept) >= 12000 or record["phash"] in seen_hashes:
                (stage / record["image"]).unlink()
                removed[source]["cap_or_duplicate"] += 1
            else:
                kept.append(record)
                seen_hashes.add(record["phash"])
        print(f"{source}: {sum(row['source'] == source for row in kept):,} kept", flush=True)  # noqa: T201
    return kept


ADDED = (
    "The target radiograph additionally shows {}.",
    "Compared with the reference image, {} is now visible.",
    "The interval findings include {}.",
    "New on the target view: {}.",
)
REMOVED = (
    "The target radiograph no longer shows {}.",
    "On the comparison view, {} is no longer evident.",
    "There is interval resolution of {}.",
    "No longer visible on the target view: {}.",
)


def delta_text(added, removed, rng):
    templates = [(ADDED, added), (REMOVED, removed)]
    return " ".join(rng.choice(options).format(pilot.phrase(labels)) for options, labels in templates if labels)


def delta_pairs(train, holdout):
    buckets = defaultdict(list)
    for row in train:
        if row["source"] not in {"nih14", "rexgradient"} or holdout.identity_match(row):
            continue
        if row["pos_labels"] or row["source"] == "nih14" or row["explicit_normal"]:
            buckets[frozenset(row["pos_labels"])].append(row)
    variants = [frozenset(labels) for size in (1, 2) for labels in combinations(CXR_CLASSES, size)]
    edges = defaultdict(lambda: defaultdict(list))
    for a in buckets:
        for diff in variants:
            b = a ^ diff
            if b not in buckets or (len(a), sorted(a)) >= (len(b), sorted(b)):
                continue
            kind = "sick_vs_sick" if a else "normal_vs_sick"
            edges[kind][tuple(sorted(diff))].append((a, b))
    rng = random.Random("42/full/delta")
    pairs, used = [], set()
    for kind, total in (("sick_vs_sick", 42000), ("normal_vs_sick", 18000)):
        keys = sorted(edges[kind])
        weights = {key: [len(buckets[a]) * len(buckets[b]) for a, b in edges[kind][key]] for key in keys}
        for _ in range(total):
            for _ in range(2000):
                change = rng.choice(keys)
                left, right = rng.choices(edges[kind][change], weights=weights[change])[0]
                a, b = rng.choice(buckets[left]), rng.choice(buckets[right])
                key = (a["id"], b["id"])
                if key in used or identities(a) & identities(b) or a["phash"] == b["phash"]:
                    continue
                used.add(key)
                break
            else:
                raise RuntimeError(f"Ran out of unique {kind} pairs")
            added, removed = sorted(right - left), sorted(left - right)
            if rng.randrange(2):
                a, b, added, removed = b, a, removed, added
            pairs.append(
                {
                    "id": f"raddelta:train:{len(pairs):05d}",
                    "image_a": a["image"],
                    "image_b": b["image"],
                    "pos_a": a["pos_labels"],
                    "pos_b": b["pos_labels"],
                    "added_findings": added,
                    "removed_findings": removed,
                    "delta_text_ab": delta_text(added, removed, rng),
                    "delta_text_ba": delta_text(removed, added, rng),
                    "pair_type": kind,
                }
            )
    rng.shuffle(pairs)
    return pairs


def exact_minimum(train, holdout, name):
    values = {value for row in train for value in hash_values(row, name)}
    eval_values = holdout.hashes[name]
    if not values or not eval_values:
        raise ValueError(f"No {name} values available for distance verification")
    # Search for a distance-six witness. Radius five is already exhaustively
    # excluded by the verifier. Use bounded vectorized chunks if the gap is larger.
    index = HashIndex(eval_values, radius=6)
    if any(map(index.matches, values)):
        return 6
    reference = np.array(list(eval_values), dtype=np.uint64)
    values = np.array(list(values), dtype=np.uint64)
    minimum = 64
    for start in range(0, len(values), 128):
        scores = np.bitwise_count(values[start : start + 128, None] ^ reference)
        minimum = min(minimum, int(scores.min()))
        if minimum == 7:
            break
    return minimum


def verify(stage, train, evaluation, pairs):
    holdout = Holdout(evaluation)
    patients = set().union(*(identities(row) for row in train)) & holdout.patients
    id_hits = sum(holdout.identity_match(row) for row in train)
    hash_hits = sum(holdout.hash_match(row) for row in train)
    if patients or id_hits or hash_hits:
        raise ValueError(f"Leakage found: {len(patients)} patients, {id_hits} identities, {hash_hits} hashes")
    by_path = {row["image"]: row for row in train}
    paths = set(by_path) | {row["image"] for row in evaluation}
    if (
        len(by_path) != len(train)
        or len({row["id"] for row in train + evaluation}) != len(train) + len(evaluation)
        or paths != {path.relative_to(stage).as_posix() for path in (stage / "images").glob("*/*.jpg")}
    ):
        raise ValueError("Manifest IDs or image paths disagree with the output files")
    seen = set()
    for pair in pairs:
        a, b = by_path[pair["image_a"]], by_path[pair["image_b"]]
        left, right = set(a["pos_labels"]), set(b["pos_labels"])
        key = tuple(sorted((a["id"], b["id"])))
        kind = "sick_vs_sick" if left and right else "normal_vs_sick"
        if (
            key in seen
            or identities(a) & identities(b)
            or not 1 <= len(left ^ right) <= 2
            or set(pair["added_findings"]) != right - left
            or set(pair["removed_findings"]) != left - right
            or pair["pair_type"] != kind
            or pair["pos_a"] != a["pos_labels"]
            or pair["pos_b"] != b["pos_labels"]
        ):
            raise ValueError(f"Invalid delta pair {pair['id']}")
        seen.add(key)
    pair_counts = Counter(row["pair_type"] for row in pairs)
    if pair_counts != {"sick_vs_sick": 42000, "normal_vs_sick": 18000}:
        raise ValueError(f"Invalid delta pair counts: {pair_counts}")
    return {
        "train_eval_patient_overlap": len(patients),
        "train_eval_identity_overlap_rows": id_hits,
        "train_eval_near_duplicate_rows": hash_hits,
        "hamming_exclusion_radius": 5,
        "minimum_train_eval_phash_distance": exact_minimum(train, holdout, "phash"),
        "minimum_train_eval_dhash_distance": exact_minimum(train, holdout, "dhash"),
        "train_delta_pairs": len(pairs),
        "train_delta_pairs_by_type": dict(pair_counts),
        "train_delta_pairs_by_source": dict(
            Counter(
                "+".join(sorted((by_path[pair["image_a"]]["source"], by_path[pair["image_b"]]["source"])))
                for pair in pairs
            )
        ),
    }


def build(stage, cache, executor):
    started = time.monotonic()
    stage.mkdir()
    evaluation = copy_pilot(stage)
    removed = {source: Counter() for source in ("nih14", "rocov2", "rexgradient", *pilot.LOCAL_SOURCES)}
    for source in removed:
        (stage / "images" / source).mkdir(parents=True, exist_ok=True)
    rex_eval, rex_candidates = build_rex(stage, executor, removed["rexgradient"], 1500, 42500)
    evaluation.extend(rex_eval)
    holdout = Holdout(evaluation)
    rex_train = []
    for row in rex_candidates:
        reason = None
        if holdout.identity_match(row):
            reason = "eval_identity"
        elif holdout.hash_match(row):
            reason = "eval_image_hash"
        elif row["hard_neg_text"] is None:
            reason = "no_assertion_for_counterfactual"
        elif len(rex_train) == 40000:
            reason = "cap"
        if reason:
            removed["rexgradient"][reason] += 1
            (stage / row["image"]).unlink()
        else:
            rex_train.append(row)
    nih_train = build_shards(stage, cache, executor, holdout, pilot.NIH, 32, None, removed["nih14"])
    roco_train = build_shards(stage, cache, executor, holdout, pilot.ROCO, 27, 30000, removed["rocov2"])
    train = nih_train + rex_train + roco_train + build_local(stage, executor, holdout, removed)
    pairs = delta_pairs(train, holdout)
    random.Random(pilot.SEED).shuffle(train)
    for row in train:
        row.pop("explicit_normal", None)
    for row in rex_eval:
        row.pop("explicit_normal", None)
    pilot.write_jsonl(stage / "eval_rexgradient.jsonl", rex_eval)
    pilot.write_jsonl(stage / "train.jsonl", train)
    pilot.write_jsonl(stage / "train_delta_pairs.jsonl", pairs)
    print("Verifying all train/eval identities, perceptual hashes and delta pairs", flush=True)  # noqa: T201
    stats = verify(stage, train, evaluation, pairs)
    stats.update(
        {
            "train_images": len(train),
            "train_by_source": dict(Counter(row["source"] for row in train)),
            "nih_train_no_finding": sum(not row["pos_labels"] for row in nih_train),
            "nih_train_unique_patients": len({row["patient_id"] for row in nih_train}),
            "eval_images_by_source": dict(Counter(row["source"] for row in evaluation)),
            "eval_delta_pairs": len(pilot.read_jsonl(stage / "eval_delta_pairs.jsonl")),
            "rex_eval_split": "validation",
            "rex_eval_unique_studies": len({row["study_id"] for row in rex_eval}),
            "rejections_by_source": {source: dict(counts) for source, counts in removed.items()},
            "source_revisions": {**pilot.REVISIONS, REX: REX_REVISION},
            "elapsed_seconds": round(time.monotonic() - started, 1),
        }
    )
    path = stage / "stats.json"
    path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    stats["disk_usage"] = subprocess.check_output(["du", "-sh", stage], text=True).split()[0]
    stats["disk_usage_bytes"] = int(subprocess.check_output(["du", "-sB1", stage], text=True).split()[0])
    path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if (
        len(rex_eval) != 1500
        or stats["rex_eval_unique_studies"] != 1500
        or stats["disk_usage_bytes"] >= 15_000_000_000
    ):
        raise ValueError("Output failed evaluation size or disk budget")
    return stats


def verify_output(output, executor):
    train = pilot.read_jsonl(output / "train.jsonl")
    evaluation = []
    for name in EVAL_FILES:
        path = output / f"{name}.jsonl"
        if name != "eval_rexgradient" and path.read_bytes() != (PILOT / path.name).read_bytes():
            raise ValueError(f"Copied evaluation manifest changed: {path.name}")
        if name == "eval_delta_pairs":
            continue
        rows = pilot.read_jsonl(path)
        if name == "eval_rexgradient":
            if (
                len(rows) != 1500
                or len({row["study_id"] for row in rows}) != 1500
                or any(row["source_split"] != "validation" or row["view"] not in FRONTAL for row in rows)
            ):
                raise ValueError("ReXGradient evaluation studies or views are invalid")
        else:
            for row in rows:
                with Image.open(output / row["image"]) as image:
                    row.setdefault("dhash", str(imagehash.dhash(image)))
        evaluation.extend(rows)

    def verify_image(row):
        path = output / row["image"]
        with Image.open(path) as image:
            if (
                image.format != "JPEG"
                or image.mode != "RGB"
                or max(image.size) > 512
                or any(row[key] != value for key, value in image_hashes(image).items())
            ):
                raise ValueError(f"Training or ReXGradient evaluation JPEG failed verification: {path}")

    images = train + [row for row in evaluation if row["source"] == "rexgradient"]
    for start in range(0, len(images), 512):
        for _ in executor.map(verify_image, images[start : start + 512]):
            pass
    pairs = pilot.read_jsonl(output / "train_delta_pairs.jsonl")
    stats = verify(output, train, evaluation, pairs)
    stats["verified_output_jpegs"] = len(images)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=pilot.ROOT / "data/full_2d")
    parser.add_argument("--download-dir", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.verify_only:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            print(json.dumps(verify_output(output, executor), indent=2, sort_keys=True))  # noqa: T201
        return
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".full_2d-", dir=output.parent) as temp:
        stage = Path(temp) / "output"
        cache = args.download_dir or Path(temp) / "downloads"
        cache.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            stats = build(stage, cache, executor)
        stage.rename(output)
    print(json.dumps(stats, indent=2, sort_keys=True), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
