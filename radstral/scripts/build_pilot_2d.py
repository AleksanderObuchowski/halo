#!/usr/bin/env python3
"""Build and validate the Radstral 2D pilot from pinned source revisions."""

import argparse
import json
import logging
import os
import random
import re
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from io import BytesIO
from itertools import combinations
from pathlib import Path

import imagehash
import pyarrow.parquet as pq
import requests
from huggingface_hub import hf_hub_url
from huggingface_hub.utils import build_hf_headers
from PIL import Image, ImageOps
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
POOL = Path(os.environ.get("RADSTRAL_SUPPLEMENTARY_POOL", str(ROOT / "data" / "supplementary_pool")))
NIH = "timm/nih-chest-xray-14"
ROCO = "eltorio/ROCOv2-radiology"
REVISIONS = {
    NIH: "c1bf579641b3256b4d49924436984b82bee5834d",
    ROCO: "80ffeef4eb8d34d27cb5c2815305f1d8aee8a83c",
}
CLASSES = (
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
)
DISPLAY = dict(
    zip(
        CLASSES,
        (
            "atelectasis",
            "cardiomegaly",
            "airspace consolidation",
            "pulmonary edema",
            "pleural effusion",
            "emphysema",
            "pulmonary fibrosis",
            "hernia",
            "pulmonary infiltrates",
            "a pulmonary mass",
            "a pulmonary nodule",
            "pleural thickening",
            "pneumonia",
            "pneumothorax",
        ),
        strict=False,
    )
)
SEED = 42
NIH_TRAIN_SHARDS = sorted(random.Random(SEED).sample(range(32), 19))


def download(cache, repo, split, index, total):
    name = f"{split}-{index:05d}-of-{total:05d}.parquet"
    path = cache / f"{repo.split('/')[0]}-{name}"
    if path.exists():
        return path
    url = hf_hub_url(repo, f"data/{name}", repo_type="dataset", revision=REVISIONS[repo])
    partial = path.with_suffix(".part")
    for attempt in range(5):
        try:
            with requests.get(url, headers=build_hf_headers(), stream=True, timeout=(15, 60)) as response:
                response.raise_for_status()
                with partial.open("wb") as stream:
                    for chunk in response.iter_content(chunk_size=2**20):
                        stream.write(chunk)
            pq.read_metadata(partial)
            partial.rename(path)
            return path
        except (requests.RequestException, OSError, ValueError):
            partial.unlink(missing_ok=True)
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def nih_downloads(cache, split, executor):
    indices, total = (range(10), 10) if split == "test" else (NIH_TRAIN_SHARDS, 32)
    return [executor.submit(download, cache, NIH, split, i, total) for i in indices]


def phrase(labels):
    words = [DISPLAY.get(label, label.lower()) for label in labels]
    if len(words) < 3:
        return " and ".join(words)
    return ", ".join(words[:-1]) + ", and " + words[-1]


def nih_metadata(paths, split):
    patients = defaultdict(list)
    columns = ["image_id", "patient_id", "labels", "label_names", "fold"]
    boundaries = set()
    for path in paths:
        with pq.ParquetFile(path) as parquet:
            if "image" not in parquet.schema_arrow.names:
                raise ValueError(f"No image column in {path}")
            first = last = None
            for group in range(parquet.num_row_groups):
                rows = parquet.read_row_group(group, columns=columns).to_pylist()
                for offset, row in enumerate(rows):
                    expected = [CLASSES[index] for index in row["labels"]]
                    if set(expected) != set(row["label_names"]):
                        raise ValueError(f"Unexpected NIH labels: {row}")
                    patient = row["patient_id"]
                    if first is None:
                        first = patient
                    last = patient
                    patients[patient].append((path, group, offset, row))
            if split == "train":
                # Patients are ordered by ID in the pinned mirror. Exclude all
                # shard endpoints because an adjacent shard might be absent.
                boundaries.update((first, last))
    for patient in boundaries:
        patients.pop(patient)
    return patients


def sample_nih(patients, target, split):
    rng = random.Random(f"{SEED}/nih/{split}")
    order = list(patients)
    rng.shuffle(order)
    counts = {
        pid: Counter(label for *_, row in rows for label in (row["label_names"] or ["No Finding"]))
        for pid, rows in patients.items()
    }
    selected = set()
    coverage = Counter()
    size = 0
    normal_goal = target // 4

    def add(pid):
        nonlocal size
        if pid in selected:
            return True
        if size + len(patients[pid]) > target or coverage["No Finding"] + counts[pid]["No Finding"] > normal_goal:
            return False
        selected.add(pid)
        coverage.update(counts[pid])
        size += len(patients[pid])
        return True

    if split == "test":
        patterns = defaultdict(list)
        for pid in order:
            for labels in {frozenset(row["labels"]) for *_, row in patients[pid]}:
                patterns[labels].append(pid)
        for pids in patterns.values():
            pids.sort(key=lambda pid: len(patients[pid]))
        for finding in range(len(CLASSES)):
            for normal in (False, True):
                edges = [
                    (b - {finding}, b)
                    for b in patterns
                    if finding in b and (len(b) == 1) == normal and b - {finding} in patterns
                ]
                edges.sort(key=lambda edge: (-len(patterns[edge[1]]), tuple(sorted(edge[1]))))
                seeded = set()
                for a, b in edges:
                    for pid_b in patterns[b]:
                        if pid_b in seeded:
                            continue
                        pid_a = next((p for p in patterns[a] if p != pid_b and add(p)), None)
                        if pid_a is not None and add(pid_b):
                            seeded.add(pid_b)
                        if len(seeded) == 4:
                            break
                    if len(seeded) == 4:
                        break
                if not seeded:
                    raise RuntimeError(f"No test pair candidates for {CLASSES[finding]}")

    available = Counter()
    for labels in counts.values():
        available.update(labels)
    for label in sorted(CLASSES, key=available.__getitem__):
        quota = min(90 if split == "test" else 450, available[label])
        ranked = sorted(
            (pid for pid in order if counts[pid][label]),
            key=lambda pid: counts[pid][label] / len(patients[pid]),
            reverse=True,
        )
        for pid in ranked:
            if coverage[label] >= quota or size >= target * 0.67:
                break
            add(pid)

    # Fill the normal and positive budgets separately, leaving room for
    # singleton patients to reach the exact target without splitting groups.
    sick_goal = target - normal_goal

    def normal_share(pid):
        return counts[pid]["No Finding"] / len(patients[pid])

    for pid in sorted(order, key=normal_share):
        normal = counts[pid]["No Finding"]
        sick = len(patients[pid]) - normal
        if size - coverage["No Finding"] + sick <= sick_goal:
            add(pid)
    if size < (target if split == "test" else target * 0.98):
        raise RuntimeError(f"NIH {split} selection reached {size}/{target}: {coverage}")
    return [entry for pid in order if pid in selected for entry in patients[pid]]


def nih_record(row, split):
    labels = [CLASSES[index] for index in sorted(row["labels"])]
    finding_text = phrase(labels)
    image_id = row["image_id"]
    flipped = CLASSES[int(image_id.split("_")[0]) % len(CLASSES)]
    return {
        "id": f"nih14:{image_id}",
        "source": "nih14",
        "source_split": split,
        "image_id": image_id,
        "patient_id": row["patient_id"],
        "group": f"nih14:{row['patient_id']}",
        "fold": row["fold"],
        "modality": "radiograph",
        "pos_labels": labels,
        "neg_labels": [] if labels else list(CLASSES),
        "known_ontology": "nih14",
        "text_long": (
            f"The chest radiograph shows {finding_text}."
            if labels
            else "Normal chest radiograph with no acute cardiopulmonary abnormality."
        ),
        "text_short": finding_text or "normal chest radiograph with no acute cardiopulmonary abnormality",
        "hard_neg_text": (
            f"The chest radiograph shows {phrase(labels[1:])} with no evidence of {phrase(labels[:1])}."
            if len(labels) > 1
            else f"The chest radiograph shows no evidence of {phrase(labels)}."
            if labels
            else f"The chest radiograph shows {DISPLAY[flipped]}."
        ),
    }


class HashIndex:
    """Five disjoint blocks give exact retrieval at Hamming distance <= 4."""

    def __init__(self):
        self.buckets = defaultdict(set)

    @staticmethod
    def keys(value):
        return [
            (offset, (value >> offset) & mask)
            for offset, mask in ((0, 8191), (13, 8191), (26, 8191), (39, 8191), (52, 4095))
        ]

    def add(self, value):
        for key in self.keys(value):
            self.buckets[key].add(value)

    def matches(self, value):
        return any(
            (value ^ candidate).bit_count() <= 4 for key in self.keys(value) for candidate in self.buckets.get(key, ())
        )


def prepare_image(record, source):
    with Image.open(BytesIO(source) if isinstance(source, bytes) else source) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    original_hash = str(imagehash.phash(image, hash_size=8))
    image.thumbnail((768, 768), Image.Resampling.LANCZOS)
    output = BytesIO()
    image.save(output, "JPEG", quality=92)
    jpeg = output.getvalue()
    with Image.open(BytesIO(jpeg)) as saved:
        saved_hash = str(imagehash.phash(saved, hash_size=8))
    record["image"] = f"images/{record['source']}/{record['image_id']}.jpg"
    record["phash"] = saved_hash
    record["source_phash"] = original_hash
    return record, jpeg


def render_nih_shard(path, entries, split, stage, hashes, eval_groups):
    accepted, hits = [], {}
    groups = defaultdict(list)
    for _, row_group, index, row in entries:
        groups[row_group].append((index, row))
    with pq.ParquetFile(path) as parquet:
        for row_group, chosen in groups.items():
            images = parquet.read_row_group(row_group, columns=["image"])["image"]
            for index, row in chosen:
                record, jpeg = prepare_image(nih_record(row, split), images[index].as_py()["bytes"])
                reason = overlap(record, hashes, eval_groups)
                if reason:
                    hits[record["id"]] = reason
                else:
                    (stage / record["image"]).write_bytes(jpeg)
                    accepted.append(record)
    return accepted, hits


def render_nih(entries, split, stage, hashes, eval_groups, executor, removed):
    shards = defaultdict(list)
    for entry in entries:
        shards[entry[0]].append(entry)
    jobs = [
        executor.submit(render_nih_shard, path, rows, split, stage, hashes, eval_groups)
        for path, rows in shards.items()
    ]
    records, hits = [], {}
    for job in tqdm(jobs, desc=f"Encode NIH {split}"):
        accepted, rejected = job.result()
        records.extend(accepted)
        hits.update(rejected)
    blocked = {row["patient_id"] for *_, row in entries if f"nih14:{row['image_id']}" in hits}
    removed.update(hits.values())
    kept = []
    for record in records:
        if record["patient_id"] in blocked:
            removed["other_images_of_rejected_nih_patient"] += 1
            (stage / record["image"]).unlink()
        else:
            kept.append(record)
    return kept


def trim_nih_training(records, stage, target):
    """Use singleton patients to trim the reserve while protecting rare findings."""
    excess = len(records) - target
    if excess <= 0:
        return records
    by_patient = Counter(row["patient_id"] for row in records)
    support = Counter(label for row in records for label in row["pos_labels"])
    normal_count = sum(not row["pos_labels"] for row in records)
    normal_excess = min(excess, max(0, normal_count - target // 4))
    normal, sick = [], []
    for row in records:
        if by_patient[row["patient_id"]] != 1:
            continue
        (sick if row["pos_labels"] else normal).append(row)
    sick.sort(key=lambda row: min(support[label] for label in row["pos_labels"]), reverse=True)
    chosen = normal[:normal_excess] + sick[: excess - normal_excess]
    if len(chosen) < excess:
        chosen.extend(normal[normal_excess : normal_excess + excess - len(chosen)])
    excluded_ids = {row["id"] for row in chosen}
    for row in chosen:
        (stage / row["image"]).unlink()
    return [row for row in records if row["id"] not in excluded_ids]


def identities(record):
    keys = [("group", record["group"])]
    if "patient_id" in record:
        keys.append(("patient_id", record["patient_id"]))
    return keys


def overlap(record, hashes, groups):
    patient = any(key in groups for key in identities(record))
    perceptual = any(hashes.matches(int(record[key], 16)) for key in ("phash", "source_phash"))
    if patient and perceptual:
        return "patient_or_group_and_phash"
    if patient:
        return "patient_or_group_only"
    if perceptual:
        return "phash_only"
    return None


ROCO_MODALITIES = {
    "C0040405": "CT",
    "C0024485": "MRI",
    "C1306645": "radiograph",
}
OTHER_MODALITY_CUIS = {"C0002978", "C0041618", "C0032743", "C3472245", "C0040399"}
OTHER_MODALITY = re.compile(
    r"\b(?:ultra\s*sound\w*|ultrason\w*|sonogra\w*|echogra\w*|echocardio\w*|"
    r"doppler|angiogra\w*|histolog\w*|histopath\w*|microscop\w*|micrograph\w*|"
    r"dermoscop\w*|endoscop\w*|bronchoscop\w*|colonoscop\w*|gastroscop\w*|"
    r"laparoscop\w*|arthroscop\w*|fundus|optical coherence tomography|OCT|"
    r"positron emission\w*|PET|SPECT|scintigra\w*|fluoroscop\w*|"
    r"photograph\w*|clinical photo\w*|intraoperative (?:view|image)|"
    r"diagrams?|schematic\w*|illustrations?|(?:flow\s*)?charts?|graphs?|plots?|"
    r"3[ -]?D (?:reconstruction|rendering|model))\b",
    re.I,
)
CAPTION_MODALITY = {
    "CT": re.compile(r"\bCT\b|\bcomputed tomography\b", re.I),
    "MRI": re.compile(r"\bMRI\b|\bmagnetic resonance\b", re.I),
    "radiograph": re.compile(r"\b(?:CXR|X[ -]?rays?|plain films?|radiograph\w*)\b", re.I),
}
SIDE = re.compile(r"\b(left|right)\b(?!\s+(?:panel|image|column|side of (?:the )?(?:figure|image)))", re.I)
FINDING = re.compile(
    r"\b(?:a |an |the )?(?:small |large |mild |moderate |severe |acute |"
    r"chronic )?(?:pleural effusion|pneumothorax|fracture|consolidation|"
    r"atelectasis|cardiomegaly|pulmonary edema|hydronephrosis|hemorrhage|"
    r"abscess|pulmonary nodule|mass|ascites|pneumonia)\b",
    re.I,
)


def roco_record(row, split):
    caption = row["caption"]
    cuis = set(row["cui"] or [])
    modalities = cuis & ROCO_MODALITIES.keys()
    if not caption or len(modalities) != 1 or cuis & OTHER_MODALITY_CUIS or OTHER_MODALITY.search(caption):
        return None
    modality = ROCO_MODALITIES[next(iter(modalities))]
    if any(pattern.search(caption) for name, pattern in CAPTION_MODALITY.items() if name != modality):
        return None
    first = re.split(r"(?<=[.!?])\s+(?=[A-Z])", " ".join(caption.split()), maxsplit=1)[0]
    if not first:
        return None
    words = first.split()
    short = " ".join(words[:25]).rstrip(" ,;:")
    laterality = {m.group().lower() for m in SIDE.finditer(first)}
    hard_neg = None
    if len(laterality) == 1 and not re.search(r"\b(?:bilateral\w*|biventricular)\b", first, re.I):

        def flip(match):
            original = match.group()
            opposite = "right" if original.lower() == "left" else "left"
            return (
                opposite.capitalize() if original.istitle() else opposite.upper() if original.isupper() else opposite
            )

        hard_neg = SIDE.sub(flip, first)
    else:
        positive = re.search(r"\b(?:shows?|showing|demonstrates?|demonstrating|reveals?|revealing)\s+", first, re.I)
        finding = FINDING.match(first[positive.end() :]) if positive else None
        if finding:
            label = re.sub(r"^(?:a|an|the) ", "", finding.group(), flags=re.I)
            hard_neg = f"The {modality} shows no evidence of {label.lower()}."
    image_id = row["image_id"]
    return {
        "id": f"rocov2:{image_id}",
        "source": "rocov2",
        "source_split": split,
        "image_id": image_id,
        "group": f"rocov2:{image_id}",
        "modality": modality,
        "cui": row["cui"],
        "text_long": caption,
        "text_short": short,
        "hard_neg_text": hard_neg,
    }


def render_roco_shard(path, split, limit, hashes, eval_groups):
    accepted, rejected = [], Counter()
    with pq.ParquetFile(path) as parquet:
        for i in range(parquet.num_row_groups):
            columns = parquet.read_row_group(i, columns=["image_id", "caption", "cui"]).to_pylist()
            candidates = [
                (offset, record)
                for offset, raw in enumerate(columns)
                if (record := roco_record(raw, split)) is not None
            ]
            rejected["modality_or_caption_filter"] += len(columns) - len(candidates)
            if not candidates:
                continue
            images = parquet.read_row_group(i, columns=["image"])["image"]
            for offset, record in candidates:
                try:
                    record, jpeg = prepare_image(record, images[offset].as_py()["bytes"])
                except (OSError, ValueError, Image.DecompressionBombError):
                    rejected["unreadable_image"] += 1
                    continue
                reason = overlap(record, hashes, eval_groups)
                if reason:
                    rejected[reason] += 1
                    continue
                accepted.append((record, jpeg))
                if len(accepted) == limit:
                    return accepted, rejected
    return accepted, rejected


def build_roco(cache, split, target, stage, hashes, eval_groups, executor, removed):
    total = 6 if split == "test" else 27
    order = list(range(total))
    random.Random(f"{SEED}/roco/{split}").shuffle(order)
    records, seen_images, seen_ids = [], set(), set()
    for start in range(0, total, 4 if split == "train" else 1):
        batch = order[start : start + (4 if split == "train" else 1)]
        downloads = [executor.submit(download, cache, ROCO, split, index, total) for index in batch]
        paths = [job.result() for job in tqdm(downloads, desc=f"Download ROCOv2 {split}")]
        cap = min(target - len(records) + 60, 1700)
        jobs = [executor.submit(render_roco_shard, path, split, cap, hashes, eval_groups) for path in paths]
        for index, job in enumerate(tqdm(jobs, desc=f"Encode ROCOv2 {split}")):
            candidates, rejected = job.result()
            paths[index].unlink()
            removed.update(rejected)
            for record, jpeg in candidates:
                if len(records) == target:
                    break
                if record["id"] in seen_ids or record["phash"] in seen_images:
                    removed["within_rocov2_exact_hash_or_id"] += 1
                    continue
                seen_ids.add(record["id"])
                seen_images.add(record["phash"])
                (stage / record["image"]).write_bytes(jpeg)
                records.append(record)
        if len(records) == target:
            return records
    raise RuntimeError(f"ROCOv2 {split} reached {len(records)}/{target}")


LOCAL_SOURCES = ("chestx_det", "grazpedwri", "fracatlas")
LOCAL_QA = {
    "Is a plaster cast visible in this wrist radiograph?": "plaster cast",
    "Does this wrist radiograph show metal (orthopaedic hardware)?": "orthopaedic hardware",
    "Does this wrist radiograph show a positive pronator quadratus sign?": "positive pronator quadratus sign",
    "Does this wrist radiograph show periosteal reaction?": "periosteal reaction",
    "Does this wrist radiograph show a bone anomaly?": "bone anomaly",
    "Does this wrist radiograph show soft-tissue swelling?": "soft-tissue swelling",
    "Is orthopaedic hardware (plates, screws or wires) visible in this radiograph?": "orthopaedic hardware",
}
LOCAL_LABEL_MAP = {
    "a nodule": "Nodule",
    "a mass": "Mass",
    "pleural effusion": "Effusion",
    "a rib or clavicle fracture": "Fracture",
    "pleural thickening": "Pleural_Thickening",
    "diffuse nodules": "Diffuse Nodule",
}


def local_record(source, rows):
    signs = set()
    absent = set()
    for row in rows:
        label = row["label"]
        answer = row["options"][row["answer"]]
        question = row["question"]
        if source == "chestx_det":
            if label not in {"multiple", "no finding"}:
                signs.add(LOCAL_LABEL_MAP.get(label.lower(), label))
            if row["family"] == "presence" and question.startswith("Does this chest radiograph show "):
                raw = question.removeprefix("Does this chest radiograph show ").removesuffix("?")
                if not raw.startswith("any of"):
                    (signs if answer == "Yes" else absent).add(LOCAL_LABEL_MAP.get(raw, raw.capitalize()))
        else:
            (signs if label == "fracture" else absent).add("Fracture")
            if question in LOCAL_QA:
                (signs if answer == "Yes" else absent).add(LOCAL_QA[question])
    if signs & absent:
        return None
    row = rows[0]
    exam = row["modality"]
    pos, neg = sorted(signs), sorted(absent)
    if pos:
        description = f"{exam.capitalize()} shows {phrase(pos)}."
        flipped = f"{exam.capitalize()} shows no evidence of {phrase(pos[:1])}."
        if len(pos) > 1:
            flipped = f"{exam.capitalize()} shows {phrase(pos[1:])} without evidence of {phrase(pos[:1])}."
    elif source != "chestx_det":
        description = f"No fracture is visible on the {exam}."
        flipped = f"A fracture is visible on the {exam}."
    elif all(row["label"] == "no finding" for row in rows):
        description = "No annotated abnormality on the frontal chest radiograph."
        flipped = "The frontal chest radiograph shows pleural effusion."
    else:
        return None
    image_id = Path(row["images"][0]).stem
    return {
        "id": f"{source}:{image_id}",
        "source": source,
        "source_split": "train",
        "image_id": image_id,
        "group": row["group"],
        "modality": "radiograph",
        "pos_labels": pos,
        "neg_labels": neg,
        "text_long": description,
        "text_short": phrase(pos) if pos else description.rstrip("."),
        "hard_neg_text": flipped,
    }


def local_candidates(source):
    src_jsonl = POOL / f"{source}.jsonl"
    if not src_jsonl.exists():
        logging.getLogger(__name__).info(
            "[info] Optional supplementary source %r not found at %s; "
            "skipping (set RADSTRAL_SUPPLEMENTARY_POOL or use AleksanderObuchowski/Radstral-Train-Public).",
            source,
            src_jsonl,
        )
        return []
    rows = read_jsonl(src_jsonl)
    held_groups = {row["group"] for row in rows if row["split"] != "train"}
    held_paths = {path for row in rows if row["split"] != "train" for path in row["images"]}
    annotations = defaultdict(list)
    for row in rows:
        if row["split"] == "train" and row["group"] not in held_groups and len(row["images"]) == 1:
            path = row["images"][0]
            if path not in held_paths and Path(path).parent == Path("img") / source:
                annotations[path].append(row)
    result = []
    for path, entries in annotations.items():
        if len({row["group"] for row in entries}) != 1:
            continue
        record = local_record(source, entries)
        if record:
            result.append((record, POOL / path))
    random.Random(f"{SEED}/{source}").shuffle(result)
    return result


def build_local(source, stage, hashes, eval_groups, train_hashes):
    records, removed = [], Counter()
    seen_groups = set()
    for record, path in local_candidates(source):
        if record["group"] in seen_groups:
            continue
        try:
            record, jpeg = prepare_image(record, path)
        except (OSError, ValueError, Image.DecompressionBombError):
            removed["unreadable_image"] += 1
            continue
        reason = overlap(record, hashes, eval_groups)
        if reason:
            removed[reason] += 1
            continue
        values = [int(record[key], 16) for key in ("phash", "source_phash")]
        if any(train_hashes.matches(value) for value in values):
            removed["within_train_phash"] += 1
            continue
        for value in values:
            train_hashes.add(value)
        (stage / record["image"]).write_bytes(jpeg)
        records.append(record)
        seen_groups.add(record["group"])
        if len(records) == 1000:
            break
    return records, removed


def delta_pairs(records, split):
    rng = random.Random(f"{SEED}/delta/{split}")
    by_labels = defaultdict(list)
    for record in records:
        by_labels[frozenset(record["pos_labels"])].append(record)
    by_type = defaultdict(lambda: defaultdict(list))
    for b in sorted(by_labels, key=lambda x: tuple(sorted(x))):
        for count in range(1, 2 if split == "test" else 3):
            for dropped in combinations(sorted(b), count):
                a = b.difference(dropped)
                if a in by_labels:
                    kind = "sick_vs_sick" if a else "normal_vs_sick"
                    by_type[kind][dropped].append((by_labels[a], by_labels[b]))

    pairs = []
    for kind, total in (
        ("sick_vs_sick", 300 if split == "test" else 7800),
        ("normal_vs_sick", 300 if split == "test" else 4200),
    ):
        used = set()
        groups = by_type[kind]
        keys = [(label,) for label in CLASSES] if split == "test" else sorted(groups)
        if any(key not in groups for key in keys):
            raise RuntimeError(f"Missing delta pattern for {split} {kind}")
        weighted = {key: [len(a) * len(b) for a, b in groups[key]] for key in keys}
        for i in range(total):
            added = keys[i % len(keys)] if split == "test" else rng.choice(keys)
            for _ in range(500):
                left, right = rng.choices(groups[added], weights=weighted[added])[0]
                a, b = rng.choice(left), rng.choice(right)
                key = (a["id"], b["id"])
                if a["patient_id"] != b["patient_id"] and key not in used:
                    used.add(key)
                    break
            else:
                if split == "test":
                    raise RuntimeError(f"Exhausted independent test pairs for {kind} {added}")
                # Rare two-finding transitions can run out of distinct partners.
                for _ in range(1000):
                    added = rng.choice(keys)
                    left, right = rng.choices(groups[added], weights=weighted[added])[0]
                    a, b = rng.choice(left), rng.choice(right)
                    key = (a["id"], b["id"])
                    if a["patient_id"] != b["patient_id"] and key not in used:
                        used.add(key)
                        break
                else:
                    raise RuntimeError(f"Exhausted distinct train pairs for {kind}")
            findings = phrase(added)
            lead = "Compared to the reference chest radiograph, the target"
            pairs.append(
                {
                    "id": f"raddelta:{split}:{len(pairs):05d}",
                    "image_a": a["image"],
                    "image_b": b["image"],
                    "pos_a": a["pos_labels"],
                    "pos_b": b["pos_labels"],
                    "added_findings": list(added),
                    "removed_findings": [],
                    "delta_text_ab": f"{lead} additionally shows {findings}.",
                    "delta_text_ba": f"{lead} no longer shows {findings}.",
                    "pair_type": kind,
                }
            )
    rng.shuffle(pairs)
    return pairs


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def validate_images(root, records, executor):
    def check(record):
        with Image.open(root / record["image"]) as image:
            image.load()
            if image.mode != "RGB" or image.format != "JPEG" or max(image.size) > 768:
                raise ValueError(f"Invalid output image {record['image']}")
            if str(imagehash.phash(image, hash_size=8)) != record["phash"]:
                raise ValueError(f"Output pHash mismatch for {record['image']}")

    for _ in tqdm(executor.map(check, records), total=len(records), desc="Verify JPEGs and pHashes"):
        pass


def validate_pairs(pairs, records, split):
    lookup = {record["image"]: record for record in records}
    expected = (
        {"sick_vs_sick": 300, "normal_vs_sick": 300}
        if split == "test"
        else {"sick_vs_sick": 7800, "normal_vs_sick": 4200}
    )
    by_type = Counter()
    seen = set()
    for pair in pairs:
        a, b = lookup[pair["image_a"]], lookup[pair["image_b"]]
        pos_a, pos_b = set(a["pos_labels"]), set(b["pos_labels"])
        added = pos_b - pos_a
        kind = "sick_vs_sick" if pos_a else "normal_vs_sick"
        key = (a["id"], b["id"])
        if (
            key in seen
            or a["patient_id"] == b["patient_id"]
            or not pos_a < pos_b
            or len(added) > (1 if split == "test" else 2)
            or pair["pair_type"] != kind
            or set(pair["added_findings"]) != added
            or pair["removed_findings"]
            or pair["pos_a"] != a["pos_labels"]
            or pair["pos_b"] != b["pos_labels"]
        ):
            raise ValueError(f"Invalid RadDelta pair {pair['id']}")
        seen.add(key)
        by_type[kind] += 1
    if by_type != expected or len({pair["id"] for pair in pairs}) != len(pairs):
        raise ValueError(f"Unexpected RadDelta counts: {by_type}")
    support = {
        kind: dict(Counter(label for pair in pairs if pair["pair_type"] == kind for label in pair["added_findings"]))
        for kind in expected
    }
    if split == "test" and any(
        set(counts) != set(CLASSES) or max(counts.values()) - min(counts.values()) > 1 for counts in support.values()
    ):
        raise ValueError(f"Unbalanced eval RadDelta support: {support}")
    return {"by_type": dict(by_type), "added_class_support": support}


def coverage(records):
    labels = Counter(label for record in records for label in record["pos_labels"] or ["No Finding"])
    if not set(CLASSES).issubset(labels):
        raise ValueError(f"Missing NIH findings: {labels}")
    return dict(labels)


def eval_index(records):
    index = HashIndex()
    for record in records:
        for field in ("phash", "source_phash"):
            index.add(int(record[field], 16))
    return index, {key for record in records for key in identities(record)}


def verify(root, executor):
    train = read_jsonl(root / "train.jsonl")
    nih_test = read_jsonl(root / "eval_nih14.jsonl")
    roco_test = read_jsonl(root / "eval_rocov2.jsonl")
    nih_train = [row for row in train if row["source"] == "nih14"]
    evaluation = nih_test + roco_test
    records = train + evaluation
    if len(nih_test) != 2000 or len(roco_test) != 1000:
        raise ValueError(f"Unexpected eval sizes: NIH {len(nih_test)}, ROCOv2 {len(roco_test)}")
    if len({r["id"] for r in records}) != len(records) or len({r["image"] for r in records}) != len(records):
        raise ValueError("Duplicate output record IDs or image paths")
    if any(row["source_split"] != "train" for row in train) or any(
        row["source_split"] != "test" for row in evaluation
    ):
        raise ValueError("Unexpected source split")
    if any(row["source"] != "nih14" for row in nih_test) or any(row["source"] != "rocov2" for row in roco_test):
        raise ValueError("Unexpected eval sources")
    paths = {Path(row["image"]) for row in records}
    if any(path.is_absolute() or ".." in path.parts or path.parts[:1] != ("images",) for path in paths):
        raise ValueError("Invalid relative image path")
    disk_paths = {path.relative_to(root) for path in (root / "images").glob("*/*.jpg")}
    if disk_paths != paths:
        raise ValueError("On-disk JPEGs disagree with manifest paths")
    if any(not 1 <= len(row["text_short"].split()) <= 25 for row in records if row["source"] == "rocov2"):
        raise ValueError("Invalid ROCOv2 short caption length")
    validate_images(root, records, executor)
    hashes, groups = eval_index(evaluation)
    leaks = Counter(reason for record in train if (reason := overlap(record, hashes, groups)))
    if leaks:
        raise ValueError(f"Train/eval overlap: {leaks}")
    upstream = [row for row in train if row["source"] not in LOCAL_SOURCES]
    local = [row for row in train if row["source"] in LOCAL_SOURCES]
    train_hashes, _ = eval_index(upstream)
    for row in local:
        values = [int(row[key], 16) for key in ("phash", "source_phash")]
        if any(train_hashes.matches(value) for value in values):
            raise ValueError(f"Local training image overlaps another training image: {row['id']}")
        for value in values:
            train_hashes.add(value)
    train_pairs = validate_pairs(read_jsonl(root / "train_delta_pairs.jsonl"), nih_train, "train")
    eval_pairs = validate_pairs(read_jsonl(root / "eval_delta_pairs.jsonl"), nih_test, "test")
    return {
        "train_images": len(train),
        "train_by_source": dict(Counter(r["source"] for r in train)),
        "train_nih_patients": len({r["patient_id"] for r in nih_train}),
        "eval_nih_images": len(nih_test),
        "eval_nih_patients": len({r["patient_id"] for r in nih_test}),
        "eval_roco_images": len(roco_test),
        "nih_train_label_support": coverage(nih_train),
        "nih_eval_label_support": coverage(nih_test),
        "roco_train_modalities": dict(Counter(r["modality"] for r in train if r["source"] == "rocov2")),
        "roco_eval_modalities": dict(Counter(r["modality"] for r in roco_test)),
        "train_delta_pairs": train_pairs,
        "eval_delta_pairs": eval_pairs,
        "verified_jpegs": len(records),
        "verified_train_eval_overlap": 0,
    }


def build(stage, cache, executor):
    started = time.monotonic()
    for source in ("nih14", "rocov2", *LOCAL_SOURCES):
        (stage / "images" / source).mkdir(parents=True)
    removed = {source: Counter() for source in ("nih14", "rocov2", *LOCAL_SOURCES)}
    test_jobs = nih_downloads(cache, "test", executor)
    test_paths = [job.result() for job in tqdm(test_jobs, desc="Download NIH test")]
    test_patients = nih_metadata(test_paths, "test")
    test_entries = sample_nih(test_patients, 2000, "test")
    nih_test = render_nih(test_entries, "test", stage, HashIndex(), set(), executor, Counter())
    for path in test_paths:
        path.unlink()
    train_jobs = nih_downloads(cache, "train", executor)
    roco_test_rejections = Counter()
    roco_test = build_roco(cache, "test", 1000, stage, HashIndex(), set(), executor, roco_test_rejections)
    hashes, groups = eval_index(nih_test + roco_test)

    train_paths = [job.result() for job in tqdm(train_jobs, desc="Download NIH train")]
    train_patients = nih_metadata(train_paths, "train")
    if train_patients.keys() & test_patients.keys():
        raise ValueError("NIH source train/test patient overlap")
    train_entries = sample_nih(train_patients, 11200, "train")
    nih_train = render_nih(train_entries, "train", stage, hashes, groups, executor, removed["nih14"])
    nih_train = trim_nih_training(nih_train, stage, 10000)
    for path in train_paths:
        path.unlink()

    roco_train = build_roco(cache, "train", 6000, stage, hashes, groups, executor, removed["rocov2"])
    train = nih_train + roco_train
    train_hashes, _ = eval_index(train)
    for source in LOCAL_SOURCES:
        records, rejected = build_local(source, stage, hashes, groups, train_hashes)
        train.extend(records)
        removed[source].update(rejected)
    random.Random(SEED).shuffle(train)
    files = {
        "train": train,
        "eval_nih14": nih_test,
        "eval_rocov2": roco_test,
        "train_delta_pairs": delta_pairs(nih_train, "train"),
        "eval_delta_pairs": delta_pairs(nih_test, "test"),
    }
    for name, records in files.items():
        write_jsonl(stage / f"{name}.jsonl", records)
    stats = verify(stage, executor)
    direct = ("patient_or_group_only", "phash_only", "patient_or_group_and_phash")
    stats.update(
        {
            "seed": SEED,
            "source_revisions": REVISIONS,
            "nih_train_shards": NIH_TRAIN_SHARDS,
            "nih_data_credit": "NIH Clinical Center, Wang et al. CVPR 2017, https://nihcc.app.box.com/v/ChestXray-NIHCC",
            "rocov2_license": "CC BY-NC-SA 4.0",
            "nih_train_candidates_before_leakage_filter": len(train_entries),
            "train_eval_phash_max_distance": 4,
            "train_eval_duplicates_removed": sum(counter[key] for counter in removed.values() for key in direct),
            "deduplication_counts_by_source": {
                source: {**dict.fromkeys(direct, 0), **counter} for source, counter in removed.items()
            },
            "eval_rocov2_within_split_duplicates_removed": roco_test_rejections["within_rocov2_exact_hash_or_id"],
            "image_bytes": sum(file.stat().st_size for file in (stage / "images").glob("*/*.jpg")),
            "elapsed_seconds": round(time.monotonic() - started, 1),
        }
    )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/pilot_2d")
    parser.add_argument("--download-dir", type=Path, help="Reuse a dedicated directory of prefetched shards")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    with ExitStack() as stack:
        executor = stack.enter_context(ThreadPoolExecutor(max_workers=args.workers))
        if args.verify_only:
            print(json.dumps(verify(output, executor), indent=2))  # noqa: T201
            return
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".pilot_2d-", dir=output.parent)))
        stage = temporary / "output"
        cache = args.download_dir or temporary / "downloads"
        cache.mkdir(parents=True, exist_ok=True)
        stats = build(stage, cache, executor)
        (stage / "stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        stage.rename(output)
        print(json.dumps(stats, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
