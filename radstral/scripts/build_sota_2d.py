"""Build and independently audit the Phase 3 Radstral 2D dataset on CPU."""

import argparse
import csv
import fcntl
import json
import random
import re
import shutil
import subprocess
import tarfile
import zipfile
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from io import BytesIO, StringIO
from itertools import islice
from pathlib import Path
from threading import Event, Thread

import build_full_2d as full
import build_pilot_2d as pilot
import numpy as np
import pyarrow.parquet as pq
import requests
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

MEDPIX = "architojha/medpix-2.0-dataset"
PMC = "axiong/pmc_oa"
COCO = "phiyodr/coco2017"
COCO_CAPTIONS = "cat-state/mscoco-1st-caption"
COCO_IMAGES = "ariG23498/coco2017"
CHESTX_IMAGES = "MedOtter/ChestX-Det"
FLICKR = "jxie/flickr8k"
REVISIONS = {
    **pilot.REVISIONS,
    full.REX: full.REX_REVISION,
    MEDPIX: "c618aac03d05c3f3d2b34976e7bda5655cf44428",
    PMC: "1d2296e9c022a24e82a47e524d53f0915b98c926",
    COCO: "036f3f8291db64d17faad9b09e59dd30bb65c4d7",
    COCO_CAPTIONS: "b06eae243263621bd3424e246247a460d81a42ee",
    COCO_IMAGES: "cad96bc57b3e3b561638f31d7fab0ab5e867c1ed",
    CHESTX_IMAGES: "ea938d6920289b0662812885d718420e981267b6",
    FLICKR: "56f58c967835f7c508d684f36bd7897cca9d7634",
}
ROCO_METADATA_REVISION = "2142dd43fd7f64b9f36477e3777e2853c73d4526"
ROCO_METADATA = (
    f"https://raw.githubusercontent.com/sctg-development/ROCOv2-radiology/{ROCO_METADATA_REVISION}/source_dataset"
)
FLICKR_TEST = "data/test-00000-of-00001-42a2661d12c73e48.parquet"
COCO_TRAIN = "data/train-00000-of-00001-0084e041f1902997.parquet"
DEV = tuple(f"full_2d/{name}.jsonl" for name in full.EVAL_FILES)
EVAL = (
    *DEV,
    *(f"heldout_eval_2d/eval_{name}.jsonl" for name in ("nih14", "rocov2", "delta_pairs")),
    "eval_general/eval_flickr8k.jsonl",
    "heldout_eval_general/eval_flickr8k.jsonl",
)
FRONTAL = {"AP", "PA", "ANTERO_POSTERIOR", "POSTERO_ANTERIOR"}
MODALITIES = {**pilot.ROCO_MODALITIES, "C0041618": "US"}
CAPTION_MODALITY = {
    **pilot.CAPTION_MODALITY,
    "CT": re.compile(r"\b(?:CT|computed tomography)\b", re.I),
    "US": re.compile(r"\b(?:ultra\s*sound\w*|ultrason\w*|sonogra\w*|echogra\w*|echocardiogra\w*)\b", re.I),
}
NON_RADIOLOGY = re.compile(
    r"\b(?:histolog\w*|histopath\w*|microscop\w*|micrograph\w*|stain\w*|"
    r"patholog\w*|western[ -]+blots?|immunohistochem\w*|graphs?|plots?|charts?|"
    r"flow[ -]?charts?|kaplan[ -]meier|schematic\w*|diagrams?)\b",
    re.I,
)
PMCID = re.compile(r"\bPMC(\d+)(?!\d)", re.I)
PHOTO_ID = re.compile(r"(?:^|/)(\d+)_[a-f0-9]+", re.I)
HASHES = ("phash", "dhash")
IDENTITIES = ("id", "patient_id", "study_id", "pmcid", "flickr_id")
SCHEMA = (
    "id",
    "image",
    "source",
    "patient_id",
    "study_id",
    "modality",
    "view",
    "pos_labels",
    "neg_labels",
    "known_ontology",
    "text_long",
    "text_short",
    "hard_neg_text",
)
PAIR_TOTALS = {"sick_vs_sick": 70_000, "normal_vs_sick": 30_000}
TRAIN_LIMIT = 300_000
MIN_LONG_EDGE = 128
MIN_SHORT_EDGE = 64
MAX_EDGE = 768
RARE = {"Fibrosis", "Pneumonia", "Edema", "Cardiomegaly", "Mass", "Nodule", "Hernia"}


def download(cache, repo, filename):
    return Path(hf_hub_download(repo, filename, repo_type="dataset", revision=REVISIONS[repo], cache_dir=cache))


def parquet_rows(path, columns=None, batch_size=32):
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(columns=columns, batch_size=batch_size):
            yield from batch.to_pylist()


def text_key(text):
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def summary(text):
    sentence = re.split(r"(?<=[.!?])\s+(?=[A-Z])", " ".join(text.split()), maxsplit=1)[0]
    return " ".join(sentence.split()[:32]).rstrip(" ,;:")


def pmcid(value):
    match = PMCID.search(value or "")
    return f"PMC{int(match[1])}" if match else None


def photo_id(value):
    match = PHOTO_ID.search(value or "")
    return match[1] if match else None


def key(value):
    if value is None:
        return None
    value = str(value).strip()
    return str(int(value)) if value.isdecimal() else value or None


def record(source, image_id, *, modality, ontology, text, short=None, **fields):
    return {
        "id": f"{source}:{image_id}",
        "source": source,
        "patient_id": None,
        "study_id": None,
        "modality": modality,
        "view": None,
        "pos_labels": [],
        "neg_labels": [],
        "known_ontology": ontology,
        "text_long": text,
        "text_short": short or summary(text),
        "hard_neg_text": None,
        **fields,
    }


def normalized_image(image):
    image = ImageOps.exif_transpose(image)
    if image.mode.startswith("I;16") or image.mode == "I":
        pixels = np.asarray(image)
        scale = max(int(pixels.max()), 255) / 255
        image = Image.fromarray(np.clip(pixels / scale, 0, 255).astype(np.uint8))
    return image.convert("RGB")


def read_hashes(path):
    with Image.open(path) as image:
        return full.image_hashes(normalized_image(image))


def rex_metadata(cache, split):
    path = download(cache, full.REX, f"metadata/{split}_metadata_view_position.json")
    with path.open() as stream:
        return json.load(stream).values()


def load_reference_metadata(cache):
    response = requests.get(f"{ROCO_METADATA}/license_information.csv", timeout=(15, 90))
    response.raise_for_status()
    articles = {r["ID"]: pmcid(r["PMCID"]) for r in csv.DictReader(StringIO(response.content.decode("utf-8-sig")))}
    official = {}
    for split, expected in (("valid", 9904), ("test", 9927)):
        response = requests.get(f"{ROCO_METADATA}/{split}_captions.csv", timeout=(15, 90))
        response.raise_for_status()
        rows = list(csv.DictReader(StringIO(response.content.decode("utf-8-sig"))))
        if len({r["ID"] for r in rows}) != expected or any(not articles.get(r["ID"]) for r in rows):
            raise ValueError(f"Incomplete ROCOv2 {split} PMCID provenance")
        official[f"official/rocov2/{split}"] = [
            {"id": f"rocov2:{r['ID']}", "pmcid": articles[r["ID"]], "text_long": r["Caption"]} for r in rows
        ]
        rex = [{"patient_id": r["PatientID"], "study_id": r["StudyInstanceUid"]} for r in rex_metadata(cache, split)]
        if not rex or any(not (r["patient_id"] and r["study_id"]) for r in rex):
            raise ValueError(f"Incomplete ReXGradient {split} patient/study provenance")
        official[f"official/rexgradient/{split}"] = rex
    return articles, official


def flickr_reference(cache, executor):
    rows = list(parquet_rows(download(cache, FLICKR, FLICKR_TEST)))

    def get(row):
        image = row["image"]
        return {
            "flickr_id": photo_id(image["path"]),
            "captions": [row[f"caption_{i}"] for i in range(5)],
            **read_hashes(BytesIO(image["bytes"])),
        }

    reference = list(executor.map(get, rows))
    if len({r["flickr_id"] for r in reference}) != 1000 or any(not r["flickr_id"] for r in reference):
        raise ValueError("Expected 1,000 distinct official Flickr8k test photo IDs")
    return reference


def load_evaluation(root, cache, executor):
    articles, references = load_reference_metadata(cache)
    flickr = flickr_reference(cache, executor)
    references["official/flickr8k/test"] = flickr
    manifests = {}
    by_path = {}
    for filename in EVAL:
        path = root / filename
        if not path.exists() and filename == "eval_general/eval_flickr8k.jsonl":
            continue
        manifests[filename] = pilot.read_jsonl(path)
        if not manifests[filename]:
            raise ValueError(f"Empty evaluation manifest {path}")
        for row in manifests[filename]:
            if image := row.get("image"):
                by_path[path.parent / image] = row

    image_paths = set(by_path)
    for filename, rows in manifests.items():
        parent = (root / filename).parent
        for row in rows:
            for field in ("image_a", "image_b"):
                if not row.get(field):
                    continue
                path = parent / row[field]
                if path not in by_path:
                    raise ValueError(f"Unresolved evaluation identities for {path}")
                image_paths.add(path)
    paths = sorted(image_paths)
    hashes = dict(zip(paths, executor.map(read_hashes, paths), strict=True))
    for filename, rows in manifests.items():
        parent = (root / filename).parent
        entries = []
        for row in rows:
            images = [row["image"]] if row.get("image") else [row["image_a"], row["image_b"]]
            for image in images:
                path = parent / image
                base = by_path.get(path, {})
                entry = {**base, **(row if row.get("image") else {})}
                if entry.get("source") == "rocov2":
                    entry["pmcid"] = articles[entry["image_id"]]
                if entry.get("source") == "flickr8k":
                    original = flickr[int(entry["id"].split(":")[-1])]
                    if entry["captions"] != original["captions"]:
                        raise ValueError(f"Flickr8k captions do not match official test order for {entry['id']}")
                    entry["flickr_id"] = original["flickr_id"]
                    entries.append(original)
                entries.extend((entry, hashes[path]))
        references[filename] = entries
    return articles, references


class Exclusions:
    def __init__(self, references):
        rows = [r for rr in references.values() for r in rr]
        self.ids = {field: {key(r.get(field)) for r in rows} - {None} for field in IDENTITIES}
        self.indices = {name: full.HashIndex(self.hashes(rows, name), radius=2) for name in HASHES}
        self.flickr = {
            name: full.HashIndex(
                self.hashes(
                    references["official/flickr8k/test"]
                    + [
                        r
                        for filename, rr in references.items()
                        if filename.endswith("eval_flickr8k.jsonl")
                        for r in rr
                    ],
                    name,
                ),
                radius=4,
            )
            for name in HASHES
        }
        self.roco_text = {
            text_key(r["text_long"])
            for name, rr in references.items()
            if "rocov2" in name
            for r in rr
            if r.get("text_long")
        }

    @staticmethod
    def hashes(rows, name):
        return {value for row in rows for value in full.hash_values(row, name)}

    def rejects_identity(self, row):
        return any(key(row.get(field)) in values for field, values in self.ids.items())

    def rejects_hash(self, row):
        return any(
            self.indices[name].matches(value) or (row["source"] == "coco_replay" and self.flickr[name].matches(value))
            for name in HASHES
            for value in full.hash_values(row, name)
        )


def valid_size(size):
    return MIN_LONG_EDGE <= max(size) <= MAX_EDGE and min(size) >= MIN_SHORT_EDGE


def render(stage, exclusions, row, source):
    if exclusions.rejects_identity(row):
        return None, "eval_identity"
    try:
        if source is None:
            return None, "unreadable_image"
        with Image.open(BytesIO(source) if isinstance(source, bytes) else source) as original:
            image = normalized_image(original)
        source_hashes = full.image_hashes(image, "source_")
        image.thumbnail((MAX_EDGE, MAX_EDGE), Image.Resampling.LANCZOS)
        if not valid_size(image.size):
            return None, "below_minimum_dimensions"
        row.update(source_hashes)
        output = BytesIO()
        image.save(output, "JPEG", quality=92)
        output.seek(0)
        row.update(read_hashes(output))
    except (OSError, ValueError, Image.DecompressionBombError):
        return None, "unreadable_image"
    if exclusions.rejects_hash(row):
        return None, "eval_hash"
    filename = sha256(row["id"].encode()).hexdigest()[:32] + ".jpg"
    row["image"] = f"train_images/{row['source']}/{filename}"
    path = stage / row["image"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(output.getvalue())
    return row, None


def nih_record(raw):
    row = full.nih_record(raw)
    row["view"] = raw["view_position"].upper().strip()
    row["study_id"] = f"nih14:{row['image_id']}"
    if row["pos_labels"]:
        selector = int(sha256(row["id"].encode()).hexdigest(), 16)
        flipped = row["pos_labels"][selector % len(row["pos_labels"])]
        others = [label for label in row["pos_labels"] if label != flipped]
        absent = [label for label in pilot.CLASSES if label not in row["pos_labels"]]
        replacement = absent[selector % len(absent)] if absent and selector % 3 == 0 else None
        if replacement:
            others.append(replacement)
        if others:
            row["hard_neg_text"] = (
                f"The chest radiograph shows {pilot.phrase(others)}. No evidence of {pilot.phrase([flipped])}."
            )
        elif selector % 3 == 1:
            row["hard_neg_text"] = "The chest radiograph is normal without acute cardiopulmonary findings."
    return row


def roco_record(raw, article):
    image_id = raw["image_id"]
    modalities = set(raw["cui"] or []) & MODALITIES.keys()
    caption = raw["caption"]
    if len(modalities) != 1 or not caption or not caption.strip():
        return None
    modality = MODALITIES[next(iter(modalities))]
    return record("rocov2", image_id, modality=modality, ontology="rocov2", text=caption, pmcid=article)


def build_shards(stage, cache, executor, exclusions, articles, repo, count, rejected):
    source = "nih14" if repo == pilot.NIH else "rocov2"

    def build_shard(index):
        checkpoint = stage / f".{source}-{index:02d}.json"
        if checkpoint.is_file():
            rows, reasons = json.loads(checkpoint.read_text())
            return index, rows, reasons
        path = download(cache, repo, f"data/train-{index:05d}-of-{count:05d}.parquet")
        rows, reasons = [], Counter()
        for raw in parquet_rows(path):
            if source == "nih14":
                row = nih_record(raw)
            else:
                article = articles.get(raw["image_id"])
                if not article:
                    reasons["unverified_pmcid"] += 1
                    continue
                row = roco_record(raw, article)
            if row is None:
                reasons["modality_or_caption"] += 1
                continue
            row, reason = render(stage, exclusions, row, raw["image"]["bytes"])
            if row:
                rows.append(row)
            else:
                reasons[reason] += 1
        save_checkpoint(checkpoint, [rows, reasons])
        return index, rows, reasons

    result = []
    with ThreadPoolExecutor(max_workers=min(12, executor._max_workers)) as shards:
        for index, rows, reasons in shards.map(build_shard, range(count)):
            result.extend(rows)
            rejected.update(reasons)
            print(f"{source} shard {index + 1}/{count}: {len(result):,} accepted", flush=True)  # noqa: T201
    return result


def flip_side(match):
    original = match[0]
    opposite = {"left": "right", "right": "left"}[original.lower()]
    return opposite.upper() if original.isupper() else opposite.capitalize() if original.istitle() else opposite


def rex_record(raw, view, suffix):
    findings, impression = (raw[name].strip() for name in ("Findings", "Impression"))
    patient, study = raw["PatientID"], raw["StudyInstanceUid"]
    image_id = sha256(f"{patient}/{study}".encode()).hexdigest()[:32]
    selector = int(image_id, 16)
    pos, neg, suspected = full.assertions(findings, impression)
    normal = bool(full.NORMAL.search(impression)) and not suspected
    hard_neg = full.counterfactual(pos, neg, selector)
    if pos and neg and selector % 2:
        hard_neg += f" There is {pilot.phrase([neg[selector % len(neg)]])}."
    if normal and hard_neg is None:
        hard_neg = "The frontal chest radiograph shows acute pulmonary edema."
    text = f"Findings: {findings}\nImpression: {impression}"
    swapped = pilot.SIDE.sub(flip_side, text)
    if swapped != text and (selector % 2 or not hard_neg):
        hard_neg = swapped
    return record(
        "rexgradient",
        image_id + suffix,
        modality="radiograph",
        ontology="cxr14_rex",
        text=text,
        short=impression,
        view=view,
        patient_id=patient,
        study_id=study,
        pos_labels=pos,
        neg_labels=neg,
        hard_neg_text=hard_neg,
        explicit_normal=normal,
    )


def collect_pending(pending, rows, rejected):
    row, reason = pending.popleft().result()
    if row:
        rows.append(row)
    else:
        rejected[reason] += 1


def stream_rex(cache, headers, sink, stop, errors, transfers=20):
    ranges = iter(full.archive_ranges())
    pending = deque()
    range_root = cache / f"rex-archive-{full.REX_REVISION}"
    range_root.mkdir(parents=True, exist_ok=True)

    def range_path(part, start, end):
        return range_root / f"{part:02d}-{start:011d}-{end:011d}"

    def find_cached(part, start, end):
        path = range_path(part, start, end)
        if path.is_file() and path.stat().st_size == end - start + 1:
            return path
        return None

    def fetch(part, start, end):
        if cached := find_cached(part, start, end):
            return cached
        path = range_path(part, start, end)
        payload = full.fetch_range(headers, part, start, end, stop)
        if len(payload) != end - start + 1:
            if stop.is_set():
                return None
            raise OSError(f"Incomplete ReXGradient download for part {part} bytes {start}-{end}")
        partial = path.with_suffix(".partial")
        partial.write_bytes(payload)
        partial.replace(path)
        return path

    def resolve_range(location, future):
        while not stop.is_set():
            if cached := find_cached(*location):
                future.cancel()
                return cached
            try:
                return future.result(timeout=2)
            except TimeoutError:
                continue
            except OSError:
                if cached := find_cached(*location):
                    return cached
                raise
        return None

    try:
        with sink, ThreadPoolExecutor(max_workers=transfers) as pool:

            def submit():
                if location := next(ranges, None):
                    pending.append((location, pool.submit(fetch, *location)))

            for _ in range(transfers):
                submit()
            try:
                while pending and not stop.is_set():
                    location, future = pending.popleft()
                    part, start, _ = location
                    path = resolve_range(location, future)
                    if stop.is_set():
                        break
                    submit()
                    if start == 0 or start % (16 * 64 * 2**20) == 0:
                        print(f"ReXGradient archive part {part:02d}, offset {start // 2**30} GiB", flush=True)  # noqa: T201
                    with path.open("rb") as stream:
                        shutil.copyfileobj(stream, sink, length=2**20)
            finally:
                stop.set()
                for _, future in pending:
                    future.cancel()
    except BrokenPipeError:
        if not stop.is_set():
            errors.append(RuntimeError("ReXGradient decompressor closed its input"))
    except Exception as error:
        errors.append(error)


def build_rex(stage, cache, executor, exclusions, rejected):
    members = {}
    for raw in rex_metadata(cache, "train"):
        if not all(raw.get(key) for key in ("Findings", "Impression", "PatientID", "StudyInstanceUid")):
            rejected["incomplete_metadata"] += 1
            continue
        choices = sorted(
            (path, view.upper().strip())
            for path, view in zip(raw["ImagePath"], raw["ImageViewPosition"], strict=True)
            if path and view and view.upper().strip() in FRONTAL
        )
        if not choices:
            rejected["no_frontal"] += 1
            continue
        for index, (path, view) in enumerate(choices):
            row = rex_record(raw, view, f":{index}" if index else "")
            if exclusions.rejects_identity(row):
                rejected["eval_identity"] += 1
                continue
            member = full.rex_key(path)
            if member in members:
                raise ValueError(f"Duplicate ReXGradient image metadata for {member}")
            members[member] = row

    rows, pending, errors = [], deque(), []
    stop = Event()
    headers = {"Authorization": "Bearer " + full._resolve_hf_token()}
    with subprocess.Popen(["zstd", "-qdc"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        producer = Thread(target=stream_rex, args=(cache, headers, process.stdin, stop, errors), daemon=True)
        producer.start()
        try:
            with tarfile.open(fileobj=process.stdout, mode="r|", bufsize=2**20) as archive:
                for member in archive:
                    if not member.isfile() or not member.name.endswith(".png"):
                        continue
                    row = members.pop(full.rex_key(member.name), None)
                    if row:
                        pending.append(
                            executor.submit(render, stage, exclusions, row, archive.extractfile(member).read())
                        )
                    if len(pending) >= 2 * executor._max_workers:
                        collect_pending(pending, rows, rejected)
                    if not members:
                        break
                while pending:
                    collect_pending(pending, rows, rejected)
        finally:
            stop.set()
            process.stdout.close()
            if process.poll() is None:
                process.terminate()
            producer.join()
    if errors:
        raise RuntimeError("ReXGradient archive stream failed") from errors[0]
    if members:
        raise ValueError(f"ReXGradient archive missing {len(members)} eligible frontal images")
    return rows


def build_medpix(stage, cache, executor, exclusions, rejected):
    cases = defaultdict(list)
    for raw in parquet_rows(download(cache, MEDPIX, "data/train-00000-of-00001.parquet")):
        case, caption = raw["u_id"], (raw["caption"] or "").strip()
        modality = {"CT": "CT", "MR": "MRI", "MRI": "MRI"}.get((raw["type"] or "").upper())
        if case and caption and modality and raw["image"]:
            row = record(
                "medpix",
                case,
                modality=modality,
                ontology="medpix",
                text=caption,
                study_id=f"medpix:{case}",
                view=raw["plane"],
            )
            cases[case].append((row, raw["image"]["bytes"]))
        else:
            rejected["modality_or_caption"] += 1

    def choose_figure(figures):
        reasons = Counter()
        for index, (row, image) in enumerate(figures):
            row, reason = render(stage, exclusions, row, image)
            if row:
                reasons["case_duplicate"] += len(figures) - index - 1
                return row, reasons
            reasons[reason] += 1
        return None, reasons

    rows = []
    for row, reasons in executor.map(choose_figure, cases.values()):
        rejected.update(reasons)
        if row:
            rows.append(row)
    return rows


def build_pmc(stage, cache, executor, exclusions, rejected):
    candidates = {}
    with download(cache, PMC, "train.jsonl").open() as stream:
        for line in stream:
            raw = json.loads(line)
            caption = (raw["caption"] or "").strip()
            article = pmcid(raw["image"])
            if not article or article != pmcid(raw.get("pmcid")):
                rejected["missing_or_conflicting_pmcid"] += 1
                continue
            if article in exclusions.ids["pmcid"] or text_key(caption) in exclusions.roco_text:
                rejected["eval_article_or_caption"] += 1
                continue
            if len(caption.split()) < 6 or NON_RADIOLOGY.search(caption):
                rejected["non_radiology_caption"] += 1
                continue
            modalities = [m for m, pattern in CAPTION_MODALITY.items() if pattern.search(caption)]
            if len(modalities) != 1:
                rejected["ambiguous_or_missing_modality"] += 1
                continue
            candidates[raw["image"]] = record(
                "pmc_oa", raw["image"], modality=modalities[0], ontology="pmc_oa_rad", text=caption, pmcid=article
            )
    rows, seen_text = [], set()
    with zipfile.ZipFile(download(cache, PMC, "images.zip")) as archive:
        members = {Path(p).name: p for p in archive.namelist() if Path(p).name in candidates}
        order = sorted(members, key=lambda p: sha256(p.encode()).digest())

        def encode(row):
            return render(stage, exclusions, row, archive.read(members[row["id"].split(":", 1)[1]]))

        for start in range(0, len(order), 2 * executor._max_workers):
            batch = {}
            for name in order[start : start + 2 * executor._max_workers]:
                row = candidates[name]
                caption = text_key(row["text_long"])
                if caption in seen_text or caption in batch:
                    rejected["duplicate_caption"] += 1
                else:
                    batch[caption] = row
            for row, reason in executor.map(encode, batch.values()):
                if row and len(rows) < 45_000:
                    seen_text.add(text_key(row["text_long"]))
                    rows.append(row)
                elif row:
                    (stage / row["image"]).unlink()
                else:
                    rejected[reason] += 1
            if len(rows) == 45_000:
                break
    return rows


def chestx_fingerprints(cache, executor):
    def fingerprint(raw):
        source = BytesIO(raw["image"]["bytes"])
        encoded = BytesIO()
        with Image.open(source) as image:
            image.convert("L").save(encoded, "JPEG", quality=95)
        with Image.open(encoded) as image:
            return sha256(image.tobytes()).hexdigest(), f"{raw['split']}_{raw['image_id']}"

    fingerprints = defaultdict(set)
    for split, count in (("train", 7), ("test", 2)):
        for index in range(count):
            path = download(cache, CHESTX_IMAGES, f"data/{split}-{index:05d}-of-{count:05d}.parquet")
            raws = parquet_rows(path, ["image", "image_id"])
            # Bound image bytes queued for fingerprinting.
            while batch := list(islice(raws, 32)):
                for digest, stem in executor.map(fingerprint, ({**row, "split": split} for row in batch)):
                    fingerprints[digest].add(stem)
    return fingerprints


def link_chestx(cache, executor, fingerprints):
    def match_shard(index):
        path = download(cache, pilot.NIH, f"data/train-{index:05d}-of-00032.parquet")
        matches = defaultdict(set)
        for row in parquet_rows(path, ["image_id", "image"]):
            with Image.open(BytesIO(row["image"]["bytes"])) as image:
                digest = sha256(image.convert("L").tobytes()).hexdigest()
            for stem in fingerprints.get(digest, ()):
                matches[stem].add(row["image_id"])
        return matches

    linked = defaultdict(set)
    for matches in executor.map(match_shard, range(32)):
        for stem, image_ids in matches.items():
            linked[stem].update(image_ids)
    return {stem: next(iter(image_ids)) for stem, image_ids in linked.items() if len(image_ids) == 1}


def build_local(stage, executor, exclusions, nih, mapping, rejected):
    by_image = {row["image_id"]: row for row in nih}
    rows = []
    for source in pilot.LOCAL_SOURCES:
        candidates = pilot.local_candidates(source)
        if not candidates:
            raise ValueError(f"Missing local Omni candidates for {source} in {pilot.POOL}")

        def encode(item, source=source):
            row, path = item
            row.update(patient_id=None, study_id=None, view=None, known_ontology=None)
            if source == "chestx_det":
                linked = by_image.get(mapping.get(row["image_id"]))
                if not linked:
                    return None, "nih_training_patient_unverified"
                for field in ("patient_id", "study_id", "view"):
                    row[field] = linked[field]
            elif source == "grazpedwri":
                row["patient_id"] = row["group"].removeprefix("grazpedwri:")
            return render(stage, exclusions, row, path)

        for row, reason in executor.map(encode, candidates):
            if row:
                rows.append(row)
            else:
                rejected[source][reason] += 1
    return rows


def build_coco(stage, cache, executor, exclusions, rejected):
    meta = {Path(raw["file_name"]).stem: raw for raw in parquet_rows(download(cache, COCO, COCO_TRAIN))}
    first_captions = {}
    for index in range(12):
        path = download(cache, COCO_CAPTIONS, f"{index:05d}.parquet")
        for raw in parquet_rows(path, ["url", "caption"]):
            if raw["caption"]:
                first_captions[Path(raw["url"]).stem] = raw["caption"].strip()
    rows, selected, seen_phashes, pending = [], set(), set(), deque()

    def collect():
        row, reason = pending.popleft().result()
        if not row:
            rejected[reason] += 1
        elif len(rows) == 15_000 or row["source_phash"] in seen_phashes:
            (stage / row["image"]).unlink()
        else:
            seen_phashes.add(row["source_phash"])
            rows.append(row)

    for index in range(36):
        path = download(cache, COCO_IMAGES, f"data/train-{index:05d}-of-00036.parquet")
        for raw in parquet_rows(path, ["image"]):
            image = raw["image"]
            image_id = Path(image["path"]).stem
            annotation = meta.get(image_id)
            if not annotation or image_id in selected:
                continue
            flickr_id = photo_id(annotation["flickr_url"])
            if not flickr_id:
                rejected["unverified_flickr_id"] += 1
                continue
            captions = [c.strip() for c in annotation["captions"] if c.strip()]
            if not captions:
                continue
            caption = first_captions.get(image_id)
            if caption not in captions:
                caption = captions[0]
            row = record(
                "coco_replay",
                image_id,
                modality="natural",
                ontology="natural_replay",
                text=caption,
                short=caption,
                flickr_id=flickr_id,
            )
            if exclusions.rejects_identity(row):
                rejected["eval_identity"] += 1
                continue
            selected.add(image_id)
            pending.append(executor.submit(render, stage, exclusions, row, image["bytes"]))
            if len(pending) >= 2 * executor._max_workers:
                collect()
            if len(rows) == 15_000:
                break
        while pending:
            collect()
        print(f"COCO shard {index + 1}: {len(rows):,} accepted", flush=True)  # noqa: T201
        if len(rows) == 15_000:
            break
    if len(rows) != 15_000:
        raise ValueError(f"Only {len(rows)} verified COCO replay images available")
    return rows


def build_pairs(train):
    buckets = defaultdict(list)
    for row in train:
        if row["source"] not in {"nih14", "rexgradient"} or row["view"] not in FRONTAL:
            continue
        if row["pos_labels"] or row["source"] == "nih14" or row.get("explicit_normal"):
            buckets[frozenset(row["pos_labels"])].append(row)
    variants = [frozenset([label]) for label in pilot.CLASSES]
    variants += [frozenset(pair) for pair in full.combinations(pilot.CLASSES, 2)]
    edges = defaultdict(lambda: defaultdict(list))
    for left in buckets:
        for diff in variants:
            right = left ^ diff
            if right not in buckets or tuple(sorted(left)) >= tuple(sorted(right)):
                continue
            kind = "sick_vs_sick" if left else "normal_vs_sick"
            for label in sorted(diff):
                edges[kind][label].append((left, right))
    rng = random.Random("42/sota/delta")
    pairs, used = [], set()
    for kind, total in PAIR_TOTALS.items():
        labels = sorted(edges[kind])
        if set(labels) != set(pilot.CLASSES):
            raise ValueError(f"{kind} lacks coverage for {set(pilot.CLASSES) - set(labels)}")
        targets = labels + sorted(RARE)
        weights = {label: [len(buckets[a]) * len(buckets[b]) for a, b in edges[kind][label]] for label in labels}
        for index in range(total):
            label = targets[(index // 2) % len(targets)]
            for _ in range(5000):
                left, right = rng.choices(edges[kind][label], weights=weights[label])[0]
                a, b = rng.choice(buckets[left]), rng.choice(buckets[right])
                identity = tuple(sorted((a["id"], b["id"])))
                if identity in used or a["patient_id"] == b["patient_id"] or a["phash"] == b["phash"]:
                    continue
                used.add(identity)
                break
            else:
                raise ValueError(f"Ran out of unique {kind} pairs for {label}")
            if (label in right) != (index % 2 == 0):
                a, b, left, right = b, a, right, left
            added, removed = sorted(right - left), sorted(left - right)
            pairs.append(
                {
                    "id": f"raddelta:sota:{len(pairs):06d}",
                    "image_a": a["image"],
                    "image_b": b["image"],
                    "pos_a": a["pos_labels"],
                    "pos_b": b["pos_labels"],
                    "added_findings": added,
                    "removed_findings": removed,
                    "delta_text_ab": full.delta_text(added, removed, rng),
                    "delta_text_ba": full.delta_text(removed, added, rng),
                    "pair_type": kind,
                }
            )
    rng.shuffle(pairs)
    return pairs


def exact_minimum(train, evaluation, threshold):
    if not evaluation:
        return None
    for radius in range(threshold + 1):
        index = full.HashIndex(evaluation, radius=radius)
        if any(map(index.matches, train)):
            return radius
    index = full.HashIndex(evaluation, radius=threshold + 1)
    if any(map(index.matches, train)):
        return threshold + 1
    reference = np.array(list(evaluation), dtype=np.uint64)
    values = np.array(list(train), dtype=np.uint64)
    minimum = 64
    for start in range(0, len(values), 128):
        scores = np.bitwise_count(values[start : start + 128, None] ^ reference)
        minimum = min(minimum, int(scores.min()))
        if minimum == threshold + 2:
            break
    return minimum


def verify_pairs(root, rows):
    by_image = {row["image"]: row for row in rows}
    pairs = pilot.read_jsonl(root / "train_delta_pairs.jsonl")
    kinds, added, removed, seen = Counter(), Counter(), Counter(), set()
    for pair in pairs:
        a, b = (by_image[pair[name]] for name in ("image_a", "image_b"))
        left, right = set(a["pos_labels"]), set(b["pos_labels"])
        identity = tuple(sorted((a["id"], b["id"])))
        kind = "sick_vs_sick" if left and right else "normal_vs_sick"
        if (
            identity in seen
            or any(row["view"] not in FRONTAL for row in (a, b))
            or a["patient_id"] == b["patient_id"]
            or not 1 <= len(left ^ right) <= 2
            or pair["pair_type"] != kind
            or pair["pos_a"] != a["pos_labels"]
            or pair["pos_b"] != b["pos_labels"]
            or pair["added_findings"] != sorted(right - left)
            or pair["removed_findings"] != sorted(left - right)
        ):
            raise ValueError(f"Invalid delta pair {pair['id']}")
        seen.add(identity)
        kinds[kind] += 1
        added.update(pair["added_findings"])
        removed.update(pair["removed_findings"])
    if kinds != PAIR_TOTALS or set(added) != set(pilot.CLASSES) or set(removed) != set(pilot.CLASSES):
        raise ValueError("Delta pair counts or directional class coverage are incomplete")
    return {"by_type": kinds, "class_added": added, "class_removed": removed}


def audit(root, data, cache, executor):
    rows = pilot.read_jsonl(root / "train.jsonl")
    provenance = pilot.read_jsonl(root / "train_provenance.jsonl")
    by_id = {row["id"]: row for row in provenance}
    paths = {row["image"] for row in rows}
    if (
        len(rows) != len(paths)
        or len(rows) != len(by_id)
        or len(provenance) != len(rows)
        or {row["id"] for row in rows} != by_id.keys()
        or any(set(row) != set(SCHEMA) for row in rows)
    ):
        raise ValueError("Training manifest cardinality or schema mismatch")
    if paths != {p.relative_to(root).as_posix() for p in (root / "train_images").glob("*/*.jpg")}:
        raise ValueError("Training image inventory mismatch")

    def verify_image(row):
        with Image.open(root / row["image"]) as image:
            if image.mode != "RGB" or image.format != "JPEG" or not valid_size(image.size):
                raise ValueError(f"Invalid training JPEG {row['image']}")
            return full.image_hashes(image), max(image.size)

    sizes = Counter()
    for start in range(0, len(rows), 256):
        batch = rows[start : start + 256]
        for row, (hashes, size) in zip(batch, executor.map(verify_image, batch), strict=True):
            row.update(by_id[row["id"]])
            row.update(hashes)
            sizes[row["source"], size] += 1

    _, references = load_evaluation(data, cache, executor)
    reports = {}
    groups = {
        "radiology": [row for row in rows if row["source"] != "coco_replay"],
        "coco_replay": [row for row in rows if row["source"] == "coco_replay"],
    }
    for filename, evaluation in references.items():
        overlaps = {
            field: len(({key(r.get(field)) for r in rows} & {key(r.get(field)) for r in evaluation}) - {None})
            for field in IDENTITIES
        }
        if any(overlaps.values()):
            raise ValueError(f"Identity leakage in {filename}: {overlaps}")
        report = {"identity_overlaps": overlaps, "reference_entries": len(evaluation)}
        for group, subset in groups.items():
            threshold = 4 if group == "coco_replay" and "flickr8k" in filename else 2
            distances = {}
            for name in HASHES:
                hashes = Exclusions.hashes(evaluation, name)
                distance = exact_minimum(Exclusions.hashes(subset, name), hashes, threshold)
                if distance is not None and distance <= threshold:
                    raise ValueError(f"{group} has {name} leakage in {filename}: distance {distance}")
                distances[name] = distance
            report[group] = distances
        reports[filename] = report
        print(f"Audited {filename}", flush=True)  # noqa: T201
    roco_text = Exclusions(references).roco_text
    if any(text_key(row["text_long"]) in roco_text for row in rows if row["source"] == "pmc_oa"):
        raise ValueError("PMC-OA shares a normalized ROCOv2 evaluation caption")
    for filename in DEV:
        original = (data / filename).read_bytes()
        local = root / Path(filename).name
        if local.read_bytes() != original:
            raise ValueError(f"Dev manifest differs from {filename}")
        for row in pilot.read_jsonl(local):
            for field in ("image", "image_a", "image_b"):
                if field in row and not (root / row[field]).is_file():
                    raise ValueError(f"Missing copied evaluation image {row[field]}")

    counts = Counter(row["source"] for row in rows)
    required_sources = {"nih14", "rocov2", "rexgradient", "medpix", "pmc_oa", "coco_replay", *pilot.LOCAL_SOURCES}
    if set(counts) != required_sources or not 250_000 <= len(rows) <= TRAIN_LIMIT or counts["coco_replay"] != 15_000:
        raise ValueError(f"Incomplete training source coverage: {dict(counts)}")
    nih = [row for row in rows if row["source"] == "nih14"]
    labels = Counter(label for row in nih for label in (row["pos_labels"] or ["No Finding"]))
    return {
        "train_images": len(rows),
        "train_by_source": counts,
        "nih14_by_class": {label: labels[label] for label in (*pilot.CLASSES, "No Finding")},
        "rocov2_by_modality": Counter(row["modality"] for row in rows if row["source"] == "rocov2"),
        "longest_edge_by_source": {
            source: {"min": min(values), "max": max(values), "at_768": sizes[source, 768]}
            for source in sorted({s for s, _ in sizes})
            if (values := [size for s, size in sizes if s == source])
        },
        "train_delta_pairs": verify_pairs(root, rows),
        "leakage_audit": reports,
    }


def copy_dev(stage, data):
    for filename in DEV:
        shutil.copyfile(data / filename, stage / Path(filename).name)
    target = (data / "full_2d/images").resolve(strict=True)
    link = stage / "images"
    if not link.is_symlink():
        link.symlink_to(target, target_is_directory=True)
    elif link.resolve() != target:
        raise ValueError(f"Unexpected development image target {link}")


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload))
    temporary.replace(path)


def build(stage, data, cache, executor, mapping):
    articles, references = load_evaluation(data, cache, executor)
    exclusions = Exclusions(references)
    rejected = defaultdict(Counter)
    copy_dev(stage, data)

    jobs = {
        "nih14": (build_shards, pilot.NIH, 32),
        "rocov2": (build_shards, pilot.ROCO, 27),
        "rexgradient": (build_rex,),
        "medpix": (build_medpix,),
        "pmc_oa": (build_pmc,),
        "coco_replay": (build_coco,),
    }

    def checkpoint_source(source, builder, args):
        path = stage / f".{source}.json"
        if source == "medpix":
            path = stage / ".medpix-case-dedup.json"
        if path.is_file():
            rows, reasons = json.loads(path.read_text())
            rejected[source].update(reasons)
            return rows
        rows = builder(*args, rejected[source])
        save_checkpoint(path, [rows, rejected[source]])
        return rows

    with ThreadPoolExecutor(max_workers=len(jobs) + 1) as sources:
        links = None
        if mapping is None:
            links = sources.submit(chestx_fingerprints, cache, executor)
        futures = {}
        for source, (builder, *config) in jobs.items():
            shared = (stage, cache, executor, exclusions)
            args = (*shared, articles, *config) if builder is build_shards else shared
            futures[sources.submit(checkpoint_source, source, builder, args)] = source
        built, failures = {}, {}
        for future in as_completed(futures):
            source = futures[future]
            try:
                built[source] = future.result()
            except Exception as error:
                failures[source] = error
                print(f"{source} failed: {error}", flush=True)  # noqa: T201
            else:
                print(f"{source}: {len(built[source]):,} accepted", flush=True)  # noqa: T201
        if failures:
            raise ExceptionGroup("Source builds failed", list(failures.values()))
    if links is not None:
        mapping = link_chestx(cache, executor, links.result())
    local = build_local(stage, executor, exclusions, built["nih14"], mapping, rejected)
    train = [row for source in jobs if source != "pmc_oa" for row in built[source]] + local
    remaining = max(0, TRAIN_LIMIT - len(train))
    train.extend(built["pmc_oa"][:remaining])
    surplus = built["pmc_oa"][remaining:]
    for row in surplus:
        (stage / row["image"]).unlink(missing_ok=True)
    if surplus:
        rejected["pmc_oa"]["dataset_row_budget"] += len(surplus)
    pairs = build_pairs(train)
    random.Random(pilot.SEED).shuffle(train)
    pilot.write_jsonl(stage / "train.jsonl", ({field: row[field] for field in SCHEMA} for row in train))
    pilot.write_jsonl(
        stage / "train_provenance.jsonl",
        (
            {
                field: row[field]
                for field in ("id", "pmcid", "flickr_id", "source_phash", "source_dhash")
                if field in row
            }
            for row in train
        ),
    )
    pilot.write_jsonl(stage / "train_delta_pairs.jsonl", pairs)
    stats = audit(stage, data, cache, executor)
    stats["rejections_by_source"] = dict(rejected)
    stats["source_revisions"] = {**REVISIONS, "rocov2_publisher_metadata": ROCO_METADATA_REVISION}
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=pilot.ROOT.parent / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--omni-pool", type=Path, default=pilot.POOL)
    parser.add_argument(
        "--chestx-det-nih-map", type=Path, help="JSON object mapping pool image stems to NIH image IDs"
    )
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    output = (args.output or args.data_root / "sota_2d").resolve()
    cache = args.cache or output.parent / ".cache"
    pilot.POOL = args.omni_pool
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        if args.verify_only:
            stats = audit(output, args.data_root, cache, executor)
        else:
            if output.exists() and any(output.iterdir()):
                raise FileExistsError(f"Output directory is nonempty: {output}")
            output.parent.mkdir(parents=True, exist_ok=True)
            mapping = json.loads(args.chestx_det_nih_map.read_text()) if args.chestx_det_nih_map else None
            stage = output.with_name(f".{output.name}.building")
            with output.with_name(f".{output.name}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                stage.mkdir(exist_ok=True)
                stats = build(stage, args.data_root, cache, executor, mapping)
                (stage / "stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
                for checkpoint in stage.glob(".*.json"):
                    checkpoint.unlink()
                stage.replace(output)
    print(json.dumps(stats, indent=2, sort_keys=True), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
