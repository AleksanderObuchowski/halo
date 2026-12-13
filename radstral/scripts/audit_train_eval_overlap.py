#!/usr/bin/env python3
"""Overlap audit between training manifests and an evaluation suite: shared ids and patients, identical and
near-identical images, identical texts. Writes one JSON report of counts and example pairs."""

import argparse
import hashlib
import json
import logging
import multiprocessing
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import PIL
import scipy
from PIL import Image
from scipy.fft import dct

logger = logging.getLogger(__name__)

IMAGE_FIELDS = ("image", "image_a", "image_b", "img1", "img2")
VOLUME_FIELDS = ("volume_path", "volume_a_path", "volume_b_path", "volume_a", "volume_b")
ID_FIELDS = {
    "row_id": ("id", "id1", "id2"),
    "image_id": ("image_id", "volume_id", "volume_a_id", "volume_b_id", "source_volume_id"),
    "study_id": ("study_id", "series_id"),
    "patient_id": ("patient_id", "patient_id1", "patient_id2"),
}
ID_KINDS = ("row_id", "image_id", "study_id", "item_id", "patient_id")
FILE_STEM_LABEL = "file stem of {field}"
NIH14_PREFIX_LABEL = "nih14 file-name prefix"
SHARED_MEDIA_LABEL = "row sharing the media file"
EMPTY_IDS = frozenset({"", "none", "null", "nan"})
NIH14_FILE_NAME = re.compile(r"(\d{8})_\d{3}")
TEXT_KEY = re.compile(r"text|caption|report|localized|hard_neg|prompt")
PIXEL_HASH_SIDE = 256
HAMMING_THRESHOLDS = (0, 4, 8)
NEAR_DUPLICATE_HASHES = ("phash", "dhash", "phash_and_dhash")
MAX_EXAMPLES = 20
EXAMPLE_TEXT_CHARS = 200
FINGERPRINT_SPEC = f"rgb-bilinear{PIXEL_HASH_SIDE}-sha256|phash-lanczos32-dct8-median|dhash-lanczos9x8"


@dataclass
class Record:
    row_id: str
    source: str | None
    media: tuple[str, ...]
    ids: dict[str, set[str]]
    id_fields: dict[str, set[str]]


@dataclass
class Manifest:
    name: str
    file_name: str
    sha256: str
    records: list[Record] = field(default_factory=list)
    media: dict[str, str] = field(default_factory=dict)
    media_rows: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))
    id_index: dict[str, dict[str, list[int]]] = field(default_factory=dict)
    texts: dict[str, dict[str, list[int]]] = field(default_factory=dict)
    text_rows: Counter[str] = field(default_factory=Counter)
    missing: set[str] = field(default_factory=set)


@dataclass
class Fingerprints:
    media: list[str]
    frame: list[int]
    sha: list[str]
    phash: np.ndarray
    dhash: np.ndarray


@dataclass
class NearHits:
    pairs: int = 0
    eval_entries: set[int] = field(default_factory=set)
    train_mask: np.ndarray | None = None
    candidates: list[tuple[int, int, int]] = field(default_factory=list)


def normalise_id(value: Any) -> str | None:
    text = str(value).strip().lower()
    return None if value is None or text in EMPTY_IDS else text


def normalise_patient(value: Any) -> str | None:
    text = normalise_id(value)
    return str(int(text)) if text and text.isdigit() else text


def normalise_text(value: str) -> str:
    return " ".join(value.split()).casefold()


def iter_texts(row: dict[str, Any]) -> Iterator[tuple[str, str]]:
    """Yield ``(field, raw text)`` for every string under a text-named key, one level of nesting deep."""
    for key, value in row.items():
        nested = [meta for meta in value.values() if isinstance(meta, dict)] if isinstance(value, dict) else []
        for meta in nested:
            for inner, text in meta.items():
                if TEXT_KEY.search(inner) and isinstance(text, str):
                    yield f"{key}.{inner}", text
        if not TEXT_KEY.search(key):
            continue
        for text in value if isinstance(value, list) else [value]:
            if isinstance(text, str):
                yield key, text


def resolve_media(value: str, roots: list[Path]) -> tuple[str, str]:
    """Return ``(real path, path relative to its data root)``; raises on an absolute path under no root."""
    path = Path(value)
    if not path.is_absolute():
        return os.path.realpath(roots[0] / path), path.as_posix()
    for root in roots:
        if path.is_relative_to(root):
            return os.path.realpath(path), path.relative_to(root).as_posix()
    raise ValueError(f"media path {value} lies under none of the data roots {[str(r) for r in roots]}; add its root")


def collect_ids(row: dict[str, Any], media_fields: dict[str, str]) -> dict[str, dict[str, set[str]]]:
    """Map id kind -> source field -> normalised values for one manifest row."""
    found: dict[str, dict[str, set[str]]] = {kind: defaultdict(set) for kind in ID_KINDS}
    for kind, fields in ID_FIELDS.items():
        normalise = normalise_patient if kind == "patient_id" else normalise_id
        for name in fields:
            value = normalise(row.get(name))
            if value is not None:
                found[kind][name].add(value)
    for name, value in media_fields.items():
        found["image_id"][FILE_STEM_LABEL.format(field=name)].add(Path(value).stem.lower())
    for kind in ("row_id", "image_id", "study_id"):
        for name, values in found[kind].items():
            for value in values:
                found["item_id"][name].update({value, value.rsplit(":", 1)[-1]})
    for values in list(found["item_id"].values()):
        for value in values:
            match = NIH14_FILE_NAME.fullmatch(value)
            if match:
                found["patient_id"][NIH14_PREFIX_LABEL].add(str(int(match.group(1))))
    return found


def load_manifest(name: str, path: Path, roots: list[Path], wanted_texts: set[str] | None = None) -> Manifest:
    """Read a JSONL manifest. With ``wanted_texts`` only texts in that set are indexed."""
    manifest = Manifest(name=name, file_name=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            index = len(manifest.records)
            media_fields = {key: row[key] for key in (*IMAGE_FIELDS, *VOLUME_FIELDS) if isinstance(row.get(key), str)}
            keys = []
            for value in media_fields.values():
                key, relative = resolve_media(value, roots)
                manifest.media[key] = relative
                manifest.media_rows[key].append(index)
                keys.append(key)
            found = collect_ids(row, media_fields)
            manifest.records.append(
                Record(
                    row_id=str(row["id"]) if row.get("id") is not None else f"line:{line_number}",
                    source=normalise_id(row.get("source")),
                    media=tuple(keys),
                    ids={kind: set().union(*by_field.values()) for kind, by_field in found.items()},
                    id_fields={kind: set(by_field) for kind, by_field in found.items()},
                )
            )
            seen_fields = set()
            for text_field, raw in iter_texts(row):
                text = normalise_text(raw)
                if not text:
                    continue
                seen_fields.add(text_field)
                if wanted_texts is None or text in wanted_texts:
                    rows = manifest.texts.setdefault(text_field, {}).setdefault(text, [])
                    if not rows or rows[-1] != index:
                        rows.append(index)
            manifest.text_rows.update(seen_fields)
    return manifest


def inherit_ids_across_shared_media(manifests: list[Manifest]) -> None:
    """Give every row the patient ids, item ids and source of single-media rows naming the same file."""
    owners: dict[str, tuple[set[str], set[str], set[str]]] = {}
    for manifest in manifests:
        for record in manifest.records:
            if len(record.media) == 1:
                patients, items, sources = owners.setdefault(record.media[0], (set(), set(), set()))
                patients.update(record.ids["patient_id"])
                items.update(record.ids["item_id"])
                sources.update([record.source] if record.source else [])
    for manifest in manifests:
        for record in manifest.records:
            before = len(record.ids["patient_id"]), len(record.ids["item_id"])
            inherited_sources: set[str] = set()
            for key in record.media:
                patients, items, sources = owners.get(key, (set(), set(), set()))
                record.ids["patient_id"] |= patients
                record.ids["item_id"] |= items
                inherited_sources |= sources
            if record.source is None and inherited_sources:
                record.source = "+".join(sorted(inherited_sources))
            after = len(record.ids["patient_id"]), len(record.ids["item_id"])
            for kind, grew in (("patient_id", after[0] > before[0]), ("item_id", after[1] > before[1])):
                if grew:
                    record.id_fields[kind].add(SHARED_MEDIA_LABEL)


def build_id_index(manifest: Manifest) -> None:
    manifest.id_index = {kind: defaultdict(list) for kind in ID_KINDS}
    for index, record in enumerate(manifest.records):
        for kind, values in record.ids.items():
            for value in values:
                manifest.id_index[kind][value].append(index)


def fingerprint_image(image: Image.Image) -> list[str]:
    """Return ``[pixel sha256, phash, dhash]`` as hex for one decoded image."""
    rgb = image.convert("RGB")
    fixed = rgb.resize((PIXEL_HASH_SIDE, PIXEL_HASH_SIDE), Image.Resampling.BILINEAR)
    gray = rgb.convert("L")
    small = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    low = dct(dct(small, axis=0), axis=1)[:8, :8]
    steps = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
    return [
        hashlib.sha256(fixed.tobytes()).hexdigest(),
        np.packbits(low > np.median(low)).tobytes().hex(),
        np.packbits(steps[:, 1:] > steps[:, :-1]).tobytes().hex(),
    ]


def fingerprint_file(path: str) -> tuple[str, int, int, list[list[str]]]:
    """Fingerprint an image file, or every frame of a ``(T, 3, H, W)`` uint8 ``frames`` array in an ``.npz``."""
    stat = os.stat(path)
    if path.endswith(".npz"):
        frames = np.load(path)["frames"]
        if frames.ndim != 4 or frames.shape[1] != 3 or frames.dtype != np.uint8:
            raise ValueError(
                f"{path}: frames has shape {frames.shape} and dtype {frames.dtype}, not (T, 3, H, W) uint8"
            )
        prints = [fingerprint_image(Image.fromarray(np.ascontiguousarray(f.transpose(1, 2, 0)))) for f in frames]
    else:
        with Image.open(path) as image:
            prints = [fingerprint_image(image)]
    return path, stat.st_size, stat.st_mtime_ns, prints


def load_hash_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    """Read cached fingerprints keyed by real path; raises when the file was written by another fingerprint spec."""
    if not cache_path.is_file():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({"spec": FINGERPRINT_SPEC}) + "\n", encoding="utf-8")
        return {}
    with cache_path.open(encoding="utf-8") as handle:
        spec = json.loads(handle.readline())["spec"]
        if spec != FINGERPRINT_SPEC:
            raise ValueError(
                f"hash cache {cache_path} holds {spec}, not {FINGERPRINT_SPEC}; delete it or pass another"
            )
        return {entry["path"]: entry for entry in map(json.loads, handle)}


def fingerprint_media(paths: set[str], cache_path: Path, workers: int) -> tuple[dict[str, list[list[str]]], set[str]]:
    """Return ``(fingerprints per existing file, missing files)``, hashing only files the cache lacks."""
    cache = load_hash_cache(cache_path)
    prints: dict[str, list[list[str]]] = {}
    missing: set[str] = set()
    todo: list[str] = []
    for path in sorted(paths):
        try:
            stat = os.stat(path)
        except FileNotFoundError:
            missing.add(path)
            continue
        entry = cache.get(path)
        if entry and entry["size"] == stat.st_size and entry["mtime_ns"] == stat.st_mtime_ns:
            prints[path] = entry["prints"]
        else:
            todo.append(path)
    logger.info("fingerprints: %d cached, %d to hash, %d missing", len(prints), len(todo), len(missing))
    if todo:
        with (
            multiprocessing.get_context("fork").Pool(workers) as pool,
            cache_path.open("a", encoding="utf-8") as handle,
        ):
            for done, (path, size, mtime_ns, hashed) in enumerate(
                pool.imap_unordered(fingerprint_file, todo, chunksize=32), start=1
            ):
                prints[path] = hashed
                handle.write(json.dumps({"path": path, "size": size, "mtime_ns": mtime_ns, "prints": hashed}) + "\n")
                if done % 50000 == 0:
                    logger.info("fingerprints: hashed %d / %d", done, len(todo))
    return prints, missing


def build_fingerprints(manifest: Manifest, prints: dict[str, list[list[str]]]) -> Fingerprints:
    media, frame, sha, phash, dhash = [], [], [], [], []
    for key in sorted(manifest.media):
        for index, (pixel_sha, perceptual, difference) in enumerate(prints.get(key, [])):
            media.append(key)
            frame.append(index)
            sha.append(pixel_sha)
            phash.append(int(perceptual, 16))
            dhash.append(int(difference, 16))
    return Fingerprints(media, frame, sha, np.array(phash, dtype=np.uint64), np.array(dhash, dtype=np.uint64))


def rows_of(manifest: Manifest, media_keys: set[str]) -> set[int]:
    return {index for key in media_keys for index in manifest.media_rows[key]}


def count_by_source(manifest: Manifest, rows: set[int]) -> dict[str, int]:
    return dict(sorted(Counter(manifest.records[i].source or "unspecified" for i in rows).items()))


def compare_ids(train: Manifest, suite: Manifest) -> tuple[dict[str, Any], dict[str, set[int]]]:
    report: dict[str, Any] = {}
    rows: dict[str, set[int]] = {}
    for kind in ID_KINDS:
        shared = sorted(train.id_index[kind].keys() & suite.id_index[kind].keys())
        train_rows = {index for value in shared for index in train.id_index[kind][value]}
        rows[f"ids.{kind}"] = train_rows
        report[kind] = {
            "shared_ids": len(shared),
            "eval_rows": len({index for value in shared for index in suite.id_index[kind][value]}),
            "train_rows": len(train_rows),
            "train_rows_by_source": count_by_source(train, train_rows),
            "examples": [
                {
                    "id": value,
                    "eval_id": suite.records[suite.id_index[kind][value][0]].row_id,
                    "train_id": train.records[train.id_index[kind][value][0]].row_id,
                    "train_rows": len(train.id_index[kind][value]),
                }
                for value in shared[:MAX_EXAMPLES]
            ],
        }
    return report, rows


def describe_pair(
    train: Manifest, train_prints: Fingerprints, suite: Manifest, suite_prints: Fingerprints, e: int, t: int
) -> dict[str, Any]:
    train_rows = train.media_rows[train_prints.media[t]]
    example = {
        "eval_id": suite.records[suite.media_rows[suite_prints.media[e]][0]].row_id,
        "eval_media": suite.media[suite_prints.media[e]],
        "train_id": train.records[train_rows[0]].row_id,
        "train_rows": len(train_rows),
        "train_media": train.media[train_prints.media[t]],
        "phash_distance": int(np.bitwise_count(train_prints.phash[t] ^ suite_prints.phash[e])),
        "dhash_distance": int(np.bitwise_count(train_prints.dhash[t] ^ suite_prints.dhash[e])),
    }
    if train_prints.media[t].endswith(".npz"):
        example["train_frame"] = train_prints.frame[t]
    return example


def compare_pixels(
    train: Manifest, train_prints: Fingerprints, suite: Manifest, suite_prints: Fingerprints
) -> tuple[dict[str, Any], dict[str, set[int]]]:
    """Count identical pixel hashes and perceptual-hash pairs within each Hamming threshold."""
    by_sha: dict[str, list[int]] = defaultdict(list)
    for t, pixel_sha in enumerate(train_prints.sha):
        by_sha[pixel_sha].append(t)
    exact = [(e, t) for e, pixel_sha in enumerate(suite_prints.sha) for t in by_sha.get(pixel_sha, [])]
    exact_train = {train_prints.media[t] for _, t in exact}
    rows = {"pixel_sha256": rows_of(train, exact_train)}
    report: dict[str, Any] = {
        "pixel_sha256": {
            "pairs": len(exact),
            "eval_images": len({suite_prints.media[e] for e, _ in exact}),
            "train_images": len(exact_train),
            "train_rows": len(rows["pixel_sha256"]),
            "train_rows_by_source": count_by_source(train, rows["pixel_sha256"]),
            "examples": [
                describe_pair(train, train_prints, suite, suite_prints, e, t) for e, t in exact[:MAX_EXAMPLES]
            ],
        }
    }
    hits = {name: {limit: NearHits() for limit in HAMMING_THRESHOLDS} for name in NEAR_DUPLICATE_HASHES}
    for e in range(len(suite_prints.sha)):
        if not len(train_prints.sha):
            break
        distances = {
            "phash": np.bitwise_count(train_prints.phash ^ suite_prints.phash[e]),
            "dhash": np.bitwise_count(train_prints.dhash ^ suite_prints.dhash[e]),
        }
        distances["phash_and_dhash"] = np.maximum(distances["phash"], distances["dhash"])
        for name, distance in distances.items():
            near = np.flatnonzero(distance <= HAMMING_THRESHOLDS[-1])
            near = near[np.argsort(distance[near], kind="stable")]
            for limit in HAMMING_THRESHOLDS:
                selected = near[distance[near] <= limit]
                if not selected.size:
                    continue
                hit = hits[name][limit]
                hit.pairs += int(selected.size)
                hit.eval_entries.add(e)
                if hit.train_mask is None:
                    hit.train_mask = np.zeros(len(train_prints.sha), dtype=bool)
                hit.train_mask[selected] = True
                hit.candidates.extend((int(distance[t]), e, int(t)) for t in selected[:MAX_EXAMPLES])
    report["near_duplicates"] = {}
    for name, by_limit in hits.items():
        report["near_duplicates"][name] = {}
        for limit, hit in by_limit.items():
            train_entries = np.flatnonzero(hit.train_mask) if hit.train_mask is not None else []
            train_media = {train_prints.media[t] for t in train_entries}
            train_rows = rows_of(train, train_media)
            rows[f"near.{name}.{limit}"] = train_rows
            report["near_duplicates"][name][f"hamming<={limit}"] = {
                "pairs": hit.pairs,
                "eval_images": len({suite_prints.media[e] for e in hit.eval_entries}),
                "train_images": len(train_media),
                "train_rows": len(train_rows),
                "train_rows_by_source": count_by_source(train, train_rows),
                "examples": [
                    describe_pair(train, train_prints, suite, suite_prints, e, t)
                    for _, e, t in sorted(hit.candidates)[:MAX_EXAMPLES]
                ],
            }
    return report, rows


def compare_texts(train: Manifest, suite: Manifest) -> tuple[dict[str, Any], dict[str, set[int]]]:
    report: dict[str, Any] = {}
    rows: dict[str, set[int]] = {}
    for eval_field, eval_texts in sorted(suite.texts.items()):
        shared: dict[str, dict[str, list[int]]] = {}
        for train_field, train_texts in train.texts.items():
            for text in eval_texts.keys() & train_texts.keys():
                shared.setdefault(text, {})[train_field] = train_texts[text]
        train_rows = {index for by_field in shared.values() for indices in by_field.values() for index in indices}
        rows[f"text.{eval_field}"] = train_rows
        by_train_field = Counter(train_field for by_field in shared.values() for train_field in by_field)
        report[eval_field] = {
            "eval_texts": len(eval_texts),
            "shared_texts": len(shared),
            "eval_rows": len({index for text in shared for index in eval_texts[text]}),
            "train_rows": len(train_rows),
            "train_rows_by_source": count_by_source(train, train_rows),
            "shared_texts_by_train_field": dict(sorted(by_train_field.items())),
            "examples": [
                {
                    "text": text[:EXAMPLE_TEXT_CHARS],
                    "eval_id": suite.records[eval_texts[text][0]].row_id,
                    "eval_rows": len(eval_texts[text]),
                    "train_id": train.records[min(i for indices in shared[text].values() for i in indices)].row_id,
                    "train_rows": len({i for indices in shared[text].values() for i in indices}),
                    "train_fields": sorted(shared[text]),
                }
                for text in sorted(shared)[:MAX_EXAMPLES]
            ],
        }
    return report, rows


def describe_manifest(manifest: Manifest, prints: Fingerprints) -> dict[str, Any]:
    sources = Counter(record.source or "unspecified" for record in manifest.records)
    id_fields: dict[str, dict[str, Counter[str]]] = {}
    for record in manifest.records:
        per_source = id_fields.setdefault(record.source or "unspecified", {})
        for kind, fields in record.id_fields.items():
            per_source.setdefault(kind, Counter()).update(fields)
    no_patient = {index for index, record in enumerate(manifest.records) if not record.ids["patient_id"]}
    return {
        "manifest": manifest.file_name,
        "manifest_sha256": manifest.sha256,
        "rows": len(manifest.records),
        "rows_by_source": dict(sorted(sources.items())),
        "media_files": len(manifest.media),
        "fingerprinted_frames": len(prints.sha),
        "missing_media_files": len(manifest.missing),
        "rows_with_missing_media": len(rows_of(manifest, manifest.missing)),
        "missing_media_examples": sorted(manifest.media[key] for key in manifest.missing)[:MAX_EXAMPLES],
        "rows_per_id_field_by_source": {
            source: {kind: dict(sorted(fields.items())) for kind, fields in sorted(kinds.items()) if fields}
            for source, kinds in sorted(id_fields.items())
        },
        "rows_without_patient_id_by_source": count_by_source(manifest, no_patient),
        "rows_per_text_field": dict(sorted(manifest.text_rows.items())),
    }


def run_audit(
    train_specs: list[tuple[str, Path, list[Path]]],
    eval_dir: Path,
    cache_path: Path,
    *,
    workers: int,
    allow_missing: bool = False,
) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, list[str]]]]]:
    """Compare every training manifest with every ``*/*.jsonl`` manifest under ``eval_dir``.

    Returns the report and, per training manifest, eval subset and overlap type, the training row ids involved.
    Raises ``FileNotFoundError`` when a row names a missing media file, unless ``allow_missing`` counts it instead.
    """
    eval_paths = sorted(eval_dir.glob("*/*.jsonl"))
    if not eval_paths:
        raise FileNotFoundError(
            f"no */*.jsonl evaluation manifest under {eval_dir}; pass the unpacked suite directory"
        )
    names = [name for name, _, _ in train_specs]
    if len(set(names)) != len(names):
        raise ValueError(f"training manifest names must be unique, got {names}")
    suites = [load_manifest(f"{path.parent.name}/{path.stem}", path, [path.parent]) for path in eval_paths]
    wanted = {text for suite in suites for texts in suite.texts.values() for text in texts}
    trains = [load_manifest(name, path, roots, wanted) for name, path, roots in train_specs]
    for group in (suites, trains):
        inherit_ids_across_shared_media(group)
        for manifest in group:
            build_id_index(manifest)

    every_media = {key for manifest in (*suites, *trains) for key in manifest.media}
    prints, missing = fingerprint_media(every_media, cache_path, workers)
    for manifest in (*suites, *trains):
        manifest.missing = missing & manifest.media.keys()
    if missing and not allow_missing:
        first = sorted(missing)[:3]
        raise FileNotFoundError(
            f"{len(missing)} media files named by manifest rows do not exist (first: {first}); restore them or "
            "set allow_missing to report their count instead"
        )
    tables = {manifest.name: build_fingerprints(manifest, prints) for manifest in (*suites, *trains)}

    overlap: dict[str, Any] = {}
    overlap_rows: dict[str, dict[str, dict[str, list[str]]]] = {}
    for train in trains:
        for suite in suites:
            ids, id_rows = compare_ids(train, suite)
            pixels, pixel_rows = compare_pixels(train, tables[train.name], suite, tables[suite.name])
            texts, text_rows = compare_texts(train, suite)
            overlap.setdefault(train.name, {})[suite.name] = {"ids": ids, **pixels, "texts": texts}
            overlap_rows.setdefault(train.name, {})[suite.name] = {
                kind: sorted(train.records[index].row_id for index in rows)
                for kind, rows in {**id_rows, **pixel_rows, **text_rows}.items()
                if rows
            }
            logger.info("compared %s with %s", train.name, suite.name)
    report = {
        "method": {
            "ids": "exact match after lower-casing; digit-only patient ids compared as integers",
            "id_kinds": {
                **{kind: list(fields) for kind, fields in ID_FIELDS.items()},
                "image_id_also": "file stems of the media path fields",
                "item_id": "row_id, image_id and study_id values pooled, each also without its prefix up to ':'",
                "patient_id_also": "integer prefix of item ids shaped like an NIH ChestX-ray14 file name",
                "shared_media": "a row also takes the item and patient ids of single-media rows naming its file",
            },
            "media_fields": [*IMAGE_FIELDS, *VOLUME_FIELDS],
            "volumes": "every frame of the (T, 3, H, W) uint8 frames array of an .npz is fingerprinted",
            "pixel_sha256": f"sha256 of RGB pixels after bilinear resize to {PIXEL_HASH_SIDE}x{PIXEL_HASH_SIDE}",
            "phash": "64 bit, 32x32 Lanczos grayscale, 8x8 low DCT block against its median",
            "dhash": "64 bit, 9x8 Lanczos grayscale, horizontal gradient sign",
            "phash_and_dhash": "pairs within the threshold on both hashes",
            "hamming_thresholds": list(HAMMING_THRESHOLDS),
            "texts": "exact match after collapsing whitespace and case-folding",
            "text_fields": f"string values under keys matching /{TEXT_KEY.pattern}/, lists and one dict level included",
            "max_examples": MAX_EXAMPLES,
            "libraries": {"numpy": np.__version__, "pillow": PIL.__version__, "scipy": scipy.__version__},
        },
        "eval_subsets": {suite.name: describe_manifest(suite, tables[suite.name]) for suite in suites},
        "train_manifests": {train.name: describe_manifest(train, tables[train.name]) for train in trains},
        "overlap": overlap,
    }
    return report, overlap_rows


def render_json(value: Any, depth: int = 0) -> str:
    """Indented JSON that keeps containers of scalars on one line."""
    items = list(value.values()) if isinstance(value, dict) else value if isinstance(value, list) else None
    if not items or not any(isinstance(item, (dict, list)) for item in items):
        return json.dumps(value, ensure_ascii=False)
    pad, end = " " * (depth + 1), " " * depth
    if isinstance(value, dict):
        body = [f"{pad}{json.dumps(key)}: {render_json(item, depth + 1)}" for key, item in value.items()]
        return "{\n" + ",\n".join(body) + f"\n{end}}}"
    return "[\n" + ",\n".join(pad + render_json(item, depth + 1) for item in value) + f"\n{end}]"


def format_table(report: dict[str, Any]) -> str:
    """One line per (training manifest, eval subset); near-duplicate cells are eval images at each threshold."""
    header = ["train", "eval", *ID_KINDS, "sha256", *NEAR_DUPLICATE_HASHES, "texts"]
    lines = [header]
    for train_name, by_suite in report["overlap"].items():
        for suite_name, cell in by_suite.items():
            near = [
                "/".join(str(by_limit[f"hamming<={limit}"]["eval_images"]) for limit in HAMMING_THRESHOLDS)
                for by_limit in (cell["near_duplicates"][name] for name in NEAR_DUPLICATE_HASHES)
            ]
            lines.append(
                [
                    train_name,
                    suite_name,
                    *(str(cell["ids"][kind]["shared_ids"]) for kind in ID_KINDS),
                    str(cell["pixel_sha256"]["eval_images"]),
                    *near,
                    str(sum(entry["shared_texts"] for entry in cell["texts"].values())),
                ]
            )
    widths = [max(len(line[column]) for line in lines) for column in range(len(header))]
    return "\n".join("  ".join(text.ljust(width) for text, width in zip(line, widths, strict=True)) for line in lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        nargs="+",
        action="append",
        required=True,
        metavar="ARG",
        help="NAME MANIFEST ROOT [ROOT ...]: relative media paths resolve under the first root; an absolute "
        "media path is reported relative to the first root containing it. Repeat per manifest.",
    )
    parser.add_argument("--eval-dir", type=Path, required=True, help="unpacked suite; every */*.jsonl is a subset")
    parser.add_argument("--output", type=Path, required=True, help="JSON report")
    parser.add_argument("--hash-cache", type=Path, required=True, help="JSONL cache of per-file fingerprints")
    parser.add_argument("--overlap-rows-out", type=Path, help="JSON with the training row ids behind every count")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="hashing processes")
    parser.add_argument("--allow-missing", action="store_true", help="count missing media files instead of raising")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    for spec in args.train:
        if len(spec) < 3:
            parser.error(f"--train needs NAME MANIFEST ROOT [ROOT ...], got {spec}")
    train_specs = [(name, Path(manifest), [Path(root) for root in roots]) for name, manifest, *roots in args.train]
    report, overlap_rows = run_audit(
        train_specs, args.eval_dir, args.hash_cache, workers=args.workers, allow_missing=args.allow_missing
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_json(report) + "\n", encoding="utf-8")
    if args.overlap_rows_out:
        args.overlap_rows_out.parent.mkdir(parents=True, exist_ok=True)
        args.overlap_rows_out.write_text(json.dumps(overlap_rows, indent=1) + "\n", encoding="utf-8")
    logger.info("%s", format_table(report))
    logger.info("near-duplicate cells: eval images within Hamming %s", "/".join(map(str, HAMMING_THRESHOLDS)))


if __name__ == "__main__":
    main()
