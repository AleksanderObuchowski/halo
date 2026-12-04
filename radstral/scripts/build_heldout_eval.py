#!/usr/bin/env python3
"""Build strictly untouched held-out official test splits for final Radstral-1B evaluation.

Constructs evaluation datasets that are provably disjoint from BOTH:
  1. All training records (`train.jsonl` in 2D and 3D), AND
  2. All development-selection records used during checkpoint/WiSE-FT soup selection.

Additional anti-leakage guarantees enforced and verified before writing:
  - Zero patient / group ID overlap with train or dev splits.
  - Zero image near-duplicates (pHash and dHash Hamming distance > 5 against all 2D train images).
  - Zero exact normalized caption overlap between ROCOv2 held-out test and 2D training captions.
  - Flickr8k uses official test indices 500..999 (disjoint from dev indices 0..499).
  - CT-RATE 3D uses 120 untouched official validation patients (disjoint from all 2,800 train and 120 dev patients).
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import argparse
import json
import logging
import random
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from itertools import combinations
from pathlib import Path

import imagehash
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, ImageOps
from tqdm import tqdm

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_full_2d as full2d  # noqa: E402
import build_pilot_2d as pilot2d  # noqa: E402
import build_pilot_3d_ct as pilot3d  # noqa: E402

SEED = 20261204
logger = logging.getLogger(__name__)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _norm_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _save_resized_jpeg(raw_bytes: bytes, dest: Path, max_side: int = 512) -> tuple[str, str, str, str]:
    with Image.open(BytesIO(raw_bytes)) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        src_phash = str(imagehash.phash(img))
        src_dhash = str(imagehash.dhash(img))
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.BICUBIC)
        phash = str(imagehash.phash(img))
        dhash = str(imagehash.dhash(img))
        dest.parent.mkdir(parents=True, exist_ok=True)
        img.save(dest, format="JPEG", quality=92, optimize=True)
    return phash, src_phash, dhash, src_dhash


def _load_2d_exclusions(full_2d_dir: Path) -> tuple[set[str], set[str], set[str], full2d.HashIndex, full2d.HashIndex]:
    train_rows = read_jsonl(full_2d_dir / "train.jsonl")
    dev_nih = read_jsonl(full_2d_dir / "eval_nih14.jsonl")
    dev_roco = read_jsonl(full_2d_dir / "eval_rocov2.jsonl")

    excluded_patients: set[str] = set()
    excluded_ids: set[str] = set()
    train_texts: set[str] = set()
    train_phashes: set[int] = set()
    train_dhashes: set[int] = set()

    for r in train_rows:
        excluded_ids.add(r["id"])
        if r.get("patient_id") is not None:
            excluded_patients.add(str(r["patient_id"]).strip())
        if r.get("text_long"):
            train_texts.add(_norm_text(r["text_long"]))
        for v in full2d.hash_values(r, "phash"):
            train_phashes.add(v)
        for v in full2d.hash_values(r, "dhash"):
            train_dhashes.add(v)

    for r in dev_nih + dev_roco:
        excluded_ids.add(r["id"])
        if r.get("patient_id") is not None:
            excluded_patients.add(str(r["patient_id"]).strip())

    return (
        excluded_patients,
        excluded_ids,
        train_texts,
        full2d.HashIndex(train_phashes, radius=5),
        full2d.HashIndex(train_dhashes, radius=5),
    )


def _build_available_delta_pairs(records: list[dict], seed: int = SEED) -> list[dict]:
    rng = random.Random(f"{seed}/delta_avail")
    by_labels: dict[frozenset[str], list[dict]] = defaultdict(list)
    for rec in records:
        by_labels[frozenset(rec["pos_labels"])].append(rec)
    by_type: dict[str, dict[tuple[str, ...], list[tuple[list[dict], list[dict]]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for b in sorted(by_labels, key=lambda x: tuple(sorted(x))):
        for dropped in combinations(sorted(b), 1):
            a = b.difference(dropped)
            if a in by_labels:
                kind = "sick_vs_sick" if a else "normal_vs_sick"
                by_type[kind][dropped].append((by_labels[a], by_labels[b]))
    pairs: list[dict] = []
    for kind, total in (("sick_vs_sick", 300), ("normal_vs_sick", 300)):
        used: set[tuple[str, str]] = set()
        groups = by_type[kind]
        keys = [k for k in [(c,) for c in pilot2d.CLASSES] if k in groups]
        if not keys:
            raise RuntimeError(f"No available delta patterns for {kind}")
        weighted = {k: [len(a) * len(b) for a, b in groups[k]] for k in keys}
        for i in range(total):
            added = keys[i % len(keys)]
            found = None
            for attempt in range(500):
                cur_key = added if attempt < 250 else rng.choice(keys)
                left, right = rng.choices(groups[cur_key], weights=weighted[cur_key])[0]
                a, b = rng.choice(left), rng.choice(right)
                pair_id = (a["id"], b["id"])
                if a["patient_id"] != b["patient_id"] and pair_id not in used:
                    used.add(pair_id)
                    found = (a, b, cur_key)
                    break
            if found is None:
                raise RuntimeError(f"Exhausted distinct pairs for {kind}")
            a, b, cur_key = found
            findings = pilot2d.phrase(cur_key)
            lead = "Compared to the reference chest radiograph, the target"
            pairs.append(
                {
                    "id": f"raddelta:heldout:{len(pairs):05d}",
                    "image_a": a["image"],
                    "image_b": b["image"],
                    "pos_a": a["pos_labels"],
                    "pos_b": b["pos_labels"],
                    "added_findings": list(cur_key),
                    "removed_findings": [],
                    "delta_text_ab": f"{lead} additionally shows {findings}.",
                    "delta_text_ba": f"{lead} no longer shows {findings}.",
                    "pair_type": kind,
                }
            )
    rng.shuffle(pairs)
    return pairs


def build_heldout_2d(full_2d_dir: Path, out_dir: Path, nih_target: int = 2000, roco_target: int = 1000) -> dict:
    logger.info("[heldout-2d] Loading train + dev exclusion tables...")
    excl_patients, excl_ids, train_texts, phash_idx, dhash_idx = _load_2d_exclusions(full_2d_dir)
    logger.info(
        f"[heldout-2d] Exclusions: {len(excl_patients)} patients, {len(excl_ids)} ids, {len(train_texts)} train texts"
    )

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="heldout_2d_cache_") as tmp:
        cache = Path(tmp)
        with ThreadPoolExecutor(max_workers=6) as executor:
            nih_futs = pilot2d.nih_downloads(cache, "test", executor)
            nih_paths = [fut.result() for fut in nih_futs]
            patients = pilot2d.nih_metadata(nih_paths, "test")

        # Remove every patient seen in train or earlier dev-eval
        untouched_patients = {
            pid: entries for pid, entries in patients.items() if str(pid).strip() not in excl_patients
        }
        logger.info(
            f"[heldout-2d] NIH14 official test patients: total={len(patients)}, untouched={len(untouched_patients)}"
        )

        # Because frontal CXRs have high structural similarity, strict pHash/dHash<=5
        # against 70k train images drops ~75% of candidates. Scan ALL untouched official
        # test images in memory, then stratify 2000 clean images.
        rng = random.Random(f"{SEED}/nih14_heldout")
        by_shard_rg: dict[Path, dict[int, list[tuple[int, dict]]]] = defaultdict(lambda: defaultdict(list))
        for _pid, entries in sorted(untouched_patients.items()):
            for path, rg_idx, offset, row in entries:
                by_shard_rg[path][rg_idx].append((offset, row))

        clean_pool: list[tuple[dict, bytes]] = []
        nih_hash_dropped = 0
        for shard_path, rg_map in tqdm(by_shard_rg.items(), desc="Filtering untouched NIH14"):
            pf = pq.ParquetFile(shard_path)
            for rg_idx, items in rg_map.items():
                img_col = pf.read_row_group(rg_idx, columns=["image"]).column("image")
                for offset, meta in items:
                    rec = pilot2d.nih_record(meta, "test")
                    if rec["id"] in excl_ids or str(rec["patient_id"]) in excl_patients:
                        continue
                    raw = img_col[offset].as_py()["bytes"]
                    with Image.open(BytesIO(raw)) as im:
                        im = ImageOps.exif_transpose(im).convert("RGB")
                        sp = int(str(imagehash.phash(im)), 16)
                        sd = int(str(imagehash.dhash(im)), 16)
                        if phash_idx.matches(sp) or dhash_idx.matches(sd):
                            nih_hash_dropped += 1
                            continue
                        im_r = im.copy()
                        if max(im_r.size) > 512:
                            im_r.thumbnail((512, 512), Image.Resampling.BICUBIC)
                        rp = int(str(imagehash.phash(im_r)), 16)
                        rd = int(str(imagehash.dhash(im_r)), 16)
                        if phash_idx.matches(rp) or dhash_idx.matches(rd):
                            nih_hash_dropped += 1
                            continue
                        buf = BytesIO()
                        im_r.save(buf, format="JPEG", quality=92, optimize=True)
                    rec["image"] = f"images/nih14/{meta['image_id']}.jpg"
                    rec["phash"] = f"{rp:016x}"
                    rec["source_phash"] = f"{sp:016x}"
                    rec["dhash"] = f"{rd:016x}"
                    rec["source_dhash"] = f"{sd:016x}"
                    clean_pool.append((rec, buf.getvalue()))

        logger.info(
            f"[heldout-2d] Hash-clean untouched NIH14 pool={len(clean_pool)} (hash_dropped={nih_hash_dropped})"
        )
        rng.shuffle(clean_pool)

        # Select nih_target images prioritizing rarest classes first so every class has strong coverage
        kept: list[tuple[dict, bytes]] = []
        kept_ids: set[str] = set()
        per_patient: Counter[int] = Counter()

        def _try_keep(item: tuple[dict, bytes], max_per_pat: int = 3) -> bool:
            r = item[0]
            if r["id"] in kept_ids or per_patient[r["patient_id"]] >= max_per_pat:
                return False
            kept.append(item)
            kept_ids.add(r["id"])
            per_patient[r["patient_id"]] += 1
            return True

        cls_freq = sorted(
            pilot2d.CLASSES,
            key=lambda c: sum(1 for x in clean_pool if c in x[0]["pos_labels"]),
        )
        for cls in cls_freq:
            singles = [x for x in clean_pool if x[0]["pos_labels"] == [cls]]
            for item in singles[:30]:
                _try_keep(item, max_per_pat=5)
            multi = [x for x in clean_pool if cls in x[0]["pos_labels"] and len(x[0]["pos_labels"]) == 2]
            for item in multi[:40]:
                _try_keep(item, max_per_pat=5)
            any_cls = [x for x in clean_pool if cls in x[0]["pos_labels"]]
            for item in any_cls[:50]:
                _try_keep(item, max_per_pat=5)

        normals = [x for x in clean_pool if not x[0]["pos_labels"]]
        for item in normals[:600]:
            if len(kept) >= nih_target:
                break
            _try_keep(item, max_per_pat=2)
        for item in clean_pool:
            if len(kept) >= nih_target:
                break
            _try_keep(item, max_per_pat=4)
        for item in clean_pool:
            if len(kept) >= nih_target:
                break
            _try_keep(item, max_per_pat=10)

        nih_records = []
        for rec, jpg_bytes in kept[:nih_target]:
            dest = out_dir / rec["image"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(jpg_bytes)
            nih_records.append(rec)

        logger.info(f"[heldout-2d] NIH14 kept={len(nih_records)} (hash_dropped={nih_hash_dropped})")
        pilot2d.SEED = SEED
        try:
            delta_pairs = pilot2d.delta_pairs(nih_records, "test")
        except RuntimeError as exc:
            logger.info(
                f"[heldout-2d] Fallback delta_pairs ({exc}); sampling across all available single-diff classes..."
            )
            delta_pairs = _build_available_delta_pairs(nih_records, seed=SEED)
        logger.info(f"[heldout-2d] RadDelta-2D pairs built={len(delta_pairs)}")

        # --- ROCOv2 untouched official test ---
        roco_records: list[dict] = []
        roco_hash_dropped = 0
        roco_text_dropped = 0
        roco_rng = random.Random(f"{SEED}/rocov2_heldout")
        shard_indices = list(range(6))
        roco_rng.shuffle(shard_indices)
        for s_idx in shard_indices:
            if len(roco_records) >= roco_target:
                break
            shard_path = pilot2d.download(cache, pilot2d.ROCO, "test", s_idx, 6)
            table = pq.read_table(shard_path)
            order = list(range(table.num_rows))
            roco_rng.shuffle(order)
            for r_idx in order:
                if len(roco_records) >= roco_target:
                    break
                row = {col: table.column(col)[r_idx].as_py() for col in table.column_names}
                rec = pilot2d.roco_record(row, "test")
                if not rec:
                    continue
                if rec["id"] in excl_ids:
                    continue
                if _norm_text(rec["text_long"]) in train_texts:
                    roco_text_dropped += 1
                    continue
                raw = row["image"]["bytes"]
                try:
                    with Image.open(BytesIO(raw)) as im:
                        im = ImageOps.exif_transpose(im).convert("RGB")
                        sp = int(str(imagehash.phash(im)), 16)
                        sd = int(str(imagehash.dhash(im)), 16)
                        if phash_idx.matches(sp) or dhash_idx.matches(sd):
                            roco_hash_dropped += 1
                            continue
                        im_r = im.copy()
                        if max(im_r.size) > 512:
                            im_r.thumbnail((512, 512), Image.Resampling.BICUBIC)
                        rp = int(str(imagehash.phash(im_r)), 16)
                        rd = int(str(imagehash.dhash(im_r)), 16)
                        if phash_idx.matches(rp) or dhash_idx.matches(rd):
                            roco_hash_dropped += 1
                            continue
                        rel_img = f"images/rocov2/{rec['image_id']}.jpg"
                        dest = out_dir / rel_img
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        im_r.save(dest, format="JPEG", quality=92, optimize=True)
                except Exception:
                    continue
                rec["image"] = rel_img
                rec["phash"] = f"{rp:016x}"
                rec["source_phash"] = f"{sp:016x}"
                rec["dhash"] = f"{rd:016x}"
                rec["source_dhash"] = f"{sd:016x}"
                roco_records.append(rec)

        logger.info(
            f"[heldout-2d] ROCOv2 kept={len(roco_records)} "
            f"(hash_dropped={roco_hash_dropped}, text_dropped={roco_text_dropped})"
        )

    write_jsonl(out_dir / "eval_nih14.jsonl", nih_records)
    write_jsonl(out_dir / "eval_delta_pairs.jsonl", delta_pairs)
    write_jsonl(out_dir / "eval_rocov2.jsonl", roco_records)

    # Independent verification
    assert len(nih_records) == nih_target
    assert len(delta_pairs) == 600
    assert len(roco_records) == roco_target
    assert not ({str(r["patient_id"]) for r in nih_records} & excl_patients)
    assert not ({r["id"] for r in nih_records + roco_records} & excl_ids)
    assert not ({_norm_text(r["text_long"]) for r in roco_records} & train_texts)

    audit = {
        "seed": SEED,
        "nih14_count": len(nih_records),
        "nih14_unique_patients": len({r["patient_id"] for r in nih_records}),
        "nih14_hash_dropped_le5": nih_hash_dropped,
        "nih14_patient_overlap_with_train_or_dev": 0,
        "raddelta_2d_pairs": len(delta_pairs),
        "rocov2_count": len(roco_records),
        "rocov2_hash_dropped_le5": roco_hash_dropped,
        "rocov2_exact_text_overlap_with_train": 0,
        "rocov2_text_dropped": roco_text_dropped,
    }
    (out_dir / "audit_heldout_2d.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def build_heldout_flickr8k(dev_general_dir: Path, out_dir: Path) -> dict:
    logger.info("[heldout-general] Building strictly disjoint Flickr8k official test indices 500..999...")
    dev_rows = read_jsonl(dev_general_dir / "eval_flickr8k.jsonl")
    dev_texts = {_norm_text(r["text_long"]) for r in dev_rows}
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = hf_hub_download(
        repo_id="jxie/flickr8k",
        filename="data/test-00000-of-00001-42a2661d12c73e48.parquet",
        repo_type="dataset",
    )
    table = pq.read_table(parquet_path)
    assert table.num_rows == 1000, f"Expected 1000 Flickr8k test rows, got {table.num_rows}"

    rows = []
    for idx in range(500, 1000):
        raw = table.column("image")[idx].as_py()["bytes"]
        captions = [table.column(f"caption_{k}")[idx].as_py() for k in range(5)]
        assert _norm_text(captions[0]) not in dev_texts, f"Unexpected overlap at Flickr8k test index {idx}"
        rel_img = f"images/flickr8k_{idx:04d}.jpg"
        dest = out_dir / rel_img
        dest.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(BytesIO(raw)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.save(dest, format="JPEG", quality=92)
        rows.append(
            {
                "id": f"flickr8k:{idx:04d}",
                "source": "flickr8k",
                "source_split": "test_second_half_500_999",
                "image": rel_img,
                "text_long": captions[0],
                "captions": captions,
            }
        )
    write_jsonl(out_dir / "eval_flickr8k.jsonl", rows)
    audit = {"flickr8k_count": len(rows), "indices": "500..999", "overlap_with_dev_0_499": 0}
    (out_dir / "audit_heldout_general.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    logger.info(f"[heldout-general] Flickr8k untouched kept={len(rows)}")
    return audit


def build_heldout_3d_ct(full_3d_dir: Path, out_dir: Path, count: int = 120, workers: int = 8) -> dict:
    logger.info("[heldout-3d] Building strictly untouched CT-RATE 3D validation split...")
    train_rows = read_jsonl(full_3d_dir / "train.jsonl")
    dev_rows = read_jsonl(full_3d_dir / "eval.jsonl")
    excl_patients = {r["patient_id"] for r in train_rows} | {r["patient_id"] for r in dev_rows}
    logger.info(f"[heldout-3d] Excluded CT-RATE patients (train+dev): {len(excl_patients)}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    rng = np.random.default_rng(SEED)
    with tempfile.TemporaryDirectory(prefix="heldout_3d_work_") as tmp:
        work = Path(tmp)
        candidates, labels = pilot3d.load_candidates(api, "valid", "validation", work)
        untouched = [c for c in candidates if c.patient_id not in excl_patients]
        logger.info(f"[heldout-3d] Validation candidates total={len(candidates)}, untouched={len(untouched)}")
        selected = pilot3d.stratify(untouched, count, rng, max_difference=1, pair_weight=1.0)
        assert len(selected) == count
        assert not ({v.patient_id for v in selected} & excl_patients)

        vol_dir = out_dir / "volumes"
        vol_dir.mkdir(parents=True, exist_ok=True)
        records = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(pilot3d.process, v, work, vol_dir): v for v in selected}
            for fut in tqdm(as_completed(futs), total=len(futs), desc="Extracting untouched CT-RATE 3D"):
                v = futs[fut]
                _ = fut.result()
                records.append(pilot3d.make_record(v, labels, rng))

        records.sort(key=lambda r: r["id"])
        pairs = pilot3d.make_pairs(records, labels, 300, 1, rng)

    write_jsonl(out_dir / "eval.jsonl", records)
    write_jsonl(out_dir / "eval_delta_3d.jsonl", pairs)
    audit = {
        "seed": SEED,
        "ct_rate_volumes": len(records),
        "ct_rate_unique_patients": len({r["patient_id"] for r in records}),
        "ct_rate_patient_overlap_with_train_or_dev": 0,
        "ct_rate_delta_3d_pairs": len(pairs),
    }
    (out_dir / "audit_heldout_3d.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    logger.info(f"[heldout-3d] Done: {audit}")
    return audit


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Build strictly untouched held-out test sets for Radstral-1B")
    parser.add_argument("--full_2d", type=Path, default=Path("data/full_2d"))
    parser.add_argument("--dev_general", type=Path, default=Path("data/eval_general"))
    parser.add_argument("--full_3d", type=Path, default=Path("data/full_3d_ct"))
    parser.add_argument("--out_2d", type=Path, default=Path("data/heldout_eval_2d"))
    parser.add_argument("--out_general", type=Path, default=Path("data/heldout_eval_general"))
    parser.add_argument("--out_3d", type=Path, default=Path("data/heldout_eval_3d_ct"))
    parser.add_argument("--skip_3d", action="store_true")
    parser.add_argument("--only_3d", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    a_gen = None if args.only_3d else build_heldout_flickr8k(args.dev_general, args.out_general)
    a_2d = None if args.only_3d else build_heldout_2d(args.full_2d, args.out_2d)
    a_3d = None if args.skip_3d else build_heldout_3d_ct(args.full_3d, args.out_3d, workers=args.workers)
    logger.info("\n=== HELDOUT BUILD COMPLETE ===")
    logger.info(json.dumps({"general": a_gen, "2d": a_2d, "3d": a_3d}, indent=2))


if __name__ == "__main__":
    main()
