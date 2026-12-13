#!/usr/bin/env python
"""Build the data root that the Radstral dense-alignment and temporal-alignment recipes read.

The training manifests were produced by several builder scripts and name their images and volumes by absolute
path. This script writes one relocatable directory in the layout of the published dataset: every manifest under
``manifests/`` with paths relative to the root, and a symlink for every file a manifest names.

  manifests/train_2d.jsonl, delta_2d.jsonl, seg.jsonl, spatial_cf.jsonl, train_3d.jsonl, delta_3d.jsonl
  manifests/bhsd_slice_labels.json
  train_images/<source>/<file>      2D images
  seg_images/<source>/<file>        grounding and counterfactual images
  volumes/<source>/<file>           CT and MRI volumes
  anchors/coco_base_anchor_560.npz  base-model embeddings of the COCO rows

Rows whose id is listed in ``--exclude-ids`` are left out of ``train_2d.jsonl``.

Example:
    python radstral/scripts/build_training_root.py --source-root <dir holding radstral_v6 ... radstral_v12> \
        --exclude-ids eval_caption_overlap_ids.json --out data/radstral
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

VOLUME_DIRS = {
    "ct_rate": "ct_rate",
    "abdomen_atlas": "abdomen_atlas",
    "totalseg_mri": "totalseg_mri",
    "bhsd": "head_ct_bhsd",
}


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


class RootWriter:
    """Writes manifests and symlinks under one root and refuses two different files under one relative path."""

    def __init__(self, out: Path) -> None:
        self.out = out
        self.linked: dict[str, Path] = {}

    def link(self, relative: str, source: Path) -> str:
        """Symlink ``out/relative`` to ``source`` and return ``relative``. Raises ``FileNotFoundError`` when the
        source is missing and ``ValueError`` when ``relative`` already points at another file."""
        source = source.resolve()
        known = self.linked.get(relative)
        if known is not None:
            if known != source:
                raise ValueError(f"{relative} would name both {known} and {source}; give the sources distinct names.")
            return relative
        if not source.is_file():
            raise FileNotFoundError(f"{source}, named by a manifest row, does not exist.")
        target = self.out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink():
            target.unlink()
        os.symlink(source, target)
        self.linked[relative] = source
        return relative

    def write_manifest(self, name: str, rows: list[dict[str, Any]]) -> None:
        path = self.out / "manifests" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_2d(source_root: Path, writer: RootWriter, excluded_ids: set[str]) -> dict[str, int]:
    data = source_root / "radstral_v7/data/sota_2d"
    rows = []
    found = set()
    for row in read_jsonl(data / "train_v7.jsonl"):
        if row["id"] in excluded_ids:
            found.add(row["id"])
            continue
        writer.link(row["image"], data / row["image"])
        rows.append(row)
    if found != excluded_ids:
        raise ValueError(f"Ids to exclude that the 2D manifest does not hold: {sorted(excluded_ids - found)}")
    writer.write_manifest("train_2d.jsonl", rows)

    pairs = list(read_jsonl(data / "train_delta_pairs_v4_tf.jsonl"))
    for row in pairs:
        for key in ("image_a", "image_b"):
            writer.link(row[key], data / row[key])
    writer.write_manifest("delta_2d.jsonl", pairs)
    return {"train_2d": len(rows), "delta_2d": len(pairs)}


def build_grounding(source_root: Path, writer: RootWriter) -> dict[str, int]:
    seg_rows = []
    for row in read_jsonl(source_root / "radstral_v12/data/seg_v12_train.jsonl"):
        image = Path(row["image"])
        seg_rows.append({**row, "image": writer.link(f"seg_images/{row['source']}/{image.name}", image)})
    writer.write_manifest("seg.jsonl", seg_rows)

    pair_rows = []
    for row in read_jsonl(source_root / "radstral_v12/data/spatial_cf_v12_train.jsonl"):
        folder = "train_images/rexgradient" if row["source"] == "rexgradient" else f"seg_images/{row['source']}"
        images = {key: writer.link(f"{folder}/{Path(row[key]).name}", Path(row[key])) for key in ("img1", "img2")}
        pair_rows.append({**row, **images})
    writer.write_manifest("spatial_cf.jsonl", pair_rows)
    return {"seg": len(seg_rows), "spatial_cf": len(pair_rows)}


def build_3d(source_root: Path, writer: RootWriter) -> dict[str, int]:
    volume_rows = []
    for row in read_jsonl(source_root / "radstral_v12/data/train_3d_v12.jsonl"):
        volume = Path(row["volume_path"])
        relative = writer.link(f"volumes/{VOLUME_DIRS[row['source']]}/{volume.name}", volume)
        volume_rows.append({**row, "volume_path": relative})
    writer.write_manifest("train_3d.jsonl", volume_rows)

    pair_rows = []
    for row in read_jsonl(source_root / "radstral_v11/data/train_delta_3d_v11_clean.jsonl"):
        volumes = {
            key: writer.link(f"volumes/ct_rate/{Path(row[key]).name}", Path(row[key]))
            for key in ("volume_a_path", "volume_b_path")
        }
        pair_rows.append({**row, **volumes})
    writer.write_manifest("delta_3d.jsonl", pair_rows)
    return {"train_3d": len(volume_rows), "delta_3d": len(pair_rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--source-root", type=Path, required=True, help="directory holding radstral_v6 ... radstral_v12"
    )
    parser.add_argument("--exclude-ids", type=Path, help="JSON list of 2D row ids to leave out of train_2d.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="data root to write")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    excluded_ids = set(json.loads(args.exclude_ids.read_text(encoding="utf-8"))) if args.exclude_ids else set()
    writer = RootWriter(args.out)
    counts = build_2d(args.source_root, writer, excluded_ids)
    counts.update(build_grounding(args.source_root, writer))
    counts.update(build_3d(args.source_root, writer))

    labels = json.loads((args.source_root / "radstral_v9/data/bhsd_slice_labels_v9.json").read_text(encoding="utf-8"))
    (args.out / "manifests/bhsd_slice_labels.json").write_text(json.dumps(labels) + "\n", encoding="utf-8")
    writer.link("anchors/coco_base_anchor_560.npz", args.source_root / "radstral_v6/teachers/coco_base_anchor_560.npz")

    counts["files"] = len(writer.linked)
    (args.out / "root_stats.json").write_text(json.dumps(counts, indent=1) + "\n", encoding="utf-8")
    logger.info("Wrote %s: %s", args.out, counts)


if __name__ == "__main__":
    main()
