#!/usr/bin/env python3
"""Extract BHSD mask labels for the exact axial frames of the v7 training set."""

import logging
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import io
import json
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

import nibabel as nib
import numpy as np

# Reuse the renderer and dataset pin from the original builder.
from scripts.v7.build_v7_3d_data import (
    BHSD_SHA,
    BHSD_URL,
    ICH,
    NEURO_WINDOWS,
    atomic_write,
    axial,
    centers,
    window,
    zip_nifti,
)
from scripts.v7.build_v7_3d_data import (
    OUT as V7_DATA,
)
from scripts.v7.build_v7_3d_data import (
    ROOT as V7_ROOT,
)

V9_ROOT = V7_ROOT.with_name("radstral_v9")
CLASS_IDS = (2, 3, 5, 1, 4)
CLASSES = [ICH[index][0] for index in CLASS_IDS]
FRAME_COUNT = 24
FRAME_SHAPE = (FRAME_COUNT, 3, 336, 336)
BRAIN_MIN_HU = -100
BRAIN_MIN_PERCENT = 5


class VerifyArchivePin(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        digest = headers.get("X-Linked-ETag")
        if digest is not None:
            if digest.strip('"') != BHSD_SHA:
                raise ValueError("Pinned BHSD archive digest differs from v7")
            self.verified = True
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class RemoteArchive(io.RawIOBase):
    """Provide ZIP directory reads and exact byte ranges from the pinned archive."""

    def __init__(self):
        verifier = VerifyArchivePin()
        verifier.verified = False
        url = BHSD_URL + "label_192.zip"
        with build_opener(verifier).open(Request(url, method="HEAD"), timeout=90) as response:
            if not verifier.verified:
                raise ValueError("Missing linked SHA-256 for pinned BHSD archive")
            self.url = response.url
            self.size = int(response.headers["Content-Length"])
        self.position = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self.position, os.SEEK_END: self.size}
        position = base[whence] + offset
        if position < 0:
            raise OSError("Negative archive offset")
        self.position = position
        return position

    def get_range(self, start, stop):
        if start >= stop:
            return b""
        spec = f"{start}-{stop - 1}"
        request = Request(self.url, headers={"Range": f"bytes={spec}"})
        with urlopen(request, timeout=90) as response:
            if response.status != 206 or response.headers.get("Content-Range") != (f"bytes {spec}/{self.size}"):
                raise ValueError(f"Unexpected BHSD archive response for range {spec}")
            data = response.read()
        if len(data) != stop - start:
            raise OSError(f"Truncated BHSD archive range {spec}")
        return data

    def read(self, size=-1):
        stop = self.size if size < 0 else min(self.position + size, self.size)
        data = self.get_range(self.position, stop)
        self.position += len(data)
        return data


def members(row):
    name = row["source_volume_id"] + ".nii.gz"
    return f"label_192/images/{name}", f"label_192/ground truths/{name}"


@contextmanager
def open_archive(rows, cache):
    if cache.is_file():
        with cache.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != BHSD_SHA:
                raise ValueError(f"BHSD archive checksum mismatch: {cache}")
        with zipfile.ZipFile(cache) as archive:
            yield archive, {"mode": "local_cache", "downloaded_member_bytes": 0}
        return

    with RemoteArchive() as remote, tempfile.TemporaryFile(dir="/tmp") as scratch:
        with zipfile.ZipFile(remote) as index:
            directory_start = index.start_dir
            offsets = sorted(info.header_offset for info in index.infolist())
            ends = dict(zip(offsets, offsets[1:] + [directory_start], strict=False))
            starts = sorted(index.getinfo(member).header_offset for row in rows for member in members(row))
        # Leave unneeded members as holes. ZIP validates each selected member's CRC.
        scratch.truncate(remote.size)
        scratch.seek(directory_start)
        scratch.write(remote.get_range(directory_start, remote.size))
        scratch.flush()

        def fetch(start):
            data = remote.get_range(start, ends[start])
            if os.pwrite(scratch.fileno(), data, start) != len(data):
                raise OSError(f"Short write at archive offset {start}")
            return len(data)

        logging.info("%s", f"Fetching {len(starts)} training ZIP members into /tmp")
        with ThreadPoolExecutor(max_workers=8) as pool:
            transferred = sum(pool.map(fetch, starts))
        with zipfile.ZipFile(scratch) as archive:
            yield archive, {"mode": "pinned_byte_ranges", "downloaded_member_bytes": transferred}


def extract(row, archive, manifest_dir):
    image_member, mask_member = members(row)
    image = zip_nifti(archive, image_member)
    mask = zip_nifti(archive, mask_member)
    if image.shape != mask.shape or len(image.shape) != 3:
        raise ValueError(f"Image and mask grid shapes differ for {row['id']}")

    # BHSD pairs share a voxel-index grid. Use the image's permutation and flips
    # for both arrays, including cases with different affine headers.
    affine_matches = bool(np.allclose(image.affine, mask.affine, atol=1e-4))
    orientation = nib.orientations.io_orientation(image.affine)
    voxels = nib.orientations.apply_orientation(np.asanyarray(mask.dataobj), orientation)
    hu = nib.as_closest_canonical(image).get_fdata(dtype=np.float32)
    depth = hu.shape[2]
    selected = centers(depth, FRAME_COUNT)
    class_ids = set(np.unique(voxels)) - {0}
    if not class_ids <= ICH.keys():
        raise ValueError(f"Unexpected mask classes for {row['id']}: {class_ids}")
    full_labels = {ICH[index][0] for index in class_ids}
    if full_labels:
        full_labels.add("intracranial hemorrhage")
    manifest_labels = set(row["pos_labels"])
    if full_labels != manifest_labels:
        raise ValueError(f"Full-mask mismatch for {row['id']}: {full_labels ^ manifest_labels}")

    with np.load(manifest_dir / row["volume_path"], allow_pickle=False) as rendered:
        frames = rendered["frames"]
    if frames.shape != FRAME_SHAPE or frames.dtype != np.uint8:
        raise ValueError(f"Unexpected rendered shape or dtype for {row['id']}")
    for frame_index, z in enumerate(selected):
        plane = axial(hu, z)
        expected = np.stack([window(plane, *bounds) for bounds in NEURO_WINDOWS])
        if not np.array_equal(expected, frames[frame_index]):
            raise ValueError(f"Rendered frame mismatch for {row['id']} at frame {frame_index}, z={z}")

    sampled_masks = voxels[:, :, selected]
    counts = np.stack([np.count_nonzero(sampled_masks == index, axis=(0, 1)) for index in CLASS_IDS], axis=1)
    present = counts > 0
    tissue = np.count_nonzero(hu[:, :, selected] >= BRAIN_MIN_HU, axis=(0, 1))
    brain = 100 * tissue >= BRAIN_MIN_PERCENT * hu.shape[0] * hu.shape[1]

    missed = {}
    for index, seen in zip(CLASS_IDS, present.any(axis=0), strict=False):
        if index in class_ids and not seen:
            plane_counts = np.count_nonzero(voxels == index, axis=(0, 1))
            missed[ICH[index][0]] = {
                "z_indices": np.flatnonzero(plane_counts).tolist(),
                "voxel_count": int(plane_counts.sum()),
            }

    labels = {
        "id": row["id"],
        "volume_path": row["volume_path"],
        "depth": depth,
        "z_indices": selected.tolist(),
        "slice_ich": present.astype(int).tolist(),
        "slice_voxel_counts": counts.tolist(),
        "slice_any_ich": present.any(axis=1).astype(int).tolist(),
        "slice_is_brain": brain.astype(int).tolist(),
    }
    return labels, missed, affine_matches


def write_json(path, data):
    atomic_write(path, lambda stream: stream.write(json.dumps(data, indent=2) + "\n"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=V7_DATA / "train_v7.jsonl")
    parser.add_argument("--archive-cache", type=Path, default=V7_ROOT / "raw_head_ct/label_192.zip")
    parser.add_argument("--output-root", type=Path, default=V9_ROOT)
    args = parser.parse_args()
    with args.manifest.open(encoding="utf-8") as stream:
        rows = [
            row
            for row in map(json.loads, (line for line in stream if line.strip()))
            if row.get("source") == "bhsd" and row.get("known_ontology") == "head_ct_ich"
        ]
    if len(rows) != 96 or any(
        len({row[key] for row in rows}) != 96 for key in ("id", "source_volume_id", "volume_path")
    ):
        raise ValueError("Expected 96 distinct BHSD head CT training volumes")

    labels, sampled_mismatches, affine_mismatches = [], [], []
    with open_archive(rows, args.archive_cache) as (archive, source):
        for number, row in enumerate(rows, 1):
            entry, missed, affine_matches = extract(row, archive, args.manifest.parent)
            labels.append(entry)
            if missed:
                sampled_mismatches.append({"id": row["id"], "missing_classes": missed})
            if not affine_matches:
                affine_mismatches.append(row["id"])
            if number % 12 == 0:
                logging.info("%s", f"Verified {number}/{len(rows)} volumes")

    any_ich = np.array([entry["slice_any_ich"] for entry in labels], dtype=bool)
    is_brain = np.array([entry["slice_is_brain"] for entry in labels], dtype=bool)
    class_totals = np.array([entry["slice_ich"] for entry in labels]).sum(axis=(0, 1))
    audit = {
        "manifest": str(args.manifest),
        "archive": {
            "url": BHSD_URL + "label_192.zip",
            "sha256": BHSD_SHA,
            **source,
        },
        "class_order": CLASSES,
        "bhsd_class_ids": list(CLASS_IDS),
        "brain_slice_rule": f"At least {BRAIN_MIN_PERCENT}% of source pixels at or above {BRAIN_MIN_HU} HU",
        "volumes": len(labels),
        "slices": int(any_ich.size),
        "brain_slices": int(is_brain.sum()),
        "brain_slices_positive": int((is_brain & any_ich).sum()),
        "brain_slices_negative": int((is_brain & ~any_ich).sum()),
        "non_brain_slices_positive": int((~is_brain & any_ich).sum()),
        "non_brain_slices_negative": int((~is_brain & ~any_ich).sum()),
        "positive_slices_by_class": dict(zip(CLASSES, class_totals.tolist(), strict=False)),
        "full_mask_manifest_matches": len(labels),
        "sampled_mask_manifest_matches": len(labels) - len(sampled_mismatches),
        "sampled_mask_manifest_mismatches": sampled_mismatches,
        "mask_affine_mismatch_ids": affine_mismatches,
        "mask_orientation": "Paired image affine applied to the shared source voxel grid",
        "npz_shape": list(FRAME_SHAPE),
        "npz_volumes_verified_byte_for_byte": len(labels),
    }
    write_json(args.output_root / "data/bhsd_slice_labels_v9.json", labels)
    write_json(args.output_root / "audit_v9_bhsd_slices.json", audit)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
