#!/usr/bin/env python3
"""Build the local v7 3D research manifests and CPU-rendered CT volumes."""

import argparse
import csv
import gzip
import hashlib
import json
import logging
import os
import re
import tempfile
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import nibabel as nib
import numpy as np
from PIL import Image

HOME = Path.home()
REPO = Path(__file__).resolve().parents[2]
ROOT = HOME / "radstral_v7"
V6 = HOME / "radstral_v6/data/sota_3d"
SOTA = HOME / "radstral_sota_data"
OUT = ROOT / "data/sota_3d"
CQ = HOME / "radstral_eval_data/cq500"
NEURO_WINDOWS = ((0, 80), (-20, 180), (-500, 1500))
CHEST_WINDOWS = ((-1350, 150), (-160, 240), (-500, 1300))
BHSD_URL = "https://huggingface.co/datasets/WuBiao/BHSD/resolve/e4751a31843ad7667b4459eaf3fd9698e6793beb/"
BHSD_SHA = "582bf184af993541a4958a4d209a6a44e3bbe702a5daefaf9fb1733a4e7a6e39"
FOCAL = {f"{organ} lesion": f"{organ.title()}_Lesion" for organ in ("liver", "pancreas", "kidney", "colon")}
SIZE = {
    "liver": ("Hepatomegaly", r"liver", "hepatomegaly"),
    "spleen": ("Splenomegaly", r"spleen", "splenomegaly"),
    "pancreas": ("Pancreatic_Enlargement", r"pancreas", "pancreatic_enlargement"),
    "kidney": ("Renal_Enlargement", r"kidneys?", "renal_enlargement"),
}
ICH = {
    1: ("epidural hemorrhage", "krwawienie nadtwardówkowe", "hemorragia epidural"),
    2: (
        "intraparenchymal hemorrhage",
        "krwawienie śródmiąższowe",
        "hemorragia intraparenquimatosa",
    ),
    3: (
        "intraventricular hemorrhage",
        "krwawienie dokomorowe",
        "hemorragia intraventricular",
    ),
    4: (
        "subarachnoid hemorrhage",
        "krwawienie podpajęczynówkowe",
        "hemorragia subaracnoidea",
    ),
    5: ("subdural hemorrhage", "krwawienie podtwardówkowe", "hemorragia subdural"),
}


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def atomic_write(path, write, mode="w"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode=mode,
        dir=path.parent,
        delete=False,
        encoding=None if "b" in mode else "utf-8",
    ) as temp:
        scratch = Path(temp.name)
        try:
            write(temp)
            temp.close()
            scratch.replace(path)
        finally:
            scratch.unlink(missing_ok=True)


def write_rows(path, rows):
    def write(stream):
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    atomic_write(path, write)


def aliases(value):
    name = Path(str(value)).name.casefold()
    name = re.sub(r"\.(nii\.gz|nii|npz|dcm|zip)$", "", name)
    names = {name}
    for match in re.finditer(r"cq500[-_ ]?ct[-_ ]?0*(\d+)", name):
        names.add(f"cq500-ct-{int(match[1])}")
    for match in re.finditer(r"(?:train|valid)_\d+", name):
        names.add(match[0])
    return names - {""}


def row_ids(row):
    ids = set()
    for key, value in row.items():
        is_identifier = key == "id" or key.endswith(("_id", "_uid"))
        is_volume = key.endswith("_path") and key.startswith(("volume", "nifti"))
        if value and isinstance(value, (str, int)) and (is_identifier or is_volume):
            for part in str(value).split("__"):
                ids.update(aliases(part))
    return ids


def heldout_ids():
    paths = {
        "heldout_eval_3d_ct": REPO / "data/heldout_eval_3d_ct",
        "lidc_idri": SOTA / "external_ood_eval/lidc_idri.jsonl",
        "abdomen_atlas_heldout": SOTA / "external_ood_eval_ext/abdomen_atlas_heldout",
        "totalseg_mri_heldout": SOTA / "external_ood_eval_ext/totalseg_mri_heldout",
        "cq500": CQ,
    }
    groups = {}
    for name, path in paths.items():
        manifests = sorted(path.rglob("*.jsonl")) if path.is_dir() else [path]
        if not manifests:
            raise ValueError(f"No held-out manifest under {path}")
        ids = set()
        for manifest in manifests:
            for row in read_rows(manifest):
                ids.update(row_ids(row))
        volume_root = path if path.is_dir() else path.with_suffix("")
        for pattern in ("*.npz", "*.nii.gz", "*.nii"):
            for volume in volume_root.rglob(pattern):
                ids.update(aliases(volume.name))
        if path == CQ:
            for filename in ("consensus.csv", "reads.csv", "reads.original.csv"):
                with (path / filename).open(newline="", encoding="utf-8-sig") as stream:
                    for row in csv.reader(stream):
                        for value in row:
                            if re.search(r"cq500[-_ ]?ct", value, re.IGNORECASE):
                                ids.update(aliases(value))
        if not ids:
            raise ValueError(f"No held-out IDs under {path}")
        groups[name] = ids
    return groups


def focal_conflicts(row):
    neg = {FOCAL[label] for label in row["neg_labels"]}
    return neg.intersection(row["abdomen_pos_labels"])


def fix_abdomen(row):
    legacy_pos, legacy_neg = (set(row[key]) for key in ("pos_labels", "neg_labels"))
    if legacy_pos & legacy_neg or legacy_pos | legacy_neg != FOCAL.keys():
        raise ValueError(f"Incomplete or conflicting lesion ground truth for {row['id']}")
    size_labels = {item[0] for item in SIZE.values()}
    replace = set(FOCAL.values()) | size_labels
    pos = set(row["abdomen_pos_labels"]) - replace
    neg = set(row["abdomen_neg_labels"]) - replace
    pos.update(FOCAL[label] for label in legacy_pos)
    neg.update(FOCAL[label] for label in legacy_neg)
    report = row["text_long"].lower().replace("*", "")
    tuples, positive_size = [], set()
    for finding in row.get("finding_tuples", []):
        entity, laterality, location, qualifier = finding.split("|")
        for organ, (label, _, entity_size) in SIZE.items():
            lesion_entity = f"{organ}_lesion"
            if qualifier == "enlarged" and entity in {lesion_entity, entity_size}:
                entity = entity_size
                positive_size.add(label)
                break
        if entity in {label.replace(" ", "_") for label in legacy_neg}:
            continue
        tuples.append(f"{entity}|{laterality}|{location}|{qualifier}")
    jointly_normal = re.findall(
        r"(?:normal size and appearance of (?:the )?([^.;]+)|"
        r"([^.;]+?) are all within normal limits (?:in (?:terms of )?size)(?: and appearance)?)",
        report,
    )
    for label, organ, entity_size in SIZE.values():
        predicate = rf"\b{organ}\b\s+(?:(?:is|are|appears?|also|mildly|moderately|slightly|markedly|bilaterally|diffusely|significantly)\s+)*"
        enlarged = (
            rf"{predicate}(?:enlarged|enlargement)\b|\benlarged\s+(?:(?:bilateral|right|left)\s+)?{organ}\b"
            rf"|\b{entity_size.replace('_', ' ')}\b"
        )
        normal = rf"{predicate}(?::\s*)?(?:of\s+)?normal(?:\s+in)?\s+size\b"
        if label in positive_size or re.search(enlarged, report):
            pos.add(label)
        elif re.search(normal, report) or any(re.search(rf"\b{organ}\b", a or b) for a, b in jointly_normal):
            neg.add(label)
    neg -= pos
    row.update(
        abdomen_pos_labels=sorted(pos),
        abdomen_neg_labels=sorted(neg),
        finding_tuples=list(dict.fromkeys(tuples)),
    )
    if "uncertain_labels" in row:
        row["uncertain_labels"] = sorted(set(row["uncertain_labels"]) - pos - neg)
    return row


def window(plane, low, high):
    scaled = np.clip((plane - low) * (255.0 / (high - low)), 0, 255)
    image = Image.fromarray(np.rint(scaled).astype(np.uint8))
    return np.asarray(image.resize((336, 336), Image.Resampling.BILINEAR))


def axial(volume, z):
    # Canonical RAS input, with anterior at the top of the output image.
    return volume[:, :, z].T[::-1]


def centers(depth, count):
    if depth < 1 or count < 1:
        raise ValueError("Both input depth and output frame count must be positive")
    return np.rint(np.linspace(0, depth - 1, count)).astype(int)


def make_thick_slab_mip_volume(vol_hu, n_frames=24, slab_mm=8.0, *, spacing_z_mm):
    """Render a centered axial MIP from canonical XYZ HU data and known z-spacing."""
    if (
        vol_hu.ndim != 3
        or not np.isfinite(spacing_z_mm)
        or spacing_z_mm <= 0
        or not np.isfinite(slab_mm)
        or slab_mm <= 0
    ):
        raise ValueError("Expected 3D HU data and positive finite spacing/slab width")
    frames = []
    radius = int(np.floor((slab_mm / 2) / spacing_z_mm + 1e-6))
    for z in centers(vol_hu.shape[2], n_frames):
        center = axial(vol_hu, z)
        slab = vol_hu[:, :, max(0, z - radius) : z + radius + 1]
        mip = slab.max(axis=2).T[::-1]
        frames.append(
            np.stack(
                [window(plane, *bounds) for plane, bounds in zip((mip, center, center), CHEST_WINDOWS, strict=False)]
            )
        )
    return np.stack(frames)


def head_row(stem, labels):
    patient, series = re.fullmatch(r"(ID_[^_]+)_(ID_[^_]+)", stem).groups()
    present, absent = (
        [terms for index, terms in ICH.items() if (index in labels) == state] for state in (True, False)
    )
    positive = ", ".join(terms[0] for terms in present)
    negative = ", ".join(terms[0] for terms in absent)
    short = f"Head CT shows {positive}." if positive else "Head CT without annotated intracranial hemorrhage."
    long = f"Axial head CT reviewed for intracranial hemorrhage. {short}"
    if negative:
        long += f" No annotated {negative}."
    if positive:
        polish = "TK głowy: " + ", ".join(terms[1] for terms in present) + "."
        spanish = "TC craneal: " + ", ".join(terms[2] for terms in present) + "."
        hard_neg = "Head CT without intracranial hemorrhage."
    else:
        polish = "TK głowy bez oznak krwawienia wewnątrzczaszkowego w adnotacjach."
        spanish = "TC craneal sin hemorragia intracraneal anotada."
        hard_neg = "Head CT demonstrates intraparenchymal hemorrhage."
    volume_id = f"bhsd_{stem}"
    hemorrhage = ["intracranial hemorrhage"]
    return {
        "id": volume_id,
        "volume_id": volume_id,
        "patient_id": patient,
        "series_id": series,
        "volume_path": f"volumes/head_ct_bhsd/{volume_id}.npz",
        "modality": "3D head CT",
        "known_ontology": "head_ct_ich",
        "source": "bhsd",
        "pos_labels": (hemorrhage if present else []) + [terms[0] for terms in present],
        "neg_labels": (hemorrhage if not present else []) + [terms[0] for terms in absent],
        "text_long": long,
        "text_short": short,
        "text_pl": polish,
        "text_es": spanish,
        "hard_neg_text": hard_neg,
        "unannotated_labels": ["skull fracture"],
        "source_volume_id": stem,
    }


def fetch(name, checksum=None):
    target = ROOT / "raw_head_ct" / name
    if not target.is_file():

        def download(stream):
            with urllib.request.urlopen(BHSD_URL + name, timeout=90) as response:
                total = 0
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > 2_000_000_000:
                        raise ValueError(f"Unexpected download size for {name}")
                    stream.write(chunk)

        atomic_write(target, download, "wb")
    if checksum:
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                raise ValueError(f"BHSD archive checksum mismatch: {target}")
    return target


def zip_nifti(archive, member):
    return nib.Nifti1Image.from_bytes(gzip.decompress(archive.read(member)))


def build_head(heldout):
    metadata = json.loads(fetch("dataset.json").read_text())
    train_names = {Path(row["image"]).name for row in metadata["training"]}
    test_names = {Path(name).name for name in metadata["test"]}
    if train_names & test_names or len(train_names) != 96 or len(test_names) != 96:
        raise ValueError("Unexpected BHSD official split")
    test_patients = {name.split("_ID_")[0].casefold() for name in test_names}
    archive_path = fetch("label_192.zip", BHSD_SHA)
    stats = {
        "archive_bytes": archive_path.stat().st_size,
        "official_test_volumes": len(test_names),
        "official_test_unique_patients": len(test_patients),
        "excluded": [],
        "windows_hu": NEURO_WINDOWS,
        "archive_sha256": BHSD_SHA,
        "revision_url": BHSD_URL,
    }
    rows, volumes = [], []
    with zipfile.ZipFile(archive_path) as archive:
        for index, name in enumerate(sorted(train_names), 1):
            stem = name.removesuffix(".nii.gz")
            example = head_row(stem, set())
            overlap = row_ids(example) & (heldout | test_patients)
            if overlap:
                stats["excluded"].append({"id": stem, "matching_ids": sorted(overlap)})
                continue
            image = zip_nifti(archive, f"label_192/images/{name}")
            mask = zip_nifti(archive, f"label_192/ground truths/{name}")
            if image.shape != mask.shape or len(image.shape) != 3:
                raise ValueError(f"Different BHSD image and mask dimensions: {name}")
            # Only whole-volume class presence is used. Several mask headers
            # encode the same-shaped source grid with a different affine.
            mask_affine_matches = bool(np.allclose(image.affine, mask.affine, atol=1e-4))
            labels = set(np.unique(np.asanyarray(mask.dataobj))) - {0}
            if not labels <= ICH.keys():
                raise ValueError(f"Unexpected BHSD mask labels {labels} for {name}")
            image = nib.as_closest_canonical(image)
            hu = image.get_fdata(dtype=np.float32)
            lo, hi = float(hu.min()), float(hu.max())
            if not np.isfinite(hu).all() or lo >= -500 or hi <= 180:
                raise ValueError(f"Unexpected BHSD HU range {lo, hi} for {name}")
            selected = centers(hu.shape[2], 24)
            frames = np.stack(
                [np.stack([window(axial(hu, z), *bounds) for bounds in NEURO_WINDOWS]) for z in selected]
            )
            row = head_row(stem, labels)
            atomic_write(
                OUT / row["volume_path"],
                lambda f, frames=frames: np.savez_compressed(f, frames=frames),
                "wb",
            )
            rows.append(row)
            volumes.append(
                {
                    "id": row["id"],
                    "raw_shape": image.shape,
                    "hu_range": [lo, hi],
                    "spacing_mm": [float(x) for x in image.header.get_zooms()],
                    "selected_z": selected.tolist(),
                    "mask_affine_matches": mask_affine_matches,
                }
            )
            if index % 20 == 0:
                logging.info("%s", f"BHSD {index}/{len(train_names)}")
    stats.update(
        volumes=len(rows),
        patients=len({row["patient_id"] for row in rows}),
        positive_counts=dict(Counter(label for row in rows for label in row["pos_labels"])),
        negative_counts=dict(Counter(label for row in rows for label in row["neg_labels"])),
        fracture_status="unannotated",
        per_volume=volumes,
    )
    return rows, stats


def cq500_image_screen(head_rows):
    """Check all local CQ500 stacks for repeated near-identical axial slices."""

    def fingerprints(path):
        with np.load(path) as archive:
            planes = archive["frames"][2:-2, 0]
        vectors = (
            np.stack([np.asarray(Image.fromarray(plane).resize((32, 32), Image.Resampling.BOX)) for plane in planes])
            .reshape(len(planes), -1)
            .astype(np.float32)
        )
        vectors -= vectors.mean(axis=1, keepdims=True)
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1.0)

    cq_paths = sorted((CQ / "volumes").rglob("*.npz"))
    if not cq_paths:
        raise ValueError("No rendered CQ500 stacks available for image screening")
    if not head_rows:
        raise ValueError("No eligible BHSD volumes")
    heldout = np.stack([fingerprints(path) for path in cq_paths])
    flat = heldout.reshape(-1, heldout.shape[-1])
    matches = []
    highest = 0.0
    for row in head_rows:
        candidate = fingerprints(OUT / row["volume_path"])
        for mirrored in (
            candidate,
            candidate.reshape(-1, 32, 32)[:, :, ::-1].reshape(candidate.shape),
        ):
            scores = (mirrored @ flat.T).reshape(len(candidate), len(cq_paths), -1)
            highest = max(highest, float(scores.max()))
            similar = scores >= 0.99
            valid = (similar.any(axis=0).sum(axis=1) >= 3) & (similar.any(axis=2).sum(axis=0) >= 3)
            matches.extend((row["id"], cq_paths[index].stem) for index in np.flatnonzero(valid))
    if matches:
        raise ValueError(f"Possible BHSD/CQ500 image overlap: {matches}")
    return {
        "cq500_stacks": len(cq_paths),
        "bhsd_stacks": len(head_rows),
        "matches": 0,
        "correlation_threshold": 0.99,
        "minimum_matching_slices_per_stack": 3,
        "highest_slice_correlation": highest,
    }


def npz_inventory(paths):
    layouts = Counter()
    samples = {}
    for path in paths:
        with zipfile.ZipFile(path) as archive:
            members = tuple(sorted(archive.namelist()))
            with archive.open("frames.npy") as stream:
                version = np.lib.format.read_magic(stream)
                read_header = {
                    (1, 0): np.lib.format.read_array_header_1_0,
                    (2, 0): np.lib.format.read_array_header_2_0,
                }[version]
                shape, _, dtype = read_header(stream)
        layout = (str(shape), dtype.name, members)
        layouts[layout] += 1
        if layout not in samples:
            with np.load(path) as archive:
                frames = archive["frames"]
                samples[layout] = {
                    "path": str(path),
                    "stored_range": [int(frames.min()), int(frames.max())],
                }
    if not layouts:
        raise ValueError("No NPZ volumes found")
    return [
        dict(shape=shape, dtype=dtype, members=members, count=count, **samples[layout])
        for layout, count in sorted(layouts.items())
        for shape, dtype, members in [layout]
    ]


def mip_audit(heldout):
    raw_valid_dir = REPO / "data/medreco_ct_rate_valid_nifti"
    raw_valid = sorted(raw_valid_dir.rglob("*.nii.gz"))
    raw_train = set()
    for path in (
        REPO / "data",
        HOME / "radstral_eval_data",
        SOTA,
        HOME / ".cache/huggingface/hub/datasets--ibrahimhamamci--CT-RATE",
    ):
        raw_train.update(p.resolve() for p in path.rglob("train_*.nii.gz"))
    raw_lidc = set()
    for path in (REPO / "data", HOME / "radstral_eval_data", SOTA):
        raw_lidc.update(p.resolve() for p in path.rglob("LIDC-IDRI*.nii*") if p.is_file())
    samples = []
    used_patients = set()
    for path in sorted(raw_train) + raw_valid:
        ids = aliases(path.name)
        patient = next(
            (name for name in ids if re.fullmatch(r"(?:valid|train)_\d+", name)),
            path.stem,
        )
        if ids & heldout or patient in used_patients:
            continue
        image = nib.as_closest_canonical(nib.load(path))
        spacing = float(nib.affines.voxel_sizes(image.affine)[2])
        hu = image.get_fdata(dtype=np.float32)
        frames = make_thick_slab_mip_volume(hu, spacing_z_mm=spacing)
        selected = centers(hu.shape[2], 24)
        center_lung = np.stack([window(axial(hu, z), *CHEST_WINDOWS[0]) for z in selected])
        changed = np.count_nonzero(frames[:, 0] > center_lung)
        if frames.shape != (24, 3, 336, 336) or frames.dtype != np.uint8 or not changed:
            raise ValueError(f"MIP verification failed for {path}")
        if (frames[:, 0].astype(int) < center_lung.astype(int)).any():
            raise ValueError(f"MIP lung channel below its center slice for {path}")
        for channel in (1, 2):
            expected = np.stack([window(axial(hu, z), *CHEST_WINDOWS[channel]) for z in selected])
            if not np.array_equal(expected, frames[:, channel]):
                raise ValueError(f"Center channel mismatch for {path}")
        output = ROOT / "mip_prototype" / f"{path.name.removesuffix('.nii.gz')}.npz"
        atomic_write(output, lambda f, frames=frames: np.savez_compressed(f, frames=frames), "wb")
        samples.append(
            {
                "raw_path": str(path),
                "output_path": str(output),
                "raw_shape": image.shape,
                "hu_range": [float(hu.min()), float(hu.max())],
                "spacing_z_mm": spacing,
                "lung_pixels_above_center": int(changed),
            }
        )
        used_patients.add(patient)
        if len(samples) == 5:
            break

    volumes = SOTA / "sota_3d/volumes"
    lidc = SOTA / "external_ood_eval/lidc_idri/volumes"
    return {
        "raw_ct_rate_validation_niftis": len(raw_valid),
        "raw_ct_rate_training_niftis": len(raw_train),
        "raw_lidc_named_niftis": len(raw_lidc),
        "slab_mm": 8.0,
        "samples": samples,
        "windows_hu": CHEST_WINDOWS,
        "npz": {
            name: npz_inventory(sorted(path.glob("*.npz")))
            for name, path in {
                "ct_rate_training": volumes / "ct_rate",
                "ct_rate_eval": volumes,
                "abdomen_atlas": volumes / "abdomen_atlas",
                "totalseg_mri": volumes / "totalseg_mri",
                "lidc_idri": lidc,
            }.items()
        },
    }


def ensure_link(source, destination):
    target = source.resolve(strict=True)
    if destination.is_symlink() and destination.resolve() == target:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(target, target_is_directory=target.is_dir())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--remove-head-archive",
        action="store_true",
        help="Remove the downloaded BHSD ZIP after the build passes",
    )
    args = parser.parse_args()
    groups = heldout_ids()
    eval_manifests = sorted(V6.glob("eval*.jsonl"))
    groups["linked_sota_eval"] = set().union(*(row_ids(row) for path in eval_manifests for row in read_rows(path)))
    heldout = set().union(*groups.values())
    original = read_rows(V6 / "train_v6.jsonl")
    abdomen = [row for row in original if row["source"] == "abdomen_atlas"]
    contradictions_before = sum(bool(focal_conflicts(row)) for row in abdomen)
    findings_before = sum(len(focal_conflicts(row)) for row in abdomen)
    changes, changed_ids = Counter(), []
    for row in abdomen:
        before = (
            row["abdomen_pos_labels"],
            row["abdomen_neg_labels"],
            row.get("finding_tuples", []),
        )
        fix_abdomen(row)
        after = (
            row["abdomen_pos_labels"],
            row["abdomen_neg_labels"],
            row.get("finding_tuples", []),
        )
        if before != after:
            changed_ids.append(row["id"])
        changes.update(row["abdomen_pos_labels"])
    contradictions = sum(bool(focal_conflicts(row)) for row in abdomen)
    if contradictions:
        raise ValueError(f"{contradictions} AbdomenAtlas rows contradict lesion ground truth")

    excluded = [row for row in original if row_ids(row) & heldout]
    rows = [row for row in original if not row_ids(row) & heldout]
    delta_manifests = sorted(V6.glob("train_delta_3d*.jsonl"))
    delta_counts = {}
    for path in delta_manifests:
        pairs = read_rows(path)
        matches = [row["id"] for row in pairs if row_ids(row) & heldout]
        if matches:
            raise ValueError(f"Cannot link contaminated training delta {path}: {matches[:10]}")
        delta_counts[path.name] = len(pairs)
    head, head_stats = build_head(heldout)
    head_stats["cq500_image_screen"] = cq500_image_screen(head)
    rows.extend(head)
    umie = HOME / "radstral_v6/masks/raw/umie_datasets/brain_with_intracranial_hemorrhage"
    umie_files = sorted(umie.glob("*.parquet"))
    if umie_files:
        import pyarrow.parquet as pq  # noqa: PLC0415 - optional preprocessing dependency

        head_stats["local_umie"] = {
            "path": str(umie),
            "included_volumes": 0,
            "slices": sum(pq.ParquetFile(path).metadata.num_rows for path in umie_files),
        }
    train_ids = set().union(*(row_ids(row) for row in rows))
    remaining_overlap = {name: sorted(train_ids & ids) for name, ids in groups.items()}
    if any(remaining_overlap.values()):
        raise ValueError(f"Held-out leakage: {remaining_overlap}")
    for source in ("ct_rate", "abdomen_atlas", "totalseg_mri"):
        ensure_link(V6 / "volumes" / source, OUT / "volumes" / source)
    for path in eval_manifests + delta_manifests:
        ensure_link(path, OUT / path.name)
    # Legacy eval rows use volume paths relative to their manifest directory.
    for path in eval_manifests:
        for row in read_rows(path):
            for key, value in row.items():
                if key.startswith("volume") and key.endswith("_path") and value.startswith("volumes/"):
                    ensure_link(V6 / value, OUT / value)
    for row in rows:
        path = OUT / row["volume_path"]
        if not path.is_file():
            raise FileNotFoundError(path)

    audit = {
        "total_rows": len(rows),
        "source_counts": dict(Counter(row["source"] for row in rows)),
        "abdomen_atlas": {
            "audited_rows": len(abdomen),
            "contradictions_before": contradictions_before,
            "conflicting_label_assignments_before": findings_before,
            "contradictions": contradictions,
            "changed_rows": len(changed_ids),
            "changed_ids": changed_ids,
            "positive_counts": dict(changes),
            "negative_counts": dict(Counter(label for row in abdomen for label in row["abdomen_neg_labels"])),
        },
        "head_ct": head_stats,
        "mip": mip_audit(heldout),
        "leakage": {
            "method": "Released cohort provenance, identifier intersection and rendered CQ500 image screen",
            "heldout_identifier_counts": {name: len(ids) for name, ids in groups.items()},
            "remaining_overlap": remaining_overlap,
            "train_delta_rows": delta_counts,
            "excluded_v6_rows": [row["id"] for row in excluded],
            "cq500_eval_rows": len(read_rows(CQ / "eval.jsonl")),
            "cq500_consensus_rows": len(read_rows(CQ / "consensus.jsonl")),
        },
    }
    write_rows(OUT / "train_v7.jsonl", rows)
    atomic_write(
        ROOT / "audit_v7_3d.json",
        lambda stream: stream.write(json.dumps(audit, indent=2, ensure_ascii=False) + "\n"),
    )
    if args.remove_head_archive:
        (ROOT / "raw_head_ct/label_192.zip").unlink()
    logging.info("%s", json.dumps(audit["source_counts"]))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
