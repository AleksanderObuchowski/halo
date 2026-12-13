"""Sampling for 3D volume training: per-row mixture weights over chest CT, abdominal CT, MRI and BHSD head
CT, and slice-labelled BHSD batches for hemorrhage supervision."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Column order of every BHSD ``slice_ich`` label row.
HEAD_CT_ICH_CLASSES = (
    "intraparenchymal hemorrhage",
    "intraventricular hemorrhage",
    "subdural hemorrhage",
    "epidural hemorrhage",
    "subarachnoid hemorrhage",
)

_SLICE_LABEL_FIELDS = ("slice_ich", "slice_any_ich", "slice_is_brain")


def slice_replay_sample_weights(rows: list[dict[str, Any]], include_bhsd: bool = True) -> list[float]:
    """Per-row weights that draw MRI, chest CT, abdominal CT and BHSD head CT at 32/32/28/8 percent, or at
    35/35/30/0 when ``include_bhsd`` is false or no BHSD row exists. A row of no known source gets weight 0,
    so it is never drawn; their count is logged."""
    mri_idx: list[int] = []
    ct_idx: list[int] = []
    abd_idx: list[int] = []
    bhsd_idx: list[int] = []
    for i, row in enumerate(rows):
        ont = str(row.get("known_ontology") or "").lower()
        src = str(row.get("source") or "").lower()
        if ont in ("totalseg_mri", "mri_organ") or "totalseg" in src or "mri" in src:
            mri_idx.append(i)
        elif ont in ("abdomen_atlas", "abdomen_12") or "abdomen" in src:
            abd_idx.append(i)
        elif ont == "head_ct_ich" or "bhsd" in src:
            bhsd_idx.append(i)
        elif ont == "ct_rate_18" or "ct_rate" in src:
            ct_idx.append(i)

    weights = [0.0] * len(rows)
    has_bhsd = include_bhsd and bool(bhsd_idx)
    r_mri, r_ct, r_abd, r_head = (0.32, 0.32, 0.28, 0.08) if has_bhsd else (0.35, 0.35, 0.30, 0.0)
    for idx_list, ratio in ((mri_idx, r_mri), (ct_idx, r_ct), (abd_idx, r_abd), (bhsd_idx, r_head)):
        if idx_list and ratio > 0:
            per_item = ratio / len(idx_list)
            for i in idx_list:
                weights[i] = per_item

    if is_global_main_process():
        logger.info(
            "Slice replay sampling: mri=%d, ct_rate=%d, abdomen=%d, bhsd=%d",
            len(mri_idx),
            len(ct_idx),
            len(abd_idx),
            len(bhsd_idx),
        )
        unassigned = len(rows) - len(mri_idx) - len(ct_idx) - len(abd_idx) - len(bhsd_idx)
        if unassigned:
            logger.warning(
                "%d of %d rows match no slice-replay source and are never sampled; set their "
                "known_ontology or source to a recognised value to include them",
                unassigned,
                len(rows),
            )
    return weights


def balanced_volume_sample_weights(
    rows: list[dict[str, Any]],
    *,
    abdomen_ratio: float = 0.22,
    mri_ratio: float = 0.18,
    bhsd_ratio: float = 0.08,
) -> list[float]:
    """Per-row weights that draw abdominal CT, MRI and BHSD head CT at the given ratios and chest CT at the
    remainder (at least 10 percent); the ratios of present sources are renormalised to sum to one."""
    if not rows:
        return []
    buckets: dict[str, list[int]] = {"abdomen": [], "mri": [], "bhsd": [], "ct_rate": []}
    for i, row in enumerate(rows):
        mod = str(row.get("modality") or "").lower()
        src = str(row.get("source") or "").lower()
        ont = str(row.get("known_ontology") or "").lower()
        if "bhsd" in src or "head_ct" in ont or "ich" in ont:
            buckets["bhsd"].append(i)
        elif "mri" in mod or "totalseg" in src or "mri" in ont:
            buckets["mri"].append(i)
        elif "abdom" in mod or "abdomen" in src or "abdomen" in ont:
            buckets["abdomen"].append(i)
        else:
            buckets["ct_rate"].append(i)

    target = {
        "abdomen": abdomen_ratio if buckets["abdomen"] else 0.0,
        "mri": mri_ratio if buckets["mri"] else 0.0,
        "bhsd": bhsd_ratio if buckets["bhsd"] else 0.0,
    }
    target["ct_rate"] = max(1.0 - sum(target.values()), 0.10) if buckets["ct_rate"] else 0.0
    total_ratio = max(sum(target.values()), 1e-8)
    weights = [1.0] * len(rows)
    for name, idxs in buckets.items():
        if not idxs:
            continue
        per_item = (len(rows) * (target[name] / total_ratio)) / float(len(idxs))
        for i in idxs:
            weights[i] = per_item
    if is_global_main_process():
        logger.info(
            "Balanced 3D sampling: ct_rate=%d (%.1f%%), abdomen=%d (%.1f%%), mri=%d (%.1f%%), bhsd=%d (%.1f%%)",
            len(buckets["ct_rate"]),
            100.0 * target["ct_rate"] / total_ratio,
            len(buckets["abdomen"]),
            100.0 * target["abdomen"] / total_ratio,
            len(buckets["mri"]),
            100.0 * target["mri"] / total_ratio,
            len(buckets["bhsd"]),
            100.0 * target["bhsd"] / total_ratio,
        )
    return weights


def load_bhsd_slice_labels(path: Path) -> dict[str, dict[str, Any]]:
    """Read the BHSD slice-label file, a JSON list with one entry per volume, and return the entries keyed
    by ``id``, by ``volume_path`` and by that path's file name. Raises ``FileNotFoundError`` when the file is
    missing and ``ValueError`` on an entry without a key or without aligned per-slice label arrays."""
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError(
            f"BHSD slice-label file {path} holds a {type(entries).__name__}, not a list of volume entries; "
            "rebuild it as one JSON list"
        )
    lookup: dict[str, dict[str, Any]] = {}
    for position, entry in enumerate(entries):
        depths = {len(entry.get(field) or []) for field in _SLICE_LABEL_FIELDS} if isinstance(entry, dict) else set()
        if len(depths) != 1 or 0 in depths:
            raise ValueError(
                f"entry {position} of BHSD slice-label file {path} needs non-empty {_SLICE_LABEL_FIELDS} "
                "arrays of one length; rebuild the file"
            )
        if any(len(slice_row) != len(HEAD_CT_ICH_CLASSES) for slice_row in entry["slice_ich"]):
            raise ValueError(
                f"entry {position} of BHSD slice-label file {path} has a slice_ich row that is not one value "
                "per HEAD_CT_ICH_CLASSES class; rebuild the file"
            )
        volume_path = str(entry.get("volume_path") or "")
        keys = [key for key in (str(entry.get("id") or ""), volume_path, Path(volume_path).name) if key]
        if not keys:
            raise ValueError(
                f"entry {position} of BHSD slice-label file {path} has neither id nor volume_path, so no "
                "manifest row can reach it; rebuild the file"
            )
        for key in keys:
            lookup[key] = entry
    return lookup


def _read_labelled_volume(
    row: dict[str, Any], bhsd_lookup: dict[str, dict[str, Any]], data_dir: Path
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the ``frames`` array of a BHSD manifest row and its slice-label entry. Raises ``KeyError`` when
    the row has no entry, ``FileNotFoundError`` when its volume is missing and ``ValueError`` when the volume
    and the labels differ in depth."""
    volume_path = str(row.get("volume_path") or "")
    entry = (
        bhsd_lookup.get(str(row.get("id") or ""))
        or bhsd_lookup.get(volume_path)
        or bhsd_lookup.get(Path(volume_path).name)
    )
    if not entry:
        raise KeyError(
            f"BHSD row {row.get('id')!r} ({volume_path}) has no slice labels; drop the row from the manifest "
            "or add it to the file read by load_bhsd_slice_labels"
        )
    with np.load(data_dir / row["volume_path"], allow_pickle=False) as archive:
        frames = archive["frames"]
    if len(entry["slice_ich"]) != frames.shape[0]:
        raise ValueError(
            f"BHSD volume {volume_path} has {frames.shape[0]} slices but its labels cover "
            f"{len(entry['slice_ich'])}; rebuild the slice-label file from this volume"
        )
    return frames, entry


def sample_bhsd_labelled_slices(
    bhsd_rows: list[dict[str, Any]],
    bhsd_lookup: dict[str, dict[str, Any]],
    rng: random.Random,
    n_pos: int = 4,
    n_neg: int = 4,
    *,
    data_dir: Path,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Draw up to ``n_pos`` hemorrhage and ``n_neg`` hemorrhage-free brain slices, at most one of each per
    volume, from up to 16 volumes of ``bhsd_rows`` (``volume_path`` resolves against ``data_dir``). Returns
    uint8 slices ``(N, 3, H, W)``, positives first, with ``(N, 5)`` labels in ``HEAD_CT_ICH_CLASSES`` order, or
    None, logged, when fewer than two slices were drawn. Raises on empty ``bhsd_rows`` and whenever
    a drawn row has no labels, no volume file or a depth that differs from its labels."""
    if not bhsd_rows:
        raise ValueError("bhsd_rows is empty; pass the head-CT rows of the volume manifest")
    pos_frames: list[torch.Tensor] = []
    pos_labels: list[torch.Tensor] = []
    neg_frames: list[torch.Tensor] = []
    neg_labels: list[torch.Tensor] = []
    for row in rng.sample(bhsd_rows, min(len(bhsd_rows), 16)):
        if len(pos_frames) >= n_pos and len(neg_frames) >= n_neg:
            break
        frames, entry = _read_labelled_volume(row, bhsd_lookup, data_dir)
        slice_ich = entry["slice_ich"]
        any_ich = entry["slice_any_ich"]
        is_brain = entry["slice_is_brain"]
        pos_idx = [i for i in range(len(any_ich)) if any_ich[i] == 1 and is_brain[i] == 1]
        neg_idx = [i for i in range(len(any_ich)) if any_ich[i] == 0 and is_brain[i] == 1]
        if pos_idx and len(pos_frames) < n_pos:
            pick = rng.choice(pos_idx)
            pos_frames.append(torch.from_numpy(frames[pick].copy()))
            pos_labels.append(torch.tensor(slice_ich[pick], dtype=torch.float32))
        if neg_idx and len(neg_frames) < n_neg:
            pick = rng.choice(neg_idx)
            neg_frames.append(torch.from_numpy(frames[pick].copy()))
            neg_labels.append(torch.zeros(len(HEAD_CT_ICH_CLASSES), dtype=torch.float32))
    slices = pos_frames + neg_frames
    if len(slices) < 2:
        logger.warning(
            "BHSD slice sampling drew %d of %d requested slices; no batch is returned", len(slices), n_pos + n_neg
        )
        return None
    return torch.stack(slices, dim=0), torch.stack(pos_labels + neg_labels, dim=0)


def sample_bhsd_supervised_volumes(
    bhsd_rows: list[dict[str, Any]],
    bhsd_lookup: dict[str, dict[str, Any]],
    rng: random.Random,
    n_vols: int = 2,
    num_frames: int = 16,
    *,
    data_dir: Path,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Draw ``n_vols`` volumes of ``bhsd_rows`` (``volume_path`` resolves against ``data_dir``), each resampled
    to ``num_frames`` slices in z-order. Returns uint8 clips ``(N, T, 3, H, W)``, their per-slice labels
    ``(N, T, 5)`` in ``HEAD_CT_ICH_CLASSES`` order, the brain mask ``(N, T)``, and hemorrhage-free brain clips
    ``(M, T, 3, H, W)`` built from the drawn volumes holding at least six such slices, None when none does.
    Raises on empty ``bhsd_rows`` and whenever a drawn row has no labels, no volume file or a depth that
    differs from its labels."""
    if not bhsd_rows:
        raise ValueError("bhsd_rows is empty; pass the head-CT rows of the volume manifest")
    # Three candidates per volume are drawn although the first ``n_vols`` are used: the draw count fixes how
    # far ``rng`` advances, and callers share ``rng`` with other samplers.
    candidates = rng.sample(bhsd_rows, min(len(bhsd_rows), n_vols * 3))
    clips: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    brain_masks: list[torch.Tensor] = []
    clean_clips: list[torch.Tensor] = []
    for row in candidates[:n_vols]:
        frames, entry = _read_labelled_volume(row, bhsd_lookup, data_dir)
        depth = frames.shape[0]
        slice_ich = np.asarray(entry["slice_ich"], dtype=np.float32)
        is_brain = np.asarray(entry["slice_is_brain"], dtype=np.float32)
        any_ich = np.asarray(entry["slice_any_ich"], dtype=np.int32)

        idx = np.linspace(0, depth - 1, num_frames).round().astype(int)
        clips.append(torch.from_numpy(frames[idx].copy()))
        labels.append(torch.from_numpy(slice_ich[idx].copy()))
        brain_masks.append(torch.from_numpy(is_brain[idx].copy()))

        clean_idx = [i for i in range(depth) if any_ich[i] == 0 and is_brain[i] >= 0.5]
        if len(clean_idx) >= 6:
            pick = [
                clean_idx[int(round(j * (len(clean_idx) - 1) / max(1, num_frames - 1)))] for j in range(num_frames)
            ]
            clean_clips.append(torch.from_numpy(frames[pick].copy()))

    return (
        torch.stack(clips, dim=0),
        torch.stack(labels, dim=0),
        torch.stack(brain_masks, dim=0),
        torch.stack(clean_clips, dim=0) if clean_clips else None,
    )
