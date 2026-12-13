"""CPU tests for 3D volume sampling: mixture weights, BHSD slice-label loading and batches, and building the volume
dataset from an explicit manifest path or row list."""

from __future__ import annotations

import json
import logging
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from halo.trainers.multimodal_embedding.datasets import Radiology3DCTDataset
from halo.trainers.multimodal_embedding.volume_sampling import (
    HEAD_CT_ICH_CLASSES,
    balanced_volume_sample_weights,
    load_bhsd_slice_labels,
    sample_bhsd_labelled_slices,
    sample_bhsd_supervised_volumes,
    slice_replay_sample_weights,
)

SAMPLING_LOGGER = "halo.trainers.multimodal_embedding.volume_sampling"
DEPTH = 10
# (slice_any_ich, slice_is_brain) per volume. MIXED: slices 1-6 are clean brain, 7 is the one hemorrhage brain
# slice, 0 and 9 are clean and 8 is a hemorrhage outside the brain. FEW_CLEAN: three clean brain slices.
MIXED = ([0, 0, 0, 0, 0, 0, 0, 1, 1, 0], [0, 1, 1, 1, 1, 1, 1, 1, 0, 0])
FEW_CLEAN = ([0, 0, 0, 1, 1, 1, 1, 1, 1, 1], [1] * DEPTH)
POSITIVE_ONLY = ([1] * DEPTH, [1] * DEPTH)


def _rows(count: int, **fields: str) -> list[dict[str, Any]]:
    return [dict(fields) for _ in range(count)]


def _mixed_manifest() -> list[dict[str, Any]]:
    return (
        _rows(50, source="ct_rate", known_ontology="ct_rate_18", modality="3D chest CT")
        + _rows(10, source="abdomen_atlas", known_ontology="abdomen_atlas", modality="3D abdominal CT")
        + _rows(6, source="totalseg_mri", known_ontology="totalseg_mri", modality="3D MRI")
        + _rows(4, source="bhsd", known_ontology="head_ct_ich", modality="3D head CT")
    )


def _shares(rows: list[dict[str, Any]], weights: list[float]) -> dict[str, float]:
    """Each source's share of the total sampling weight."""
    total = sum(weights)
    shares: dict[str, float] = {}
    for row, weight in zip(rows, weights, strict=True):
        shares[row["source"]] = shares.get(row["source"], 0.0) + weight / total
    return shares


def _write_bhsd(tmp_path: Path, patterns: list[tuple[list[int], list[int]]]) -> tuple[Path, list[dict], Path]:
    """Write one volume per pattern, slice ``t`` of volume ``i`` filled with ``10 * i + t``, and the label file.
    Returns the data dir, the manifest rows and the label file."""
    data_dir = tmp_path / "data"
    rows: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    for index, (any_ich, is_brain) in enumerate(patterns):
        volume_path = f"volumes/head_ct/vol{index}.npz"
        frames = np.empty((DEPTH, 3, 4, 4), dtype=np.uint8)
        frames[:] = (10 * index + np.arange(DEPTH, dtype=np.uint8))[:, None, None, None]
        (data_dir / volume_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(data_dir / volume_path, frames=frames)
        rows.append({"id": f"vol{index}", "volume_path": volume_path, "source": "bhsd"})
        entries.append(
            {
                "id": f"vol{index}",
                "volume_path": volume_path,
                "slice_ich": [[int(hit and cls == index % 5) for cls in range(5)] for hit in any_ich],
                "slice_any_ich": any_ich,
                "slice_is_brain": is_brain,
            }
        )
    labels_path = tmp_path / "bhsd_slice_labels.json"
    labels_path.write_text(json.dumps(entries), encoding="utf-8")
    return data_dir, rows, labels_path


def _volume_and_slice(frame: torch.Tensor) -> tuple[int, int]:
    """The ``(volume, slice)`` a frame written by :func:`_write_bhsd` came from."""
    value = int(frame.flatten()[0])
    assert bool((frame == value).all())
    return divmod(value, 10)


def test_balanced_weights_give_each_source_its_requested_share() -> None:
    rows = _mixed_manifest()
    weights = balanced_volume_sample_weights(rows)

    assert _shares(rows, weights) == pytest.approx(
        {"ct_rate": 0.52, "abdomen_atlas": 0.22, "totalseg_mri": 0.18, "bhsd": 0.08}
    )
    assert sum(weights) == pytest.approx(len(rows))
    assert len({weight for row, weight in zip(rows, weights, strict=True) if row["source"] == "bhsd"}) == 1

    custom = balanced_volume_sample_weights(rows, abdomen_ratio=0.30, mri_ratio=0.25, bhsd_ratio=0.15)
    assert _shares(rows, custom) == pytest.approx(
        {"ct_rate": 0.30, "abdomen_atlas": 0.30, "totalseg_mri": 0.25, "bhsd": 0.15}
    )


def test_balanced_weights_are_the_ratios_a_weighted_draw_realises() -> None:
    rows = _mixed_manifest()
    weights = torch.tensor(balanced_volume_sample_weights(rows), dtype=torch.double)
    drawn = torch.multinomial(weights, 20000, replacement=True, generator=torch.Generator().manual_seed(0))

    counts: dict[str, int] = {}
    for index in drawn.tolist():
        counts[rows[index]["source"]] = counts.get(rows[index]["source"], 0) + 1
    assert {source: count / 20000 for source, count in counts.items()} == pytest.approx(
        {"ct_rate": 0.52, "abdomen_atlas": 0.22, "totalseg_mri": 0.18, "bhsd": 0.08}, abs=0.01
    )


def test_balanced_weights_renormalise_over_the_sources_present() -> None:
    no_mri = [row for row in _mixed_manifest() if row["source"] != "totalseg_mri"]
    assert _shares(no_mri, balanced_volume_sample_weights(no_mri)) == pytest.approx(
        {"ct_rate": 0.70, "abdomen_atlas": 0.22, "bhsd": 0.08}
    )

    no_chest = [row for row in _mixed_manifest() if row["source"] != "ct_rate"]
    assert _shares(no_chest, balanced_volume_sample_weights(no_chest)) == pytest.approx(
        {"abdomen_atlas": 0.22 / 0.48, "totalseg_mri": 0.18 / 0.48, "bhsd": 0.08 / 0.48}
    )
    assert sum(balanced_volume_sample_weights(no_chest)) == pytest.approx(len(no_chest))

    # Requested ratios above one leave chest CT its 10 percent floor.
    rows = _mixed_manifest()
    crowded = balanced_volume_sample_weights(rows, abdomen_ratio=0.5, mri_ratio=0.4, bhsd_ratio=0.3)
    assert _shares(rows, crowded) == pytest.approx(
        {"ct_rate": 0.1 / 1.3, "abdomen_atlas": 0.5 / 1.3, "totalseg_mri": 0.4 / 1.3, "bhsd": 0.3 / 1.3}
    )
    assert balanced_volume_sample_weights([]) == []


def test_balanced_weights_bucket_a_row_by_source_ontology_or_modality() -> None:
    rows = [
        {"name": "head by ontology", "known_ontology": "head_ct_ich"},
        {"name": "head before mri", "source": "bhsd", "modality": "3D MRI"},
        {"name": "mri by modality", "modality": "3D MRI"},
        {"name": "mri by source", "source": "totalseg_mri"},
        {"name": "abdomen by ontology", "known_ontology": "abdomen_12"},
        {"name": "abdomen by modality", "modality": "3D abdominal CT"},
        {"name": "chest by default", "source": "ct_rate"},
        {"name": "unlabelled is chest", "modality": None},
    ]
    weights = balanced_volume_sample_weights(rows)

    per_row = dict(zip((row["name"] for row in rows), weights, strict=True))
    for first, second, share in (
        ("head by ontology", "head before mri", 0.08),
        ("mri by modality", "mri by source", 0.18),
        ("abdomen by ontology", "abdomen by modality", 0.22),
        ("chest by default", "unlabelled is chest", 0.52),
    ):
        assert per_row[first] == per_row[second] == pytest.approx(len(rows) * share / 2)


def test_slice_replay_weights_split_the_sources_32_32_28_8() -> None:
    rows = _mixed_manifest()
    assert _shares(rows, slice_replay_sample_weights(rows)) == pytest.approx(
        {"totalseg_mri": 0.32, "ct_rate": 0.32, "abdomen_atlas": 0.28, "bhsd": 0.08}
    )
    assert sum(slice_replay_sample_weights(rows)) == pytest.approx(1.0)

    without_head_ct = slice_replay_sample_weights(rows, include_bhsd=False)
    assert _shares(rows, without_head_ct) == pytest.approx(
        {"totalseg_mri": 0.35, "ct_rate": 0.35, "abdomen_atlas": 0.30, "bhsd": 0.0}
    )
    assert [w for row, w in zip(rows, without_head_ct, strict=True) if row["source"] == "bhsd"] == [0.0] * 4

    no_head_rows = [row for row in rows if row["source"] != "bhsd"]
    assert _shares(no_head_rows, slice_replay_sample_weights(no_head_rows)) == pytest.approx(
        {"totalseg_mri": 0.35, "ct_rate": 0.35, "abdomen_atlas": 0.30}
    )


def test_slice_replay_never_samples_a_row_of_unknown_source_and_logs_how_many(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rows = _mixed_manifest()
    with caplog.at_level(logging.WARNING, logger=SAMPLING_LOGGER):
        slice_replay_sample_weights(rows)
    assert not caplog.records

    unknown = _rows(3, source="rocov2", known_ontology="rocov2")
    with caplog.at_level(logging.WARNING, logger=SAMPLING_LOGGER):
        weights = slice_replay_sample_weights(rows + unknown)
    assert weights[len(rows) :] == [0.0, 0.0, 0.0]
    assert weights[: len(rows)] == slice_replay_sample_weights(rows)
    assert [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING] == [
        "3 of 73 rows match no slice-replay source and are never sampled; set their known_ontology or source "
        "to a recognised value to include them"
    ]


def test_slice_labels_are_keyed_by_id_volume_path_and_file_name(tmp_path: Path) -> None:
    _, _, labels_path = _write_bhsd(tmp_path, [MIXED, FEW_CLEAN])
    lookup = load_bhsd_slice_labels(labels_path)

    assert set(lookup) == {
        "vol0",
        "volumes/head_ct/vol0.npz",
        "vol0.npz",
        "vol1",
        "volumes/head_ct/vol1.npz",
        "vol1.npz",
    }
    assert lookup["vol1"] is lookup["volumes/head_ct/vol1.npz"] is lookup["vol1.npz"]
    assert lookup["vol1"]["slice_any_ich"] == FEW_CLEAN[0]
    assert lookup["vol0"]["slice_ich"][7] == [1, 0, 0, 0, 0]


def test_a_missing_slice_label_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="absent.json"):
        load_bhsd_slice_labels(tmp_path / "absent.json")


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"volumes": []}, "holds a dict, not a list"),
        (["vol0"], "entry 0 .* arrays of one length"),
        (
            [{"id": "a", "slice_ich": [[0] * 5], "slice_any_ich": [0, 0], "slice_is_brain": [1]}],
            "arrays of one length",
        ),
        ([{"id": "a", "slice_ich": [], "slice_any_ich": [], "slice_is_brain": []}], "non-empty"),
        ([{"id": "a", "slice_ich": [[0] * 4], "slice_any_ich": [0], "slice_is_brain": [1]}], "HEAD_CT_ICH_CLASSES"),
        ([{"slice_ich": [[0] * 5], "slice_any_ich": [0], "slice_is_brain": [1]}], "neither id nor volume_path"),
    ],
)
def test_a_malformed_slice_label_file_raises(tmp_path: Path, payload: Any, message: str) -> None:
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_bhsd_slice_labels(labels_path)


def test_labelled_slices_come_in_the_requested_counts_with_the_labels_of_their_slice(tmp_path: Path) -> None:
    data_dir, rows, labels_path = _write_bhsd(tmp_path, [MIXED] * 6)
    lookup = load_bhsd_slice_labels(labels_path)

    batch = sample_bhsd_labelled_slices(rows, lookup, random.Random(0), n_pos=3, n_neg=2, data_dir=data_dir)

    assert batch is not None
    frames, labels = batch
    assert frames.shape == (5, 3, 4, 4) and frames.dtype == torch.uint8
    assert labels.shape == (5, len(HEAD_CT_ICH_CLASSES)) and labels.dtype == torch.float32
    origins = [_volume_and_slice(frame) for frame in frames]
    for (volume, slice_index), label in zip(origins[:3], labels[:3], strict=True):
        assert slice_index == 7
        assert label.tolist() == lookup[f"vol{volume}"]["slice_ich"][slice_index]
        assert label.sum() == 1.0
    for (_, slice_index), label in zip(origins[3:], labels[3:], strict=True):
        assert slice_index in range(1, 7)
        assert label.tolist() == [0.0] * 5
    assert len({volume for volume, _ in origins[:3]}) == 3
    assert len({volume for volume, _ in origins[3:]}) == 2


def test_labelled_slices_reach_their_labels_through_the_volume_file_name(tmp_path: Path) -> None:
    data_dir, rows, labels_path = _write_bhsd(tmp_path, [MIXED] * 2)
    absolute_rows = [{"volume_path": str(data_dir / row["volume_path"]), "source": "bhsd"} for row in rows]

    batch = sample_bhsd_labelled_slices(
        absolute_rows, load_bhsd_slice_labels(labels_path), random.Random(0), data_dir=tmp_path / "unused"
    )

    assert batch is not None
    assert batch[0].shape[0] == 4
    assert batch[1].sum(dim=1).tolist() == [1.0, 1.0, 0.0, 0.0]


def test_labelled_slice_draws_follow_the_rng(tmp_path: Path) -> None:
    data_dir, rows, labels_path = _write_bhsd(tmp_path, [MIXED] * 6)
    lookup = load_bhsd_slice_labels(labels_path)

    def draw(seed: int) -> tuple[bytes, float]:
        rng = random.Random(seed)
        frames, _ = sample_bhsd_labelled_slices(rows, lookup, rng, n_pos=2, n_neg=2, data_dir=data_dir)
        return frames.numpy().tobytes(), rng.random()

    assert draw(0) == draw(0)
    assert len({draw(seed)[0] for seed in range(6)}) > 1


def test_labelled_slices_return_what_the_volumes_hold_and_none_below_two_slices(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    data_dir, rows, labels_path = _write_bhsd(tmp_path, [POSITIVE_ONLY, POSITIVE_ONLY])
    lookup = load_bhsd_slice_labels(labels_path)

    frames, labels = sample_bhsd_labelled_slices(rows, lookup, random.Random(0), n_pos=2, n_neg=2, data_dir=data_dir)
    assert frames.shape[0] == 2
    assert labels.sum(dim=1).tolist() == [1.0, 1.0]

    with caplog.at_level(logging.WARNING, logger=SAMPLING_LOGGER):
        assert sample_bhsd_labelled_slices(rows[:1], lookup, random.Random(0), data_dir=data_dir) is None
    assert "drew 1 of 8 requested slices" in caplog.text


def test_supervised_volumes_keep_z_order_and_slice_aligned_labels(tmp_path: Path) -> None:
    data_dir, rows, labels_path = _write_bhsd(tmp_path, [MIXED, FEW_CLEAN, MIXED, FEW_CLEAN, MIXED, FEW_CLEAN])
    lookup = load_bhsd_slice_labels(labels_path)

    clips, labels, brain, clean = sample_bhsd_supervised_volumes(
        rows, lookup, random.Random(1), n_vols=3, num_frames=4, data_dir=data_dir
    )

    assert clips.shape == (3, 4, 3, 4, 4) and clips.dtype == torch.uint8
    assert labels.shape == (3, 4, 5) and labels.dtype == torch.float32
    assert brain.shape == (3, 4) and brain.dtype == torch.float32
    volumes = []
    for clip, clip_labels, clip_brain in zip(clips, labels, brain, strict=True):
        origins = [_volume_and_slice(frame) for frame in clip]
        volume = origins[0][0]
        volumes.append(volume)
        assert origins == [(volume, 0), (volume, 3), (volume, 6), (volume, 9)]
        entry = lookup[f"vol{volume}"]
        assert clip_labels.tolist() == [entry["slice_ich"][t] for t in (0, 3, 6, 9)]
        assert clip_brain.tolist() == [float(entry["slice_is_brain"][t]) for t in (0, 3, 6, 9)]
    assert len(set(volumes)) == 3

    mixed_volumes = [volume for volume in volumes if volume % 2 == 0]
    assert mixed_volumes and len(mixed_volumes) < 3
    assert clean is not None and clean.shape == (len(mixed_volumes), 4, 3, 4, 4)
    for volume, clip in zip(mixed_volumes, clean, strict=True):
        assert [_volume_and_slice(frame) for frame in clip] == [(volume, 1), (volume, 3), (volume, 4), (volume, 6)]


def test_supervised_volumes_have_no_clean_clips_without_six_clean_brain_slices(tmp_path: Path) -> None:
    data_dir, rows, labels_path = _write_bhsd(tmp_path, [FEW_CLEAN, POSITIVE_ONLY])

    clips, _, _, clean = sample_bhsd_supervised_volumes(
        rows, load_bhsd_slice_labels(labels_path), random.Random(0), n_vols=2, num_frames=4, data_dir=data_dir
    )

    assert clips.shape[0] == 2
    assert clean is None


def test_supervised_volumes_take_the_first_of_three_candidates_per_volume_from_the_rng(tmp_path: Path) -> None:
    data_dir, rows, labels_path = _write_bhsd(tmp_path, [MIXED] * 8)
    lookup = load_bhsd_slice_labels(labels_path)
    rng, reference = random.Random(5), random.Random(5)

    clips, _, _, _ = sample_bhsd_supervised_volumes(rows, lookup, rng, n_vols=2, num_frames=4, data_dir=data_dir)

    candidates = reference.sample(rows, 6)
    assert [f"vol{_volume_and_slice(clip[0])[0]}" for clip in clips] == [row["id"] for row in candidates[:2]]
    assert rng.getstate() == reference.getstate()


@pytest.mark.parametrize("sampler", [sample_bhsd_labelled_slices, sample_bhsd_supervised_volumes])
def test_bhsd_samplers_raise_on_rows_they_cannot_supervise(tmp_path: Path, sampler: Any) -> None:
    data_dir, rows, labels_path = _write_bhsd(tmp_path, [MIXED])
    lookup = load_bhsd_slice_labels(labels_path)

    with pytest.raises(ValueError, match="bhsd_rows is empty"):
        sampler([], lookup, random.Random(0), data_dir=data_dir)

    unlabelled = [{"id": "vol9", "volume_path": "volumes/head_ct/vol9.npz"}]
    with pytest.raises(KeyError, match="'vol9' .* has no slice labels"):
        sampler(unlabelled, lookup, random.Random(0), data_dir=data_dir)

    with pytest.raises(FileNotFoundError, match=re.escape(str(tmp_path / "moved" / rows[0]["volume_path"]))):
        sampler(rows, lookup, random.Random(0), data_dir=tmp_path / "moved")

    shallow = np.zeros((DEPTH - 2, 3, 4, 4), dtype=np.uint8)
    np.savez(data_dir / rows[0]["volume_path"], frames=shallow)
    with pytest.raises(ValueError, match="has 8 slices but its labels cover 10"):
        sampler(rows, lookup, random.Random(0), data_dir=data_dir)


def _write_volume_rows(data_dir: Path, count: int) -> list[dict[str, Any]]:
    rows = []
    for index in range(count):
        volume_path = f"volumes/ct/scan{index}.npz"
        (data_dir / volume_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(data_dir / volume_path, frames=np.full((4, 3, 8, 8), index + 1, dtype=np.uint8))
        rows.append({"id": f"scan{index}", "volume_path": volume_path, "text_long": f"report {index}"})
    return rows


def test_volume_dataset_reads_an_absolute_manifest_outside_its_data_dir(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    rows = _write_volume_rows(data_dir, 3)
    manifest = tmp_path / "manifests" / "train_3d.jsonl"
    manifest.parent.mkdir()
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    for jsonl_name in (manifest, str(manifest)):
        dataset = Radiology3DCTDataset(data_dir, jsonl_name=jsonl_name, short_text_prob=0.0, num_frames=4)
        assert dataset.rows == rows
        item = dataset[2]
        assert item["text"] == "report 2"
        assert item["frames"].shape == (4, 3, 8, 8) and bool((item["frames"] == 3).all())

    with pytest.raises(FileNotFoundError, match=re.escape(str(data_dir / "train.jsonl"))):
        Radiology3DCTDataset(data_dir)


def test_volume_dataset_takes_rows_without_reading_a_manifest(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    rows = _write_volume_rows(data_dir, 3)
    outside = _write_volume_rows(tmp_path / "other_root", 1)[0]
    outside["volume_path"] = str(tmp_path / "other_root" / outside["volume_path"])
    subset = [rows[2], outside]

    dataset = Radiology3DCTDataset(data_dir, rows=subset, short_text_prob=0.0, num_frames=4)

    assert dataset.rows is subset
    assert len(dataset) == 2
    assert bool((dataset[0]["frames"] == 3).all())
    assert bool((dataset[1]["frames"] == 1).all())
    assert dataset[1]["meta"]["row_id"] == "scan0"


def test_volume_dataset_checks_teacher_embeddings_against_the_rows_it_was_given(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    rows = _write_volume_rows(data_dir, 3)
    teacher = tmp_path / "teacher.npy"
    np.save(teacher, np.arange(12, dtype=np.float32).reshape(3, 4))

    dataset = Radiology3DCTDataset(data_dir, rows=rows, num_frames=4, teacher_emb_path=teacher)
    assert dataset[1]["teacher_emb"].tolist() == [4.0, 5.0, 6.0, 7.0]

    with pytest.raises(ValueError, match=r"Teacher embedding rows \(3\) != 3D dataset rows \(2\)"):
        Radiology3DCTDataset(data_dir, rows=rows[:2], num_frames=4, teacher_emb_path=teacher)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
