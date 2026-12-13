"""CPU tests for the spatial grounding datasets, the merged segmentation prompt table and the multi-resolution
degradation."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from halo.trainers.multimodal_embedding.losses import SEG_CONCEPT_PROMPTS, sample_seg_concept_prompts
from halo.trainers.multimodal_embedding.spatial_datasets import (
    SpatialCounterfactualPairDataset,
    SpatialMaskGridDataset,
    degrade_image_multires,
)

GRID = 20
# Sum over seeds 0-63 of the next ``rng.random()`` after one degradation: it moves when any branch draws more,
# fewer or differently ordered values.
RNG_POSITION_CHECKSUM = 26.166351979782007


def _noise_image(width: int, height: int, seed: int) -> Image.Image:
    pixels = np.random.default_rng(seed).integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def _write_image(path: Path, width: int = 64, height: int = 48, seed: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _noise_image(width, height, seed).save(path)
    return path


def _write_manifest(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _cells(top: int, bottom: int, left: int, right: int) -> list[int]:
    """Flat grid indices of the rectangle ``[top, bottom) x [left, right)``."""
    return [row * GRID + col for row in range(top, bottom) for col in range(left, right)]


def test_mask_rows_decode_to_the_expected_grid_cells(tmp_path: Path) -> None:
    image = _write_image(tmp_path / "scan.png", width=40, height=40)
    manifest = _write_manifest(
        tmp_path / "seg.jsonl",
        [
            {
                "image": str(image),
                "modality": "ct",
                "source": "amos22_ct",
                "pos_masks": {
                    "liver": [[index, 255] for index in _cells(2, 4, 4, 7)],
                    "spleen": [[5 * GRID + 9, 255], [5 * GRID + 10, 51]],
                },
                "neg_concepts": ["aorta", "stomach"],
            }
        ],
    )
    item = SpatialMaskGridDataset(manifest, image_size=40, grid_size=GRID, augment=False)[0]

    assert list(item) == ["image", "pos_masks", "neg_concepts", "modality", "source", "pos_spatial_meta"]
    liver = np.zeros((GRID, GRID), dtype=np.float32)
    liver[2:4, 4:7] = 1.0
    spleen = np.zeros((GRID, GRID), dtype=np.float32)
    spleen[5, 9] = 1.0
    spleen[5, 10] = 51.0 / 255.0
    assert list(item["pos_masks"]) == ["liver", "spleen"]
    np.testing.assert_array_equal(item["pos_masks"]["liver"], liver)
    np.testing.assert_array_equal(item["pos_masks"]["spleen"], spleen)
    assert item["neg_concepts"] == ["aorta", "stomach"]
    assert (item["modality"], item["source"]) == ("ct", "amos22_ct")
    assert item["image"].tobytes() == Image.open(image).convert("RGB").tobytes()


def test_mask_item_forwards_the_spatial_meta_of_its_row(tmp_path: Path) -> None:
    image = _write_image(tmp_path / "scan.png")
    meta = {"effusion": {"laterality": "right", "zone": "lower", "count_bucket": "single"}}
    manifest = _write_manifest(
        tmp_path / "seg.jsonl",
        [
            {"image": str(image), "pos_masks": {"effusion": [[0, 255]]}, "pos_spatial_meta": meta},
            {"image": str(image), "pos_masks": {"effusion": [[0, 255]]}},
        ],
    )
    dataset = SpatialMaskGridDataset(manifest, image_size=32, augment=False)

    assert len(dataset) == 2
    assert dataset[0]["pos_spatial_meta"] == meta
    assert dataset[1]["pos_spatial_meta"] == {}


def test_relative_mask_images_resolve_against_the_image_root(tmp_path: Path) -> None:
    image_root = tmp_path / "images"
    relative = _write_image(image_root / "cxr" / "a.png", width=32, height=32, seed=1)
    absolute = _write_image(tmp_path / "elsewhere" / "b.png", width=32, height=32, seed=2)
    manifest = _write_manifest(
        tmp_path / "manifests" / "seg.jsonl",
        [{"image": "cxr/a.png", "pos_masks": {}}, {"image": str(absolute), "pos_masks": {}}],
    )

    rooted = SpatialMaskGridDataset(manifest, image_root=image_root, image_size=32, augment=False)
    assert rooted[0]["image"].tobytes() == Image.open(relative).convert("RGB").tobytes()
    assert rooted[1]["image"].tobytes() == Image.open(absolute).convert("RGB").tobytes()

    beside_manifest = SpatialMaskGridDataset(manifest, image_size=32, augment=False)
    with pytest.raises(FileNotFoundError, match=re.escape(str(tmp_path / "manifests" / "cxr" / "a.png"))):
        beside_manifest[0]


def test_augmented_mask_items_follow_the_global_seed_and_keep_a_full_mask_full(tmp_path: Path) -> None:
    image = _write_image(tmp_path / "scan.png", width=96, height=80)
    manifest = _write_manifest(
        tmp_path / "seg.jsonl", [{"image": str(image), "pos_masks": {"lung": [[i, 255] for i in range(GRID * GRID)]}}]
    )
    dataset = SpatialMaskGridDataset(manifest, image_size=64, grid_size=GRID, augment=True)

    views = []
    for seed in (0, 0, 1, 2, 3):
        random.seed(seed)
        item = dataset[0]
        assert item["image"].size == (64, 64)
        np.testing.assert_array_equal(item["pos_masks"]["lung"], np.ones((GRID, GRID), dtype=np.float32))
        views.append(item["image"].tobytes())
    assert views[0] == views[1]
    assert len(set(views)) > 1


def test_a_missing_mask_manifest_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="absent.jsonl"):
        SpatialMaskGridDataset(tmp_path / "absent.jsonl")


def test_counterfactual_pair_returns_both_images_and_both_texts(tmp_path: Path) -> None:
    root = tmp_path / "root"
    left = _write_image(root / "pairs" / "left.png", width=64, height=48, seed=1)
    right = _write_image(tmp_path / "elsewhere" / "right.png", width=32, height=32, seed=2)
    manifest = _write_manifest(
        tmp_path / "cf.jsonl",
        [
            {
                "axis": "laterality",
                "finding": "effusion",
                "img1": "pairs/left.png",
                "text1": "Left pleural effusion.",
                "img2": str(right),
                "text2": "Right pleural effusion.",
                "values": ["left", "right"],
            },
            {"axis": "count", "img1": str(right), "text1": "One nodule.", "img2": str(right), "text2": "Two nodules."},
        ],
    )
    dataset = SpatialCounterfactualPairDataset(manifest, root, image_size=32)

    assert len(dataset) == 2
    item = dataset[0]
    assert list(item) == ["img1", "img2", "text1", "text2", "axis", "finding"]
    resized_left = Image.open(left).convert("RGB").resize((32, 32), Image.Resampling.BICUBIC)
    assert item["img1"].size == (32, 32) and item["img1"].tobytes() == resized_left.tobytes()
    assert item["img2"].tobytes() == Image.open(right).convert("RGB").tobytes()
    assert (item["text1"], item["text2"]) == ("Left pleural effusion.", "Right pleural effusion.")
    assert (item["axis"], item["finding"]) == ("laterality", "effusion")
    assert dataset[1]["finding"] == ""


def test_a_missing_counterfactual_image_raises_without_falling_back_to_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    present = _write_image(tmp_path / "cwd" / "pairs" / "only_in_cwd.png")
    manifest = _write_manifest(
        tmp_path / "cf.jsonl",
        [{"axis": "zone", "img1": "pairs/only_in_cwd.png", "text1": "a", "img2": str(present), "text2": "b"}],
    )
    monkeypatch.chdir(tmp_path / "cwd")
    dataset = SpatialCounterfactualPairDataset(manifest, root)

    with pytest.raises(FileNotFoundError, match=re.escape(str(root / "pairs" / "only_in_cwd.png"))):
        dataset[0]


def test_seg_prompt_table_describes_the_lung_field_and_airspace_concepts() -> None:
    concepts = ["left_lung", "right_lung", "infiltration", "pneumonia"]
    assert sample_seg_concept_prompts(concepts, random.Random(0), multilingual_prob=0.0) == [
        "Medical image showing left lung field on chest X-ray.",
        "Medical image showing right lung field on chest X-ray.",
        "Medical image showing pulmonary infiltration on chest radiograph.",
        "Medical image showing pneumonia airspace opacity on chest radiograph.",
    ]
    for concept in concepts:
        assert set(SEG_CONCEPT_PROMPTS[concept]) == {"en", "pl", "es"}


@pytest.mark.parametrize("mode", ["RGB", "L"])
def test_degrade_returns_a_square_rgb_image_of_the_requested_size(mode: str) -> None:
    source = _noise_image(200, 120, seed=0).convert(mode)
    for seed in range(40):
        out = degrade_image_multires(source, random.Random(seed), image_size=160, min_dim=64, max_dim=120)
        assert out.size == (160, 160)
        assert out.mode == "RGB"


def test_degrade_is_deterministic_for_a_seeded_rng_and_varies_across_seeds() -> None:
    source = _noise_image(160, 160, seed=0)
    outputs = []
    for seed in (0, 0, 1, 2):
        rng = random.Random(seed)
        outputs.append((degrade_image_multires(source, rng, image_size=160, min_dim=64, max_dim=120), rng.getstate()))

    assert outputs[0][0].tobytes() == outputs[1][0].tobytes()
    assert outputs[0][1] == outputs[1][1]
    assert len({image.tobytes() for image, _ in outputs}) == 3
    assert all(image.tobytes() != source.tobytes() for image, _ in outputs)


def test_degrade_draws_from_its_rng_only_and_advances_it_by_a_pinned_amount() -> None:
    source = _noise_image(200, 120, seed=0)
    random.seed(123)
    global_state = random.getstate()
    next_draws = []
    for seed in range(64):
        rng = random.Random(seed)
        degrade_image_multires(source, rng, image_size=160, min_dim=64, max_dim=120)
        next_draws.append(rng.random())
    assert sum(next_draws) == RNG_POSITION_CHECKSUM
    assert random.getstate() == global_state


def test_degrade_stretches_contrast_on_the_lowest_fifth_of_its_first_draw() -> None:
    ramp = np.tile(np.linspace(100, 150, 160).astype(np.uint8), (160, 1))
    source = Image.fromarray(np.stack([ramp] * 3, axis=-1))
    stretched = 0
    for seed in range(60):
        out = degrade_image_multires(source, random.Random(seed), image_size=160, min_dim=64, max_dim=120)
        # The margin keeps the letterbox bands out of the measured range.
        inner = np.asarray(out).astype(int)[16:-16, 16:-16]
        spread = int(inner.max() - inner.min())
        if random.Random(seed).random() < 0.20:
            stretched += 1
            assert spread > 120
        else:
            assert spread < 90
    assert stretched > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
