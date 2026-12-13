"""Regression tests for the train/eval overlap audit on synthetic images."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from radstral.scripts import audit_train_eval_overlap as audit

SUBSET = "eval_2d/eval_nih14"
EVAL_ROW = {
    "id": "nih14:00000007_000",
    "image_id": "00000007_000",
    "patient_id": 7,
    "image": "images/00000007_000.png",
    "text_long": "The chest radiograph shows  Fibrosis.",
}


def pattern(seed: int) -> Image.Image:
    cells = np.random.default_rng(seed).integers(0, 256, size=(6, 6), dtype=np.uint8)
    return Image.fromarray(cells).resize((128, 128), Image.Resampling.BICUBIC)


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def workspace(tmp_path):
    """One eval subset holding ``pattern(1)`` as a grayscale PNG, and an empty training image folder."""
    eval_root = tmp_path / "suite" / "eval_2d"
    write_rows(eval_root / "eval_nih14.jsonl", [EVAL_ROW])
    (eval_root / "images").mkdir()
    pattern(1).save(eval_root / EVAL_ROW["image"])
    (tmp_path / "train" / "images").mkdir(parents=True)
    return tmp_path


def run(workspace: Path, train_rows: list[dict], **kwargs) -> tuple[dict, dict]:
    """Audit ``train_rows`` against the workspace suite; returns the one report cell and its training row ids."""
    manifest = workspace / "train" / "train.jsonl"
    write_rows(manifest, train_rows)
    report, rows = audit.run_audit(
        [("train", manifest, [workspace / "train"])],
        workspace / "suite",
        workspace / "cache.jsonl",
        workers=2,
        **kwargs,
    )
    return report["overlap"]["train"][SUBSET], rows["train"][SUBSET]


def near(cell: dict, name: str, limit: int) -> dict:
    return cell["near_duplicates"][name][f"hamming<={limit}"]


def test_exact_duplicate_in_another_encoding_is_found_by_pixel_hash(workspace):
    train_image = workspace / "train" / "images" / "a3f1.bmp"
    pattern(1).convert("RGB").save(train_image)
    pattern(2).save(workspace / "train" / "images" / "b7c2.png")
    assert train_image.read_bytes() != (workspace / "suite" / "eval_2d" / EVAL_ROW["image"]).read_bytes()

    cell, rows = run(
        workspace,
        [{"id": "copy", "image": "images/a3f1.bmp"}, {"id": "other", "image": "images/b7c2.png"}],
    )

    assert cell["pixel_sha256"]["pairs"] == 1
    assert cell["pixel_sha256"]["train_rows"] == 1
    example = cell["pixel_sha256"]["examples"][0]
    assert (example["eval_id"], example["train_id"], example["train_media"]) == (
        EVAL_ROW["id"],
        "copy",
        "images/a3f1.bmp",
    )
    assert rows["pixel_sha256"] == ["copy"]
    assert cell["ids"]["item_id"]["shared_ids"] == 0


def test_resized_recompressed_copy_is_a_near_duplicate_but_not_an_exact_one(workspace):
    pattern(1).resize((90, 90), Image.Resampling.BILINEAR).convert("RGB").save(
        workspace / "train" / "images" / "small.jpg", quality=60
    )
    pattern(2).save(workspace / "train" / "images" / "other.png")

    cell, rows = run(
        workspace,
        [{"id": "recompressed", "image": "images/small.jpg"}, {"id": "other", "image": "images/other.png"}],
    )

    assert cell["pixel_sha256"]["pairs"] == 0
    for name in audit.NEAR_DUPLICATE_HASHES:
        assert near(cell, name, 4)["pairs"] == 1
        assert near(cell, name, 8)["train_images"] == 1
        assert near(cell, name, 8)["examples"][0]["train_id"] == "recompressed"
        assert rows[f"near.{name}.8"] == ["recompressed"]


@pytest.mark.parametrize(
    "train_row",
    [
        {"id": "nih14:00000007_003", "patient_id": "7", "image": "images/x.png"},
        {"id": "chestx_det:train_1", "study_id": "nih14:00000007_003", "image": "images/x.png"},
    ],
    ids=["patient_id field", "nih14 file-name prefix"],
)
def test_shared_patient_is_found_without_any_shared_image(workspace, train_row):
    pattern(3).save(workspace / "train" / "images" / "x.png")
    pattern(4).save(workspace / "train" / "images" / "y.png")

    cell, rows = run(workspace, [train_row, {"id": "nih14:00000008_000", "patient_id": 8, "image": "images/y.png"}])

    assert cell["ids"]["patient_id"]["shared_ids"] == 1
    assert cell["ids"]["patient_id"]["examples"][0]["id"] == "7"
    assert rows["ids.patient_id"] == [train_row["id"]]
    assert cell["ids"]["row_id"]["shared_ids"] == 0
    assert cell["pixel_sha256"]["pairs"] == 0
    assert near(cell, "phash", 8)["pairs"] == 0


def test_pair_row_takes_the_patient_of_the_row_that_owns_its_image(workspace):
    pattern(3).save(workspace / "train" / "images" / "x.png")
    pattern(4).save(workspace / "train" / "images" / "y.png")
    owner = {"id": "nih14:00000007_003", "patient_id": 7, "image": "images/x.png"}
    stranger = {"id": "nih14:00000008_000", "patient_id": 8, "image": "images/y.png"}
    pair = {"id": "pair-1", "image_a": "images/x.png", "image_b": "images/y.png"}

    _, rows = run(workspace, [owner, stranger, pair])

    assert rows["ids.patient_id"] == ["nih14:00000007_003", "pair-1"]


def test_identical_text_is_matched_across_case_and_whitespace(workspace):
    pattern(3).save(workspace / "train" / "images" / "x.png")
    row = {"id": "t", "image": "images/x.png", "sub_captions": ["the CHEST radiograph shows fibrosis.", "Other."]}

    cell, rows = run(workspace, [row])

    assert cell["texts"]["text_long"]["shared_texts"] == 1
    assert cell["texts"]["text_long"]["shared_texts_by_train_field"] == {"sub_captions": 1}
    assert rows["text.text_long"] == ["t"]


def test_disjoint_sets_report_zero_everywhere(workspace):
    pattern(5).save(workspace / "train" / "images" / "x.png")
    row = {"id": "rocov2:fig_9", "patient_id": "p9", "study_id": "s9", "image": "images/x.png", "text_long": "A CT."}

    cell, rows = run(workspace, [row])

    assert rows == {}
    assert [entry["shared_ids"] for entry in cell["ids"].values()] == [0] * len(audit.ID_KINDS)
    assert cell["pixel_sha256"]["pairs"] == 0
    for name in audit.NEAR_DUPLICATE_HASHES:
        assert [near(cell, name, limit)["pairs"] for limit in audit.HAMMING_THRESHOLDS] == [0, 0, 0]
    assert [entry["shared_texts"] for entry in cell["texts"].values()] == [0]


def test_missing_image_raises_unless_its_count_is_reported(workspace):
    rows = [{"id": "gone", "image": "images/absent.png"}]

    with pytest.raises(FileNotFoundError, match="1 media files"):
        run(workspace, rows)

    manifest = workspace / "train" / "train.jsonl"
    report, _ = audit.run_audit(
        [("train", manifest, [workspace / "train"])],
        workspace / "suite",
        workspace / "cache.jsonl",
        workers=2,
        allow_missing=True,
    )
    described = report["train_manifests"]["train"]
    assert (described["missing_media_files"], described["rows_with_missing_media"]) == (1, 1)
    assert described["missing_media_examples"] == ["images/absent.png"]


def test_cli_report_has_no_machine_paths_and_a_rerun_reads_the_cache(workspace, monkeypatch):
    pattern(1).save(workspace / "train" / "images" / "copy.png")
    manifest = workspace / "train" / "train.jsonl"
    write_rows(manifest, [{"id": "copy", "image": str(workspace / "train" / "images" / "copy.png")}])
    argv = [
        *("--train", "train", str(manifest), str(workspace / "train")),
        *("--eval-dir", str(workspace / "suite")),
        *("--hash-cache", str(workspace / "cache.jsonl")),
        *("--workers", "2"),
    ]

    audit.main([*argv, "--output", str(workspace / "first.json")])

    def refuse(path):
        raise AssertionError(f"{path} was hashed again")

    monkeypatch.setattr(audit, "fingerprint_file", refuse)
    audit.main([*argv, "--output", str(workspace / "second.json")])

    first = (workspace / "first.json").read_text(encoding="utf-8")
    assert first == (workspace / "second.json").read_text(encoding="utf-8")
    assert str(workspace) not in first
    assert json.loads(first)["overlap"]["train"][SUBSET]["pixel_sha256"]["examples"][0]["train_media"] == (
        "images/copy.png"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
