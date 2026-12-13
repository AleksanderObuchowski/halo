"""Regression tests for the extended OOD cohort audit."""

import importlib
from pathlib import Path

import pytest


@pytest.fixture
def builder(monkeypatch):
    pytest.importorskip("nibabel")
    pytest.importorskip("cv2")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "radstral" / "scripts"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "1")
    return importlib.import_module("build_extended_ood")


def test_totalseg_mask_uses_official_iliac_laterality(builder):
    assert builder.MR_MASK_LABELS[25:29] == [
        "left iliac artery",
        "right iliac artery",
        "left iliac vein",
        "right iliac vein",
    ]


@pytest.mark.parametrize(
    ("volume_id", "patient_id"),
    [("train-volume", "new-patient"), ("new-volume", "train-patient"), ("train-patient", "new-patient")],
)
def test_overlapping_volume_or_patient_is_rejected_before_publication(builder, tmp_path, volume_id, patient_id):
    train = [{"id": "train-volume", "patient_id": "train-patient"}]
    rows = [{"id": volume_id, "patient_id": patient_id, "report": "New report"}]

    with pytest.raises(ValueError, match="overlapping IDs"):
        builder.publish(tmp_path, "cohort", rows, {}, train, set(), 1)

    assert not (tmp_path / "cohort" / "eval.jsonl").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
