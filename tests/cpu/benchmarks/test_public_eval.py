"""Public Halo evaluation must select the same held-out items without credentials."""

import json

import pytest

from scripts.benchmarks import public_eval


def test_public_selection_is_complete():
    index = json.loads((public_eval.ROOT / "indices.json").read_text())
    for name, count in (("nih14", 2000), ("rocov2", 1000), ("flickr8k", 500)):
        assert len(index[name]) == len(set(map(tuple, index[name]))) == count
        assert all(0 <= shard < public_eval.SOURCES[name][2] and row >= 0 for shard, row in index[name])
    assert index["flickr8k"] == [[0, i] for i in range(500, 1000)]
    assert len(set(map(tuple, index["pairs"]))) == len(index["pairs"]) == 600
    assert all(0 <= i < 2000 and 0 <= j < 2000 and i != j for i, j in index["pairs"])


def test_rad_delta_prompt_direction_and_patient_exclusion():
    reference = {"patient_id": 1, "image": "a", "pos_labels": ["Fibrosis"]}
    target = {"patient_id": 2, "image": "b", "pos_labels": ["Fibrosis", "Mass"]}
    (pair,) = public_eval.make_pairs([reference, target], [(0, 1)])
    assert pair["pair_type"] == "sick_vs_sick"
    assert pair["added_findings"] == ["Mass"]
    assert pair["delta_text_ab"].endswith("additionally shows a pulmonary mass.")
    assert pair["delta_text_ba"].endswith("no longer shows a pulmonary mass.")
    for invalid in [reference, {**target, "patient_id": 1}, {**target, "pos_labels": ["Mass"]}]:
        with pytest.raises(ValueError, match="cross-patient"):
            list(public_eval.make_pairs([reference, invalid], [(0, 1)]))


def test_fetch_pins_public_test_shards(monkeypatch):
    def download(repo, path, *, repo_type, revision, token):
        assert token is False
        assert repo_type == "dataset"
        assert len(revision) == 40
        return repo, path

    monkeypatch.setattr(public_eval, "hf_hub_download", download)
    assert public_eval.fetch(("rocov2", 5)) == ("eltorio/ROCOv2-radiology", "data/test-00005-of-00006.parquet")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
