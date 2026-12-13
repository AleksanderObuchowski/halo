"""Regression tests for the external OOD metric contract."""

import numpy as np
import pytest

from radstral.scripts.external_ood_metrics import classification, retrieval


def test_classification_groups_patients_and_preserves_undefined_classes():
    rows = [{"id": str(i), "patient_id": str(i // 2), "labels": {"edema": i % 2, "fracture": None}} for i in range(8)]
    scores = np.array([[i % 2, 0] for i in range(8)])

    result = classification(rows, ["edema", "fracture"], scores, {"all": ["edema", "fracture"]}, 100, 42)

    assert result["groups"] == 4
    assert result["per_class"]["fracture"]["auroc"] is None
    assert result["per_class"]["fracture"]["unknown"] == 8
    assert result["macro"]["all"]["evaluable_labels"] == 1
    assert result["macro"]["all"]["auroc"] == 1
    assert result["macro"]["all"]["ci95"] == [1, 1]


def test_retrieval_handles_identical_reports_and_bootstraps_fixed_gallery():
    rows = [{"id": str(i)} for i in range(3)]
    similarity = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])

    result = retrieval(similarity, rows, (1, 5), 100, 42, positive_keys=["same", "same", "other"])

    assert result["gallery"] == "fixed for bootstrap"
    for metric in result["recall"].values():
        assert metric == {"recall": 1, "ci95": [1, 1], "valid_bootstraps": 100}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
