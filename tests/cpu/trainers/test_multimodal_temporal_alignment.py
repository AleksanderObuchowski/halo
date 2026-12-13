"""CPU tests for the temporal alignment stage: config validation, the temporal-only freeze and its check, the
EMA restricted to the temporal encoder, and the CT pool weighting of the centred-residual objective."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn as nn

from halo.configs.multimodal_alignment import TemporalAlignmentConfig
from halo.trainers.multimodal_embedding.objective_loop import StateDictEma
from halo.trainers.multimodal_embedding.temporal_alignment import (
    GRAM_POOL_ABDOMEN_SHARE,
    apply_temporal_only_freeze,
    gram_pool_rows_and_weights,
    verify_frozen_parameters,
)
from halo.trainers.multimodal_embedding.temporal_features import TEMPORAL_ENCODER_PREFIX


def _config(**overrides: Any) -> TemporalAlignmentConfig:
    values: dict[str, Any] = {
        "output_dir": "out",
        "data_root": "data",
        "init_checkpoint": "dense-alignment-average",
        "per_device_train_batch_size": 12,
        "max_steps": 10,
        "report_to": "none",
    }
    values.update(overrides)
    return TemporalAlignmentConfig(**values)


class _TinyClipstral(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_model = nn.Linear(4, 4)
        self.text_model = nn.Linear(4, 4)
        self.temporal_encoder = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4))
        self.logit_scale = nn.Parameter(torch.tensor(1.0))


def _temporal_names(model: nn.Module) -> set[str]:
    return {name for name, _ in model.named_parameters() if name.startswith(TEMPORAL_ENCODER_PREFIX)}


def test_auxiliary_objectives_are_off_by_default() -> None:
    cfg = _config()
    for name in ("focal_weight", "centred_residual_weight", "bhsd_slice_weight", "delta_weight"):
        assert getattr(cfg, name) == 0.0, name


@pytest.mark.parametrize("init_checkpoint", ["", "   "])
def test_config_rejects_a_missing_init_checkpoint(init_checkpoint: str) -> None:
    with pytest.raises(ValueError, match="init_checkpoint must be set"):
        _config(init_checkpoint=init_checkpoint)


def test_config_rejects_a_main_batch_without_negatives() -> None:
    with pytest.raises(ValueError, match=r"per_device_train_batch_size.*in-batch negatives"):
        _config(per_device_train_batch_size=1)
    assert _config(per_device_train_batch_size=2).per_device_train_batch_size == 2


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("batch_size_delta", 0),
        ("abdomen_ratio", 1.5),
        ("mri_ratio", -0.1),
        ("bhsd_ratio", float("nan")),
        ("focal_weight", -0.1),
        ("centred_residual_weight", float("inf")),
        ("bhsd_slice_weight", -1.0),
        ("delta_weight", -0.5),
    ],
)
def test_config_rejects_out_of_range_values(field_name: str, value: float) -> None:
    with pytest.raises(ValueError, match=field_name):
        _config(**{field_name: value})


def test_freeze_leaves_only_the_temporal_encoder_trainable() -> None:
    model = _TinyClipstral()
    trainable, frozen_checksums = apply_temporal_only_freeze(model)

    temporal = _temporal_names(model)
    assert temporal == {
        "temporal_encoder.0.weight",
        "temporal_encoder.0.bias",
        "temporal_encoder.1.weight",
        "temporal_encoder.1.bias",
    }
    assert {id(param) for param in trainable} == {id(model.get_parameter(name)) for name in temporal}
    for name, param in model.named_parameters():
        assert param.requires_grad == (name in temporal), name
    assert set(frozen_checksums) == {name for name, _ in model.named_parameters()} - temporal
    assert frozen_checksums["logit_scale"] == 1.0
    assert frozen_checksums["vision_model.weight"] == float(model.vision_model.weight.detach().sum())


def test_freeze_refuses_a_model_without_a_temporal_encoder() -> None:
    with pytest.raises(ValueError, match="nothing to train"):
        apply_temporal_only_freeze(nn.Linear(4, 4))


def test_frozen_check_passes_when_only_the_temporal_encoder_moves() -> None:
    model = _TinyClipstral()
    _, frozen_checksums = apply_temporal_only_freeze(model)
    with torch.no_grad():
        model.temporal_encoder[0].weight.add_(1.0)
    verify_frozen_parameters(model, frozen_checksums)


def test_frozen_check_raises_on_a_modified_frozen_tensor() -> None:
    model = _TinyClipstral()
    _, frozen_checksums = apply_temporal_only_freeze(model)
    with torch.no_grad():
        model.text_model.bias[2] += 1e-3
    with pytest.raises(RuntimeError, match=r"Frozen parameter 'text_model\.bias' changed during training"):
        verify_frozen_parameters(model, frozen_checksums)


def test_ema_with_the_temporal_prefix_tracks_only_temporal_keys() -> None:
    model = _TinyClipstral()
    ema = StateDictEma(0.5, key_prefix=TEMPORAL_ENCODER_PREFIX)
    ema.update(model)
    start = model.temporal_encoder[0].weight.detach().clone()
    with torch.no_grad():
        model.temporal_encoder[0].weight.add_(2.0)
        model.vision_model.weight.add_(2.0)
    ema.update(model)

    assert set(ema.state) == _temporal_names(model)
    torch.testing.assert_close(ema.state["temporal_encoder.0.weight"], start + 1.0)


def test_applying_the_ema_swaps_temporal_weights_and_leaves_the_rest() -> None:
    model = _TinyClipstral()
    ema = StateDictEma(0.5, key_prefix=TEMPORAL_ENCODER_PREFIX)
    ema.update(model)
    averaged = model.temporal_encoder[0].weight.detach().clone()
    with torch.no_grad():
        model.temporal_encoder[0].weight.add_(2.0)
        model.vision_model.weight.add_(2.0)
    live_temporal = model.temporal_encoder[0].weight.detach().clone()
    live_vision = model.vision_model.weight.detach().clone()

    with ema.applied_to(model):
        torch.testing.assert_close(model.temporal_encoder[0].weight, averaged)
        assert torch.equal(model.vision_model.weight, live_vision)
    assert torch.equal(model.temporal_encoder[0].weight, live_temporal)
    assert torch.equal(model.vision_model.weight, live_vision)


def test_gram_pool_keeps_ct_rows_and_draws_abdominal_ct_at_its_share() -> None:
    rows = (
        [{"source": "ct_rate", "known_ontology": "ct_rate_18"}] * 6
        + [{"source": "abdomen_atlas", "known_ontology": "abdomen_12"}] * 2
        + [{"source": "totalseg_mri", "known_ontology": "mri_organ"}] * 3
        + [{"source": "bhsd", "known_ontology": "head_ct_ich"}]
    )
    ct_rows, weights = gram_pool_rows_and_weights(rows)

    assert [row["source"] for row in ct_rows] == ["ct_rate"] * 6 + ["abdomen_atlas"] * 2
    assert weights[:6] == [1.0] * 6
    abdomen_mass = sum(weights[6:])
    assert abdomen_mass / (abdomen_mass + sum(weights[:6])) == pytest.approx(GRAM_POOL_ABDOMEN_SHARE)


def test_gram_pool_is_empty_without_ct_rows() -> None:
    assert gram_pool_rows_and_weights([{"source": "totalseg_mri", "known_ontology": "mri_organ"}]) == ([], [])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
