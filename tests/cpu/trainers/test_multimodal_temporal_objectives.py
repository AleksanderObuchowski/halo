"""CPU tests for the temporal alignment objectives on a tiny tower: the soft maximum over slices, the focal slice
distillation, the centred-residual Gram loss, the frozen-2D volume forward, and one step of every objective."""

from __future__ import annotations

import itertools
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.configs.multimodal_alignment import TemporalAlignmentConfig
from halo.trainers.multimodal_embedding import temporal_objectives
from halo.trainers.multimodal_embedding.clipstral import CLIPSTRAL_MEAN, CLIPSTRAL_STD
from halo.trainers.multimodal_embedding.losses import CorLIPPULoss, PathologyPrototypeLoss, SigLIPHybridLoss
from halo.trainers.multimodal_embedding.temporal_alignment import apply_temporal_only_freeze
from halo.trainers.multimodal_embedding.temporal_features import (
    TEMPORAL_ENCODER_PREFIX,
    encode_texts_frozen,
    forward_frozen_2d_temporal,
    prepare_video_frames,
)
from halo.trainers.multimodal_embedding.temporal_objectives import (
    BHSD_EVERY_STEPS,
    GRAM_MIN_VOLUMES,
    GRAM_VOLUME_SHARE,
    PROTOTYPE_ONTOLOGY_ROWS,
    BhsdSliceObjective,
    CentredResidualObjective,
    TemporalAlignmentContext,
    VolumeContrastiveObjective,
    VolumeDeltaObjective,
    centred_residual_gram_loss,
    focal_slice_distillation_loss,
    soft_max_over_slices,
)

CPU = torch.device("cpu")
DEPTH = 4
IMAGE_SIZE = 8
PATCH_SIZE = 4
TOKEN_DIM = 6
PROJECTION_DIM = 5
VOCABULARY = 32


class _TinyVision(nn.Module):
    """Patch embedding, pre-projection norm and projection under the names the volume forward reads."""

    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = nn.Linear(3 * PATCH_SIZE * PATCH_SIZE, TOKEN_DIM)
        self.contrastive_pre_norm = nn.LayerNorm(TOKEN_DIM)
        self.visual_projection = nn.Linear(TOKEN_DIM, PROJECTION_DIM, bias=False)

    def encode_patches(self, frames: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        patches = F.unfold(frames.float(), kernel_size=PATCH_SIZE, stride=PATCH_SIZE).transpose(1, 2)
        grid = frames.shape[-1] // PATCH_SIZE
        return self.patch_embed(patches).reshape(-1, TOKEN_DIM), grid, grid


class _TinyTemporal(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mix = nn.Linear(TOKEN_DIM, TOKEN_DIM)

    def forward(self, patches: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        return patches + self.mix(patches)


class _Identity(nn.Module):
    def forward(self, patches: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        return patches


class _TinyClipstral(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_model = _TinyVision()
        self.temporal_encoder = _TinyTemporal()
        self.text_model = nn.Embedding(VOCABULARY, PROJECTION_DIM)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def get_text_features(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.text_model(input_ids).mean(dim=1)


class _Tokenizer:
    """Maps the first four characters of each text to token ids."""

    def __call__(self, texts: list[str], **_: Any) -> dict[str, torch.Tensor]:
        ids = torch.tensor([[ord(char) % VOCABULARY for char in text.ljust(4)[:4]] for text in texts])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def _unit(*shape: int) -> torch.Tensor:
    return F.normalize(torch.randn(*shape), dim=-1)


def test_the_soft_maximum_tends_to_the_best_slice_as_the_temperature_falls() -> None:
    torch.manual_seed(0)
    scores = torch.rand(3, 6)
    best = scores.amax(dim=1)

    assert torch.allclose(soft_max_over_slices(scores, 1e-4), best, atol=1e-4)
    for temperature in (0.07, 0.5):
        soft = soft_max_over_slices(scores, temperature)
        assert (soft > best).all(), "log-sum-exp over several slices lies above the best one"
        assert (soft <= best + temperature * math.log(scores.shape[1]) + 1e-6).all()


def test_the_soft_maximum_reduces_the_slice_axis_of_per_class_scores() -> None:
    scores = torch.zeros(2, 4, 3)
    scores[:, 1, :] = 5.0

    assert torch.allclose(soft_max_over_slices(scores, 1e-3), torch.full((2, 3), 5.0), atol=1e-2)


def test_the_gram_loss_is_zero_when_the_residuals_match() -> None:
    torch.manual_seed(1)
    volumes, slices = torch.randn(GRAM_MIN_VOLUMES, 6), torch.randn(GRAM_MIN_VOLUMES, 4, 6)

    assert centred_residual_gram_loss(volumes, slices, volumes.clone(), slices.clone()).item() == 0.0
    # A shift shared by all volumes, or by all slices of one volume, is removed by the centring.
    shifted = centred_residual_gram_loss(
        volumes + torch.randn(6), slices + torch.randn(GRAM_MIN_VOLUMES, 1, 6), volumes, slices
    )
    assert shifted.item() == pytest.approx(0.0, abs=1e-9)


def test_the_gram_loss_is_positive_and_trains_only_the_student() -> None:
    torch.manual_seed(2)
    volumes = torch.randn(GRAM_MIN_VOLUMES, 6, requires_grad=True)
    slices = torch.randn(GRAM_MIN_VOLUMES, 4, 6, requires_grad=True)
    target_volumes = torch.randn(GRAM_MIN_VOLUMES, 6, requires_grad=True)
    target_slices = torch.randn(GRAM_MIN_VOLUMES, 4, 6, requires_grad=True)

    loss = centred_residual_gram_loss(volumes, slices, target_volumes, target_slices)
    loss.backward()

    assert loss.item() > 1e-3
    assert volumes.grad.abs().sum() > 0 and slices.grad.abs().sum() > 0
    assert target_volumes.grad is None and target_slices.grad is None


def test_the_gram_loss_mixes_the_volume_and_the_slice_term() -> None:
    torch.manual_seed(3)
    volumes, target_volumes = torch.randn(GRAM_MIN_VOLUMES, 6), torch.randn(GRAM_MIN_VOLUMES, 6)
    slices, target_slices = torch.randn(GRAM_MIN_VOLUMES, 4, 6), torch.randn(GRAM_MIN_VOLUMES, 4, 6)

    def gram(tokens: torch.Tensor, dim: int) -> torch.Tensor:
        residuals = F.normalize(tokens - tokens.mean(dim=dim, keepdim=True), dim=-1)
        return residuals @ residuals.transpose(-1, -2)

    volume_term = F.mse_loss(gram(volumes, 0), gram(target_volumes, 0))
    slice_term = F.mse_loss(gram(slices, 1), gram(target_slices, 1))

    only_volumes = centred_residual_gram_loss(volumes, slices, target_volumes, slices)
    only_slices = centred_residual_gram_loss(volumes, slices, volumes, target_slices)
    assert only_volumes.item() == pytest.approx(GRAM_VOLUME_SHARE * volume_term.item(), rel=1e-5)
    assert only_slices.item() == pytest.approx((1.0 - GRAM_VOLUME_SHARE) * slice_term.item(), rel=1e-5)


def test_the_gram_loss_refuses_a_batch_below_the_minimum() -> None:
    volumes, slices = torch.randn(GRAM_MIN_VOLUMES - 1, 6), torch.randn(GRAM_MIN_VOLUMES - 1, 4, 6)

    with pytest.raises(ValueError, match=f"at least {GRAM_MIN_VOLUMES} volumes"):
        centred_residual_gram_loss(volumes, slices, volumes, slices)


def test_the_focal_loss_is_zero_when_each_volume_scores_like_its_only_slice() -> None:
    torch.manual_seed(4)
    slice_embeds = _unit(3, 1, 5)
    texts = _unit(3, 5)
    prototypes = {ontology: _unit(4, 5) for ontology in PROTOTYPE_ONTOLOGY_ROWS}
    metas = [{"known_ontology": "ct_rate_18"}, {"known_ontology": "abdomen_atlas"}, {"known_ontology": "totalseg_mri"}]

    loss = focal_slice_distillation_loss(slice_embeds[:, 0], slice_embeds, texts, prototypes, metas, temperature=0.07)

    assert loss.item() == pytest.approx(0.0, abs=1e-7)


def test_the_focal_loss_scores_a_volume_only_against_the_prototypes_of_its_ontology() -> None:
    torch.manual_seed(5)
    slice_embeds = _unit(2, 1, 5)
    volume_embeds = torch.stack([slice_embeds[0, 0], _unit(5)])
    # A zero caption embedding keeps the caption term at zero for the volume that left its slice embedding.
    texts = torch.stack([_unit(5), torch.zeros(5)])
    prototypes = {"ct_rate_18": _unit(4, 5)}

    def loss(second_ontology: str) -> float:
        metas = [{"known_ontology": "ct_rate_18"}, {"known_ontology": second_ontology}]
        return focal_slice_distillation_loss(
            volume_embeds, slice_embeds, texts, prototypes, metas, temperature=0.07
        ).item()

    assert loss("totalseg_mri") == pytest.approx(0.0, abs=1e-7)
    assert loss("ct_rate_18") > 1e-4


def test_the_focal_loss_pulls_the_volume_toward_the_slices_and_not_the_reverse() -> None:
    torch.manual_seed(6)
    volume_embeds = _unit(3, 5).requires_grad_(True)
    slice_embeds = _unit(3, 4, 5).requires_grad_(True)
    metas = [{"known_ontology": "mri_organ"}] * 3

    loss = focal_slice_distillation_loss(
        volume_embeds, slice_embeds, _unit(3, 5), {"mri_organ": _unit(2, 5)}, metas, temperature=0.07
    )
    loss.backward()

    assert loss.item() > 0
    assert volume_embeds.grad.abs().sum() > 0
    assert slice_embeds.grad is None


def test_prepared_frames_are_normalised_resized_and_bfloat16() -> None:
    frames = torch.full((1, 2, 3, 4, 4), 255, dtype=torch.uint8)

    prepared = prepare_video_frames(frames, 8)

    assert prepared.shape == (1, 2, 3, 8, 8) and prepared.dtype == torch.bfloat16
    expected = torch.tensor([(1.0 - mean) / std for mean, std in zip(CLIPSTRAL_MEAN, CLIPSTRAL_STD, strict=True)])
    assert torch.allclose(prepared.float().mean(dim=(0, 1, 3, 4)), expected, atol=2e-2)
    assert prepare_video_frames(frames, 4).shape == (1, 2, 3, 4, 4)


def test_frozen_text_embeddings_are_unit_norm_and_carry_no_gradient() -> None:
    embeds = encode_texts_frozen(_TinyClipstral(), _Tokenizer(), ["chest ct", "normal liver"], CPU, max_length=8)

    assert embeds.shape == (2, PROJECTION_DIM) and embeds.dtype == torch.float32
    assert torch.allclose(embeds.norm(dim=-1), torch.ones(2), atol=1e-6)
    assert not embeds.requires_grad


def test_the_volume_forward_returns_unit_features_of_the_documented_shapes() -> None:
    torch.manual_seed(7)
    features = forward_frozen_2d_temporal(_TinyClipstral(), torch.randn(3, DEPTH, 3, IMAGE_SIZE, IMAGE_SIZE))

    shapes = {
        "volume_embeds": (3, PROJECTION_DIM),
        "volume_mean_embeds": (3, PROJECTION_DIM),
        "slice_embeds": (3, DEPTH, PROJECTION_DIM),
        "frozen_slice_embeds": (3, DEPTH, PROJECTION_DIM),
        "volume_token_mean": (3, TOKEN_DIM),
        "slice_token_mean": (3, DEPTH, TOKEN_DIM),
        "frozen_volume_token_mean": (3, TOKEN_DIM),
        "frozen_slice_token_mean": (3, DEPTH, TOKEN_DIM),
    }
    for name, shape in shapes.items():
        value = getattr(features, name)
        assert value.shape == shape, name
        assert torch.allclose(value.norm(dim=-1), torch.ones(shape[:-1]), atol=1e-5), name
    assert features.token_std.shape == () and features.token_std.item() > 0


def test_the_volume_forward_sends_gradients_to_the_temporal_encoder_alone() -> None:
    torch.manual_seed(8)
    model = _TinyClipstral()
    features = forward_frozen_2d_temporal(model, torch.randn(2, DEPTH, 3, IMAGE_SIZE, IMAGE_SIZE))

    for name in ("frozen_slice_embeds", "frozen_volume_token_mean", "frozen_slice_token_mean"):
        assert not getattr(features, name).requires_grad, name
    trained = (
        features.volume_embeds.sum()
        + features.volume_mean_embeds.sum()
        + features.slice_embeds.sum()
        + features.volume_token_mean.sum()
        + features.slice_token_mean.sum()
    )
    trained.backward()

    assert all(param.grad is not None and param.grad.abs().sum() > 0 for param in model.temporal_encoder.parameters())
    # The projection and the norm sit after the temporal encoder, so they see a gradient; the patch encoder must not.
    assert all(param.grad is None for param in model.vision_model.patch_embed.parameters())


def test_an_identity_temporal_encoder_reproduces_the_frozen_features_and_a_zero_gram_loss() -> None:
    torch.manual_seed(9)
    model = _TinyClipstral()
    model.temporal_encoder = _Identity()

    features = forward_frozen_2d_temporal(model, torch.randn(GRAM_MIN_VOLUMES, DEPTH, 3, IMAGE_SIZE, IMAGE_SIZE))

    assert torch.allclose(features.slice_embeds, features.frozen_slice_embeds, atol=1e-6)
    assert torch.allclose(features.slice_token_mean, features.frozen_slice_token_mean, atol=1e-6)
    loss = centred_residual_gram_loss(
        features.volume_token_mean,
        features.slice_token_mean,
        features.frozen_volume_token_mean,
        features.frozen_slice_token_mean,
    )
    assert loss.item() == pytest.approx(0.0, abs=1e-9)


def _volume_item(index: int, ontology: str, source: str) -> dict[str, Any]:
    """One collated row of the volume dataset; every third row has no hard negative."""
    mri = ontology == "totalseg_mri"
    return {
        "frames": torch.randint(0, 256, (DEPTH, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.uint8),
        "text": f"report {index}",
        "hard_neg_text": None if index % 3 == 0 else f"wrong {index}",
        "meta": {
            "row_id": f"row{index}",
            "patient_id": f"patient{index}",
            "source": source,
            "modality": "3D MRI" if mri else "3D CT",
            "known_ontology": ontology,
            "pos_labels": [] if mri else ["Cardiomegaly"],
            "neg_labels": [] if mri else ["Lung nodule"],
            "mri_pos_labels": ["Liver"] if mri else [],
            "mri_neg_labels": ["Spleen"] if mri else [],
            "is_normal": False,
        },
    }


def _write_bhsd_volume(data_dir: Path, name: str, any_ich: list[int]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Write one head-CT volume and return its manifest row and its slice-label entry."""
    depth = len(any_ich)
    frames = np.random.default_rng(depth).integers(0, 256, (depth, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    np.savez(data_dir / f"{name}.npz", frames=frames)
    row = {"id": name, "volume_path": f"{name}.npz", "source": "bhsd", "known_ontology": "head_ct_ich"}
    labels = {
        "slice_ich": [[float(hit), 0.0, 0.0, 0.0, 0.0] for hit in any_ich],
        "slice_any_ich": any_ich,
        "slice_is_brain": [1] * depth,
    }
    return row, labels


def _gradient_norms(model: nn.Module) -> tuple[float, float]:
    """Summed gradient magnitude on the temporal encoder and on every other parameter."""
    temporal = frozen = 0.0
    for name, param in model.named_parameters():
        magnitude = 0.0 if param.grad is None else float(param.grad.abs().sum())
        if name.startswith(TEMPORAL_ENCODER_PREFIX):
            temporal += magnitude
        else:
            frozen += magnitude
    return temporal, frozen


def _context(tmp_path: Path, model: nn.Module, rng: random.Random) -> TemporalAlignmentContext:
    config = TemporalAlignmentConfig(
        output_dir=str(tmp_path / "out"),
        data_root=str(tmp_path),
        init_checkpoint="dense-alignment-average",
        per_device_train_batch_size=12,
        max_steps=2,
        focal_weight=0.6,
        centred_residual_weight=1.2,
        bhsd_slice_weight=0.15,
        delta_weight=0.15,
        report_to="none",
    )
    return TemporalAlignmentContext(config=config, model=model, tokenizer=_Tokenizer(), device=CPU, rng=rng)


@pytest.fixture
def frozen_model(monkeypatch) -> nn.Module:
    """The tiny tower with only its temporal encoder trainable, and volumes kept at their tiny size."""
    monkeypatch.setattr(temporal_objectives, "VOLUME_IMAGE_SIZE", IMAGE_SIZE)
    torch.manual_seed(10)
    model = _TinyClipstral()
    apply_temporal_only_freeze(model)
    return model


def test_the_batch_objectives_accumulate_gradients_on_the_temporal_encoder_alone(tmp_path, frozen_model) -> None:
    ctx = _context(tmp_path, frozen_model, random.Random(0))
    sources = [("ct_rate_18", "ct_rate"), ("abdomen_atlas", "abdomen_atlas"), ("totalseg_mri", "totalseg_mri")]
    volume_batch = [_volume_item(index, *sources[index % 3]) for index in range(6)]
    ct_batch = [_volume_item(index, "ct_rate_18", "ct_rate") for index in range(GRAM_MIN_VOLUMES)]
    delta_batch = [
        {
            "frames_a": _volume_item(index, "ct_rate_18", "ct_rate")["frames"],
            "frames_b": _volume_item(index, "ct_rate_18", "ct_rate")["frames"],
            "delta_text_ab": f"new finding {index}",
            "delta_text_ba": f"resolved finding {index}",
        }
        for index in range(4)
    ]
    cases = [
        (
            VolumeContrastiveObjective(
                ctx,
                itertools.repeat(volume_batch),
                corlip=CorLIPPULoss(),
                siglip=SigLIPHybridLoss(scale=20.0, bias=-11.0),
                proto=PathologyPrototypeLoss(),
            ),
            {"within_std", "loss_cor_3d", "batch_acc_3d", "loss_focal_lse"},
        ),
        (CentredResidualObjective(ctx, itertools.repeat(ct_batch)), {"loss_centred_res"}),
        (VolumeDeltaObjective(ctx, itertools.repeat(delta_batch)), {"loss_delta_3d", "delta_3d_acc"}),
    ]

    for objective, expected_metrics in cases:
        frozen_model.zero_grad(set_to_none=True)
        metrics = objective.accumulate(1)
        temporal, frozen = _gradient_norms(frozen_model)
        assert set(metrics) == expected_metrics, objective.name
        assert all(math.isfinite(value) for value in metrics.values()), (objective.name, metrics)
        assert temporal > 0 and frozen == 0.0, (objective.name, temporal, frozen)


def test_the_focal_term_is_left_out_at_weight_zero(tmp_path, frozen_model) -> None:
    ctx = _context(tmp_path, frozen_model, random.Random(0))
    ctx.config.focal_weight = 0.0
    batch = [_volume_item(index, "ct_rate_18", "ct_rate") for index in range(4)]
    objective = VolumeContrastiveObjective(
        ctx, itertools.repeat(batch), corlip=CorLIPPULoss(), siglip=SigLIPHybridLoss(), proto=PathologyPrototypeLoss()
    )

    assert "loss_focal_lse" not in objective.accumulate(1)


def test_the_head_ct_objective_skips_steps_without_touching_the_shared_rng(tmp_path, frozen_model) -> None:
    rng = random.Random(3)
    ctx = _context(tmp_path, frozen_model, rng)
    written = [
        _write_bhsd_volume(tmp_path, "bleed", [0, 1, 1, 0, 0, 0]),
        _write_bhsd_volume(tmp_path, "clean", [0, 0, 0, 0, 0, 0, 0, 0]),
    ]
    objective = BhsdSliceObjective(
        ctx,
        bhsd_rows=[row for row, _ in written],
        bhsd_labels={row["id"]: labels for row, labels in written},
        num_frames=DEPTH,
    )
    state = rng.getstate()

    assert objective.accumulate(BHSD_EVERY_STEPS + 1) == {}
    assert rng.getstate() == state, "a skipped step must leave the draws of the other objectives where they were"
    assert all(param.grad is None for param in frozen_model.parameters())

    metrics = objective.accumulate(BHSD_EVERY_STEPS)
    temporal, frozen = _gradient_norms(frozen_model)
    assert set(metrics) == {"loss_bhsd"} and math.isfinite(metrics["loss_bhsd"])
    assert rng.getstate() != state
    assert temporal > 0 and frozen == 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
