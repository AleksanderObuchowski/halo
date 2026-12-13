#!/usr/bin/env python
"""The dense-token regularizers on hand-computable tokens: each loss at its zero and at one value worked out by
hand, the teachers' stop-gradient, and the frozen RAD-DINO teacher on a tiny local DINOv2 checkpoint."""

import math

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import BitImageProcessor, Dinov2Config, Dinov2Model

from halo.trainers.multimodal_embedding.dense_regularizers import (
    DenseSpatialAdapters,
    FrozenRadDINO,
    gram_anchor_loss,
    merged_token_diagnostics,
    sharp_anti_sink_loss,
    sinder_layer_loss,
)

# Row-major positions of the outer ring and of the interior of a 5x5 grid: 16 and 9 tokens.
BORDER_5X5 = [i for i in range(25) if i // 5 in (0, 4) or i % 5 in (0, 4)]
INTERIOR_5X5 = [i for i in range(25) if i not in BORDER_5X5]
# Two orthogonal layer-norm fixed points (zero mean, unit variance), each of norm 2.
U1 = torch.tensor([1.0, 1.0, -1.0, -1.0])
U2 = torch.tensor([1.0, -1.0, 1.0, -1.0])


def _tokens_5x5(border: float, interior: float, channels: int = 3) -> torch.Tensor:
    tokens = torch.full((2, 25, channels), interior)
    tokens[:, BORDER_5X5] = border
    return tokens


def _block_constant_tokens(block_vectors: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
    """(1, grid_h * grid_w, D) tokens whose 2x2 block ``k`` (row-major over blocks) holds ``block_vectors[k]``."""
    blocks = block_vectors.reshape(grid_h // 2, grid_w // 2, -1)
    return blocks.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1).reshape(1, grid_h * grid_w, -1)


def test_anti_sink_is_zero_and_reports_no_border_argmax_when_the_interior_wins_every_channel():
    loss, metrics = sharp_anti_sink_loss(_tokens_5x5(border=0.0, interior=10.0), 5, 5)
    assert loss.item() == 0.0
    assert metrics == {"loss_anti_sink": 0.0, "border_amax_frac": 0.0}


def test_anti_sink_reports_border_fraction_one_and_the_hand_computed_loss_when_the_border_wins():
    """The soft border share saturates at 1, so the excess is 1 - 0.19 and the margin 10 - 0 + 0.05:
    2 * 0.81 + 2 * 0.81^2 + 0.5 * 10.05."""
    loss, metrics = sharp_anti_sink_loss(_tokens_5x5(border=10.0, interior=0.0), 5, 5)
    assert metrics["border_amax_frac"] == 1.0
    assert loss.item() == pytest.approx(2 * 0.81 + 2 * 0.81**2 + 0.5 * 10.05, abs=1e-5)
    assert metrics["loss_anti_sink"] == pytest.approx(loss.item())


def test_anti_sink_on_uniform_tokens_charges_the_border_area_above_the_target():
    """Equal tokens give the border its area share, 16 / 25, and a margin of the 0.05 offset alone."""
    excess = 16 / 25 - 0.19
    loss, _ = sharp_anti_sink_loss(torch.ones(2, 25, 3), 5, 5)
    assert loss.item() == pytest.approx(2 * excess + 2 * excess**2 + 0.5 * 0.05, abs=1e-5)


def test_anti_sink_target_and_temperature_are_the_callers_to_set():
    uniform = torch.ones(2, 25, 3)
    at_area_share, _ = sharp_anti_sink_loss(uniform, 5, 5, target_border_frac=0.65)
    assert at_area_share.item() == 0.0
    mild = _tokens_5x5(border=0.1, interior=0.0)
    sharp, _ = sharp_anti_sink_loss(mild, 5, 5, soft_tau=0.01)
    smooth, _ = sharp_anti_sink_loss(mild, 5, 5, soft_tau=10.0)
    assert sharp.item() > smooth.item() > 0.0


def test_anti_sink_gradient_lowers_border_tokens_and_raises_interior_ones():
    tokens = _tokens_5x5(border=1.0, interior=0.5).requires_grad_(True)
    loss, _ = sharp_anti_sink_loss(tokens, 5, 5)
    loss.backward()
    assert (tokens.grad[:, BORDER_5X5] > 0).all()
    assert (tokens.grad[:, INTERIOR_5X5] < 0).all()


@pytest.mark.parametrize(("grid_h", "grid_w"), [(2, 8), (8, 2), (4, 5)])
def test_anti_sink_refuses_a_grid_without_interior_or_off_the_token_count(grid_h, grid_w):
    with pytest.raises(ValueError, match="sharp_anti_sink_loss"):
        sharp_anti_sink_loss(torch.ones(1, 16, 3), grid_h, grid_w)


def test_sinder_is_zero_when_no_token_norm_exceeds_the_ratio():
    layers = {3: torch.ones(2, 9, 4), 5: 3.9 * torch.ones(2, 9, 4)}
    layers[5][:, 1:] = 1.0
    loss, max_ratio = sinder_layer_loss(layers, (3, 5), 4.0)
    assert loss.item() == 0.0
    assert max_ratio == pytest.approx((1.0 + 3.9) / 2)


def test_sinder_charges_the_squared_excess_of_an_outlier_over_the_median_norm():
    """One of 9 tokens at 10x the median with ratio 4: (10 - 4)^2 / 9 on that layer, 0 on the clean one."""
    outlier = torch.ones(1, 9, 4)
    outlier[0, 4] = 10.0
    layers = {3: outlier, 5: torch.ones(1, 9, 4)}
    loss, max_ratio = sinder_layer_loss(layers, (3, 5), 4.0)
    assert loss.item() == pytest.approx((36.0 / 9 + 0.0) / 2)
    assert max_ratio == pytest.approx((10.0 + 1.0) / 2)
    only_outlier, _ = sinder_layer_loss(layers, (3,), 4.0)
    assert only_outlier.item() == pytest.approx(36.0 / 9)


def test_sinder_gradient_shrinks_only_the_outlier_token():
    tokens = torch.ones(1, 9, 4)
    tokens[0, 4] = 10.0
    tokens.requires_grad_(True)
    loss, _ = sinder_layer_loss({3: tokens}, (3,), 4.0)
    loss.backward()
    assert (tokens.grad[0, 4] > 0).all()
    assert tokens.grad[0, [0, 1, 2, 3, 5, 6, 7, 8]].abs().sum() == 0


@pytest.mark.parametrize("target_layers", [(3, 7), ()])
def test_sinder_refuses_a_target_layer_that_was_not_captured(target_layers):
    with pytest.raises(ValueError, match="capture_layers"):
        sinder_layer_loss({3: torch.ones(1, 9, 4)}, target_layers, 4.0)


def test_gram_anchor_is_zero_when_student_tokens_equal_the_teacher_tokens():
    torch.manual_seed(0)
    tokens = torch.randn(2, 4 * 6, 5)
    loss, metrics = gram_anchor_loss(tokens, torch.randn(2, 6, 5), tokens.clone(), 4, 6)
    assert loss.item() == pytest.approx(0.0, abs=1e-12)
    assert metrics == {"gram_l24_l16": pytest.approx(0.0, abs=1e-12)}


def test_gram_anchor_pools_two_by_two_over_the_row_major_grid():
    """Each 2x2 block of a 4x6 grid holds one basis vector, so the pooled Gram is the identity; a teacher of
    identical tokens has an all-ones Gram: 30 of 36 entries differ by 1."""
    student = _block_constant_tokens(torch.eye(6), 4, 6)
    orthogonal_teacher = _block_constant_tokens(torch.eye(6).flip(0), 4, 6)
    collapsed_teacher = torch.ones(1, 24, 6)
    matched, _ = gram_anchor_loss(student, torch.zeros(1, 6, 6), orthogonal_teacher, 4, 6)
    collapsed, metrics = gram_anchor_loss(student, torch.zeros(1, 6, 6), collapsed_teacher, 4, 6)
    assert matched.item() == pytest.approx(0.0, abs=1e-12)
    assert collapsed.item() == pytest.approx(30 / 36)
    assert metrics["gram_l24_l16"] == pytest.approx(30 / 36)


def test_gram_anchor_pools_by_averaging():
    """A block of three e1 and one e2 averages to (3, 1) / 4, which a block-constant teacher of (3, 1) matches."""
    e1, e2 = torch.eye(4)[0], torch.eye(4)[1]
    student = e1.repeat(1, 16, 1)
    student[0, 8] = e2  # row 2, column 0: the bottom-left block
    means = torch.stack([e1, e1, 3 * e1 + e2, e1])
    loss, _ = gram_anchor_loss(student, torch.zeros(1, 4, 4), _block_constant_tokens(means, 4, 4), 4, 4)
    assert loss.item() == pytest.approx(0.0, abs=1e-12)
    # The pooled Gram holds cos = 3 / sqrt(10) on the 6 entries pairing the mixed block with another one,
    # against 1 for a collapsed teacher.
    collapsed, _ = gram_anchor_loss(student, torch.zeros(1, 4, 4), torch.ones(1, 16, 4), 4, 4)
    assert collapsed.item() == pytest.approx(6 * (1 - 3 / math.sqrt(10)) ** 2 / 16, rel=1e-4)


def test_gram_anchor_adds_the_rad_dino_terms_on_the_selected_rows_only():
    """Row 1 is collapsed against orthonormal RAD-DINO patches: 12 of 16 Gram entries differ by 1 for both the
    final-layer and the merged tokens, weighted 0.75 and 0.50. Row 0 would add nothing, and is not selected."""
    eye = torch.eye(4)
    final = torch.cat([_block_constant_tokens(eye, 4, 4), torch.ones(1, 16, 4)])
    teacher = final.clone()
    merged = torch.cat([eye[None], torch.ones(1, 4, 4)])
    loss, metrics = gram_anchor_loss(final, merged, teacher, 4, 4, dino_patches_sub=3.0 * eye[None], cxr_idx=[1])
    assert metrics == {
        "gram_l24_l16": pytest.approx(0.0, abs=1e-12),
        "gram_l24_dino": pytest.approx(0.75),
        "gram_h_dino": pytest.approx(0.75),
    }
    assert loss.item() == pytest.approx(0.75 * 0.75 + 0.50 * 0.75)

    matching_row, metrics = gram_anchor_loss(final, merged, teacher, 4, 4, dino_patches_sub=eye[None], cxr_idx=[0])
    assert matching_row.item() == pytest.approx(0.0, abs=1e-12)
    assert set(metrics) == {"gram_l24_l16", "gram_l24_dino", "gram_h_dino"}


@pytest.mark.parametrize("dino_patches", [None, torch.ones(0, 4, 4)], ids=["no_patches", "empty_patches"])
def test_gram_anchor_skips_the_rad_dino_terms_without_selected_rows(dino_patches):
    final = torch.ones(1, 16, 4)
    loss, metrics = gram_anchor_loss(
        final, torch.ones(1, 4, 4), final, 4, 4, dino_patches_sub=dino_patches, cxr_idx=[]
    )
    assert set(metrics) == {"gram_l24_l16"}
    assert loss.item() == pytest.approx(0.0, abs=1e-12)


def test_gram_anchor_sends_no_gradient_into_the_teachers():
    torch.manual_seed(0)
    final = torch.randn(2, 16, 4, requires_grad=True)
    merged = torch.randn(2, 4, 4, requires_grad=True)
    teacher = torch.randn(2, 16, 4, requires_grad=True)
    dino = torch.randn(1, 4, 6, requires_grad=True)
    loss, _ = gram_anchor_loss(final, merged, teacher, 4, 4, dino_patches_sub=dino, cxr_idx=[1])
    loss.backward()
    assert teacher.grad is None and dino.grad is None
    assert final.grad.abs().sum() > 0
    assert merged.grad[1].abs().sum() > 0 and merged.grad[0].abs().sum() == 0


def _diagnostic_grid() -> torch.Tensor:
    """One 4x4 image. Border: five ``+U2``, five ``-U2``, one ``+U1`` and one ``-U1``; interior: three ``+U1``
    and one ``-U1``. The mean token is ``U1 / 8``."""
    tokens = torch.empty(1, 16, 4)
    border = [i for i in range(16) if i // 4 in (0, 3) or i % 4 in (0, 3)]
    tokens[0, border[0:5]] = U2
    tokens[0, border[5:10]] = -U2
    tokens[0, border[10]] = U1
    tokens[0, border[11]] = -U1
    tokens[0, [5, 6, 9]] = U1
    tokens[0, 10] = -U1
    return tokens


def test_diagnostics_match_the_hand_computed_rank_and_border_gap():
    """Deviations from the mean token are 7/8 * 2 for ``+U1``, 9/8 * 2 for ``-U1`` and sqrt(4 + 1/16) for
    ``+-U2``. The border maximum is the ``-U1`` token, 2.25; the interior 90th percentile interpolates
    (1.75, 1.75, 1.75, 2.25) at 1.75 + 0.7 * 0.5. Centered energy is 40 along U2 and 23 along U1."""
    diagnostics = merged_token_diagnostics(_diagnostic_grid(), 4, 4)
    shares = (40 / 63, 23 / 63)
    assert diagnostics == {
        "diag_ln_erank": round(math.exp(-sum(share * math.log(share) for share in shares)), 2),
        "diag_ln_bmax": 2.25,
        "diag_ln_ip90": 2.1,
        "diag_ln_gap": 0.15,
    }


def test_diagnostics_are_invariant_to_a_per_token_shift_and_scale():
    """The layer norm in front removes each token's own mean and scale."""
    reference = merged_token_diagnostics(_diagnostic_grid(), 4, 4)
    assert merged_token_diagnostics(3.0 * _diagnostic_grid() + 7.0, 4, 4) == reference


def test_diagnostics_rank_reads_the_first_2048_tokens_only():
    """128 images fill the 2048-token budget with a balanced rank-1 set; four more images along U2 stay unread."""
    balanced = torch.cat([U1.expand(8, 4), (-U1).expand(8, 4)])
    read = balanced.expand(128, 16, 4)
    unread = torch.cat([U2.expand(8, 4), (-U2).expand(8, 4)]).expand(4, 16, 4)
    assert merged_token_diagnostics(torch.cat([read, unread]), 4, 4)["diag_ln_erank"] == 1.0
    assert merged_token_diagnostics(torch.cat([unread, read]), 4, 4)["diag_ln_erank"] > 1.0


def _identity_adapters(dim: int) -> DenseSpatialAdapters:
    """Adapters whose layer-16 projection is the identity, so a matching teacher is reproduced exactly."""
    adapters = DenseSpatialAdapters(vis_dim=dim, dino_dim=3)
    with torch.no_grad():
        adapters.l16_proj.weight.copy_(torch.eye(dim))
        adapters.l16_proj.bias.zero_()
    return adapters


def test_l16_distillation_is_zero_when_the_merged_tokens_equal_the_pooled_teacher():
    basis = torch.eye(4)
    loss, cosine = _identity_adapters(4).l16_distill_loss(basis[None], _block_constant_tokens(basis, 4, 4), 4, 4)
    assert loss.item() == pytest.approx(0.0, abs=1e-7)
    assert cosine == pytest.approx(1.0)


def test_l16_distillation_against_an_orthogonal_teacher_costs_the_feature_term_alone():
    """The Grams are both the identity. Each projected token is orthogonal to its teacher: cosine 0, and
    smooth-L1 of two unit differences over four coordinates, 2 * 0.5 / 4."""
    basis = torch.eye(4)
    teacher = _block_constant_tokens(basis.roll(1, dims=0), 4, 4)
    loss, cosine = _identity_adapters(4).l16_distill_loss(basis[None], teacher, 4, 4)
    assert cosine == pytest.approx(0.0, abs=1e-7)
    assert loss.item() == pytest.approx(0.5 * 1.0 + 0.5 * 0.25)


def test_l16_distillation_adds_twice_the_gram_mismatch():
    """Collapsed merged tokens against an orthonormal teacher: Gram MSE 12 / 16, weighted 2; every projected
    token is (1, 1, 1, 1) / 2, at cosine 0.5 and smooth-L1 0.125 to its basis-vector teacher."""
    teacher = _block_constant_tokens(torch.eye(4), 4, 4)
    loss, cosine = _identity_adapters(4).l16_distill_loss(torch.ones(1, 4, 4), teacher, 4, 4)
    assert cosine == pytest.approx(0.5)
    assert loss.item() == pytest.approx(0.5 * 0.5 + 0.5 * 0.125 + 2.0 * 0.75)


def test_distillation_trains_the_adapter_and_the_tokens_but_not_the_teachers():
    torch.manual_seed(0)
    adapters = DenseSpatialAdapters(vis_dim=4, dino_dim=3)
    merged = torch.randn(2, 4, 4, requires_grad=True)
    layer16 = torch.randn(2, 16, 4, requires_grad=True)
    dino = torch.randn(2, 4, 3, requires_grad=True)

    loss, _ = adapters.l16_distill_loss(merged, layer16, 4, 4)
    loss.backward()
    assert layer16.grad is None
    assert merged.grad.abs().sum() > 0 and adapters.l16_proj.weight.grad.abs().sum() > 0
    assert adapters.dino_proj[0].weight.grad is None

    loss, cosine = adapters.dino_distill_loss(merged, dino)
    loss.backward()
    assert dino.grad is None
    assert adapters.dino_proj[0].weight.grad.abs().sum() > 0
    assert -1.0 <= cosine <= 1.0


def test_dino_distillation_loss_falls_under_sgd_on_the_adapter():
    torch.manual_seed(0)
    adapters = DenseSpatialAdapters(vis_dim=4, dino_dim=3)
    merged, dino = torch.randn(2, 4, 4), torch.randn(2, 4, 3)
    optimizer = torch.optim.SGD(adapters.parameters(), lr=0.5)
    first, first_cosine = adapters.dino_distill_loss(merged, dino)
    for _ in range(20):
        optimizer.zero_grad()
        loss, _ = adapters.dino_distill_loss(merged, dino)
        loss.backward()
        optimizer.step()
    last, last_cosine = adapters.dino_distill_loss(merged, dino)
    assert last.item() < first.item()
    assert last_cosine > first_cosine


@pytest.fixture(scope="module")
def tiny_rad_dino(tmp_path_factory) -> FrozenRadDINO:
    """A randomly initialized DINOv2 with a 2x2 patch grid, saved locally with its processor."""
    directory = tmp_path_factory.mktemp("tiny_dinov2")
    torch.manual_seed(0)
    config = Dinov2Config(
        hidden_size=16, num_hidden_layers=1, num_attention_heads=2, mlp_ratio=2, image_size=28, patch_size=14
    )
    Dinov2Model(config).save_pretrained(directory)
    BitImageProcessor(
        do_resize=True, size={"shortest_edge": 28}, do_center_crop=True, crop_size={"height": 28, "width": 28}
    ).save_pretrained(directory)
    return FrozenRadDINO(str(directory), torch.device("cpu"))


def test_rad_dino_teacher_is_frozen_in_eval_mode_and_bfloat16(tiny_rad_dino):
    assert not tiny_rad_dino.model.training
    parameters = list(tiny_rad_dino.model.parameters())
    assert not any(parameter.requires_grad for parameter in parameters)
    assert {parameter.dtype for parameter in parameters} == {torch.bfloat16}


def test_rad_dino_patches_drop_the_class_token_and_resample_row_major_to_20x20(tiny_rad_dino):
    values = np.random.default_rng(0).integers(0, 256, size=(2, 40, 28, 3), dtype=np.uint8)
    images = [Image.fromarray(image) for image in values]
    patches = tiny_rad_dino.encode_patches_20x20(images)
    assert patches.shape == (2, 400, 16)
    assert patches.dtype == torch.float32
    assert not patches.requires_grad

    inputs = tiny_rad_dino.processor(images=images, return_tensors="pt")
    hidden = tiny_rad_dino.model(pixel_values=inputs["pixel_values"].to(torch.bfloat16)).last_hidden_state.float()
    assert hidden.shape == (2, 1 + 4, 16)
    # Bilinear resampling without aligned corners clamps at the edges: the four output corners are the four
    # source patches, in row-major order.
    torch.testing.assert_close(patches[:, [0, 19, 380, 399]], hidden[:, 1:], rtol=0, atol=1e-6)
    # Column 9 of the top row samples source column (9 + 0.5) * 2 / 20 - 0.5 = 0.45 between the two top patches.
    torch.testing.assert_close(patches[:, 9], 0.55 * hidden[:, 1] + 0.45 * hidden[:, 2], rtol=0, atol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
