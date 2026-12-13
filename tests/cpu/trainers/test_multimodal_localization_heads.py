#!/usr/bin/env python
"""The training-only localization heads: the coordinate head's loss on hand-computable grids and under SGD, and
the captioner's target masking, causality, tied output and frozen embedding buffer."""

import math

import pytest
import torch

from halo.trainers.multimodal_embedding.localization_heads import AuxiliaryLocCaDecoder, InteriorCoordinateHead

VOCAB_SIZE = 12
TEXT_DIM = 6
VIS_DIM = 8


def _zero_head(vis_dim: int) -> InteriorCoordinateHead:
    head = InteriorCoordinateHead(vis_dim=vis_dim)
    with torch.no_grad():
        head.head.weight.zero_()
        head.head.bias.zero_()
    return head


def _coordinate_tokens(grid_h: int, grid_w: int) -> torch.Tensor:
    """(1, grid_h * grid_w, 2) tokens holding each interior token's (row, column) target; the border holds 9."""
    tokens = torch.full((grid_h, grid_w, 2), 9.0)
    tokens[1:-1, 1:-1, 0] = torch.linspace(-1.0, 1.0, grid_h - 2)[:, None]
    tokens[1:-1, 1:-1, 1] = torch.linspace(-1.0, 1.0, grid_w - 2)[None, :]
    return tokens.reshape(1, grid_h * grid_w, 2)


def test_coordinate_loss_of_a_zero_head_is_the_mean_smooth_l1_of_the_targets():
    """Interior rows of a 5x7 grid sit at (-1, 0, 1) and columns at (-1, -0.5, 0, 0.5, 1); smooth-L1 from zero is
    half the square: (1/3 + 1/4) / 2 over the two coordinates."""
    loss = _zero_head(VIS_DIM)(torch.randn(2, 35, VIS_DIM), 5, 7)
    assert loss.item() == pytest.approx((1 / 3 + 1 / 4) / 2)


def test_coordinate_loss_is_zero_for_a_head_that_reads_row_then_column():
    head = _zero_head(2)
    with torch.no_grad():
        head.head.weight.copy_(torch.eye(2))
    assert head(_coordinate_tokens(5, 7), 5, 7).item() == pytest.approx(0.0, abs=1e-12)
    swapped = _coordinate_tokens(5, 7).flip(-1)
    assert head(swapped, 5, 7).item() > 0.1


def test_coordinate_loss_ignores_border_tokens():
    torch.manual_seed(0)
    head = InteriorCoordinateHead(vis_dim=VIS_DIM)
    tokens = torch.randn(2, 25, VIS_DIM)
    moved = tokens.clone().reshape(2, 5, 5, VIS_DIM)
    moved[:, [0, 4]] += 5.0
    moved[:, :, [0, 4]] -= 3.0
    assert head(moved.reshape(2, 25, VIS_DIM), 5, 5).item() == head(tokens, 5, 5).item()

    tokens.requires_grad_(True)
    head(tokens, 5, 5).backward()
    gradient = tokens.grad.reshape(2, 5, 5, VIS_DIM)
    assert gradient[:, 1:4, 1:4].abs().sum() > 0
    gradient[:, 1:4, 1:4] = 0.0
    assert gradient.abs().sum() == 0


def test_coordinate_loss_decreases_under_a_few_sgd_steps():
    torch.manual_seed(0)
    head = InteriorCoordinateHead(vis_dim=VIS_DIM)
    tokens = torch.randn(3, 36, VIS_DIM)
    optimizer = torch.optim.SGD(head.parameters(), lr=0.1)
    losses = []
    for _ in range(5):
        optimizer.zero_grad()
        loss = head(tokens, 6, 6)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert all(later < earlier for earlier, later in zip(losses, losses[1:], strict=False))


@pytest.fixture
def text_embedding() -> torch.Tensor:
    return torch.randn(VOCAB_SIZE, TEXT_DIM, generator=torch.Generator().manual_seed(0))


@pytest.fixture
def decoder(text_embedding) -> AuxiliaryLocCaDecoder:
    torch.manual_seed(1)
    return AuxiliaryLocCaDecoder(VIS_DIM, text_embedding, d_model=16, nhead=2).eval()


@pytest.fixture
def merged_tokens() -> torch.Tensor:
    return torch.randn(2, 9, VIS_DIM, generator=torch.Generator().manual_seed(2))


def _captions() -> tuple[torch.Tensor, torch.Tensor]:
    input_ids = torch.tensor([[1, 5, 7, 3, 9, 4], [1, 8, 2, 6, 11, 11]])
    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]])
    return input_ids, attention_mask


def test_captioner_keeps_a_frozen_bfloat16_copy_of_the_text_embedding_outside_the_state_dict(text_embedding):
    source = text_embedding.to(torch.bfloat16)
    decoder = AuxiliaryLocCaDecoder(VIS_DIM, source, d_model=16, nhead=2)
    assert decoder.frozen_tok_emb.dtype == torch.bfloat16
    assert torch.equal(decoder.frozen_tok_emb, source)
    assert "frozen_tok_emb" not in decoder.state_dict()
    assert all(parameter.shape[0] != VOCAB_SIZE for parameter in decoder.parameters())
    source.zero_()
    assert decoder.frozen_tok_emb.abs().sum() > 0


def test_captioner_logits_are_products_with_the_frozen_embedding_rows(decoder, merged_tokens):
    """Identical embedding rows give every token the same logit, whatever the decoder predicts."""
    with torch.no_grad():
        decoder.frozen_tok_emb.copy_(decoder.frozen_tok_emb[3].expand(VOCAB_SIZE, TEXT_DIM))
    loss = decoder(merged_tokens, *_captions())
    assert loss.item() == pytest.approx(math.log(VOCAB_SIZE), abs=1e-5)


def test_captioner_loss_is_log_vocabulary_when_the_tied_output_is_zero(decoder, merged_tokens):
    """A zero output projection gives zero logits against every embedding row: uniform cross-entropy."""
    with torch.no_grad():
        decoder.out_to_txt.weight.zero_()
    loss = decoder(merged_tokens, *_captions())
    assert loss.item() == pytest.approx(math.log(VOCAB_SIZE), abs=1e-6)


def test_captioner_ignores_tokens_behind_the_attention_mask(decoder, merged_tokens):
    """Padded targets are not scored, and the causal mask keeps them out of every earlier prediction."""
    input_ids, attention_mask = _captions()
    repadded = input_ids.clone()
    repadded[1, 4:] = torch.tensor([3, 10])
    reference = decoder(merged_tokens, input_ids, attention_mask).item()
    assert decoder(merged_tokens, repadded, attention_mask).item() == reference


def test_captioner_scores_attended_targets_and_skips_token_id_zero(decoder, merged_tokens):
    input_ids, attention_mask = _captions()
    reference = decoder(merged_tokens, input_ids, attention_mask).item()

    retargeted = input_ids.clone()
    retargeted[0, 5] = 10
    assert decoder(merged_tokens, retargeted, attention_mask).item() != reference

    # A final target of id 0 drops out of the mean, exactly as a masked one does.
    zero_target = input_ids.clone()
    zero_target[0, 5] = 0
    masked_target = attention_mask.clone()
    masked_target[0, 5] = 0
    assert decoder(merged_tokens, zero_target, attention_mask).item() == pytest.approx(
        decoder(merged_tokens, input_ids, masked_target).item(), abs=1e-6
    )


@pytest.mark.parametrize(
    ("input_ids", "attention_mask"),
    [
        (torch.tensor([[1, 5], [1, 8]]), torch.ones(2, 2, dtype=torch.long)),
        (_captions()[0], torch.zeros(2, 6, dtype=torch.long)),
        (torch.zeros(2, 6, dtype=torch.long), torch.ones(2, 6, dtype=torch.long)),
    ],
    ids=["too_short", "nothing_attended", "only_id_zero"],
)
def test_captioner_without_a_target_returns_a_zero_connected_to_the_tokens(
    decoder, merged_tokens, input_ids, attention_mask
):
    merged_tokens.requires_grad_(True)
    loss = decoder(merged_tokens, input_ids, attention_mask)
    assert loss.item() == 0.0
    loss.backward()
    assert merged_tokens.grad.abs().sum() == 0


def test_captioner_reads_the_merged_tokens_and_trains_its_own_layers(decoder, merged_tokens):
    merged_tokens.requires_grad_(True)
    loss = decoder(merged_tokens, *_captions())
    loss.backward()
    assert merged_tokens.grad.abs().sum() > 0
    assert decoder.vis_in[1].weight.grad.abs().sum() > 0
    assert decoder.out_to_txt.weight.grad.abs().sum() > 0
    other_image = decoder(merged_tokens.detach().flip(0), *_captions())
    assert other_image.item() != loss.item()


def test_captioner_tells_repeated_tokens_apart_by_position(decoder, merged_tokens):
    """Without the position embedding a run of one token is the same query at every step."""
    input_ids = torch.tensor([[1, 5, 5, 5, 5, 7], [1, 8, 8, 8, 8, 2]])
    attention_mask = torch.ones_like(input_ids)
    reference = decoder(merged_tokens, input_ids, attention_mask).item()
    with torch.no_grad():
        decoder.pos_emb.weight.zero_()
    assert decoder(merged_tokens, input_ids, attention_mask).item() != pytest.approx(reference, abs=1e-4)


def test_captioner_loss_decreases_under_a_few_sgd_steps(decoder, merged_tokens):
    optimizer = torch.optim.SGD(decoder.parameters(), lr=0.05)
    first = decoder(merged_tokens, *_captions()).item()
    for _ in range(10):
        optimizer.zero_grad()
        decoder(merged_tokens, *_captions()).backward()
        optimizer.step()
    assert decoder(merged_tokens, *_captions()).item() < first


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
