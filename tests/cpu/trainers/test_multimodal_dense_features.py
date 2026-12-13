#!/usr/bin/env python
"""``encode_images_dense`` on a tiny tower: its global embedding against the tower's own forward, the captured
blocks, the bfloat16 pixel rounding and the image squaring in front of it."""

import dataclasses
import types

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from halo.trainers.multimodal_embedding.dense_features import (
    DenseVisionFeatures,
    encode_images_dense,
    precompute_rope_freqs_2d,
    square_images,
)

IMAGE_SIZE = 16
PATCH_SIZE = 4
NUM_LAYERS = 4
HEAD_DIM = 4
ROPE_THETA = 100.0
CPU = torch.device("cpu")


def precompute_freqs_cis_2d(dim: int, height: int, width: int, theta: float, device: torch.device) -> torch.Tensor:
    """Stands in for the remote-code table ``precompute_rope_freqs_2d`` reads from the module of the tower's class:
    one (row, column) pair per token, scaled by ``dim / theta``."""
    rows = torch.arange(height, device=device, dtype=torch.float32).repeat_interleave(width)
    cols = torch.arange(width, device=device, dtype=torch.float32).repeat(height)
    return torch.stack([rows, cols], dim=-1) * dim / theta


class _Block(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor, is_causal: bool) -> torch.Tensor:
        if is_causal is not False:
            raise AssertionError("the vision blocks run bidirectionally")
        return x + torch.tanh(self.linear(x)) + freqs_cis.sum(dim=-1)[None, :, None]


class _PatchMerger(nn.Module):
    def __init__(self, dim: int, merge: int) -> None:
        super().__init__()
        self.merge = merge
        self.merging_layer = nn.Linear(dim * merge * merge, dim, bias=False)

    def forward(self, x: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        image = x.view(x.shape[0], grid_h, grid_w, x.shape[-1]).permute(0, 3, 1, 2)
        return self.merging_layer(F.unfold(image, kernel_size=self.merge, stride=self.merge).transpose(1, 2))


class _Tower(nn.Module):
    """The attributes ``encode_images_dense`` reads, with the forward of the released tower."""

    def __init__(self, dim: int = 8, projection_dim: int = 6) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(vision_head_dim=HEAD_DIM, vision_rope_theta=ROPE_THETA)
        self.spatial_merge_size = 2
        self.patch_conv = nn.Conv2d(3, dim, kernel_size=PATCH_SIZE, stride=PATCH_SIZE, bias=False)
        self.ln_pre = nn.LayerNorm(dim)
        self.layers = nn.ModuleList(_Block(dim) for _ in range(NUM_LAYERS))
        self.pre_mm_projector_norm = nn.LayerNorm(dim)
        self.patch_merger = _PatchMerger(dim, self.spatial_merge_size)
        self.contrastive_pre_norm = nn.LayerNorm(dim)
        self.visual_projection = nn.Linear(dim, projection_dim, bias=False)

    def embed_patches(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.ln_pre(self.patch_conv(pixel_values).flatten(2).transpose(1, 2))

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = self.embed_patches(pixel_values)
        grid = pixel_values.shape[-1] // PATCH_SIZE
        freqs = precompute_freqs_cis_2d(HEAD_DIM, grid, grid, ROPE_THETA, x.device)
        for layer in self.layers:
            x = layer(x, freqs, is_causal=False)
        merged = self.contrastive_pre_norm(self.patch_merger(self.pre_mm_projector_norm(x), grid, grid))
        return F.normalize(self.visual_projection(merged.amax(dim=1)).float(), p=2, dim=-1)


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_model = _Tower()


def _to_pixels(image: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.array(image, dtype=np.float32) / 255.0).permute(2, 0, 1)


def _keep_ratio_processor(images: list[Image.Image], return_tensors: str) -> dict[str, list[torch.Tensor]]:
    """One (3, H, W) tensor per image, as the released keep-ratio processor returns them."""
    return {"pixel_values": [_to_pixels(image) for image in images]}


def _noise_image(width: int, height: int, seed: int) -> Image.Image:
    values = np.random.default_rng(seed).integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    return Image.fromarray(values)


@pytest.fixture
def model() -> _Model:
    torch.manual_seed(0)
    return _Model()


@pytest.fixture
def images() -> list[Image.Image]:
    return [_noise_image(IMAGE_SIZE, IMAGE_SIZE, seed) for seed in (1, 2, 3)]


def _encode(model: _Model, images: list[Image.Image], **kwargs) -> DenseVisionFeatures:
    return encode_images_dense(model, _keep_ratio_processor, images, CPU, image_size=IMAGE_SIZE, **kwargs)


def test_features_carry_exactly_the_documented_fields_and_are_frozen(model, images):
    features = _encode(model, images)
    assert [field.name for field in dataclasses.fields(features)] == [
        "global_embeds",
        "merged_tokens",
        "merged_mean",
        "patch_embeds",
        "layers",
        "grid_hw",
        "merged_grid_hw",
        "final_layer_tokens",
    ]
    with pytest.raises(dataclasses.FrozenInstanceError):
        features.grid_hw = (1, 1)


def test_global_embedding_is_the_towers_own_forward_on_bfloat16_rounded_pixels(model, images):
    pixels = torch.stack([_to_pixels(image) for image in images])
    rounded = pixels.to(torch.bfloat16).to(torch.float32)
    features = _encode(model, images)
    torch.testing.assert_close(features.global_embeds, model.vision_model(rounded), rtol=0, atol=1e-6)
    # The rounding is visible at this tolerance, so the assertion above does pin it.
    assert (features.global_embeds - model.vision_model(pixels)).abs().max() > 1e-5


def test_grids_and_token_shapes_follow_the_patch_and_merge_sizes(model, images):
    features = _encode(model, images)
    assert features.grid_hw == (4, 4)
    assert features.merged_grid_hw == (2, 2)
    assert features.merged_tokens.shape == (3, 4, 8)
    assert features.patch_embeds.shape == (3, 4, 6)
    assert features.global_embeds.shape == (3, 6)
    assert features.merged_mean.shape == (3, 8)


def test_embeddings_are_unit_norm_projections_of_the_merged_tokens(model, images):
    features = _encode(model, images)
    projection = model.vision_model.visual_projection
    ones = torch.ones(3)
    torch.testing.assert_close(features.global_embeds.norm(dim=-1), ones)
    torch.testing.assert_close(features.merged_mean.norm(dim=-1), ones)
    torch.testing.assert_close(features.patch_embeds.norm(dim=-1), torch.ones(3, 4))
    torch.testing.assert_close(
        features.global_embeds, F.normalize(projection(features.merged_tokens.amax(dim=1)), dim=-1)
    )
    torch.testing.assert_close(features.patch_embeds, F.normalize(projection(features.merged_tokens), dim=-1))
    torch.testing.assert_close(features.merged_mean, F.normalize(features.merged_tokens.mean(dim=1), dim=-1))


def test_captured_layers_are_block_outputs_counted_from_one(model, images):
    tower = model.vision_model
    features = _encode(model, images, capture_layers=(1, NUM_LAYERS), return_final_layer_tokens=True)
    assert sorted(features.layers) == [1, NUM_LAYERS]

    rounded = torch.stack([_to_pixels(image) for image in images]).to(torch.bfloat16).to(torch.float32)
    freqs = precompute_freqs_cis_2d(HEAD_DIM, 4, 4, ROPE_THETA, CPU)
    first = tower.layers[0](tower.embed_patches(rounded), freqs, is_causal=False)
    torch.testing.assert_close(features.layers[1], first, rtol=0, atol=1e-6)
    torch.testing.assert_close(
        features.final_layer_tokens, tower.pre_mm_projector_norm(features.layers[NUM_LAYERS]), rtol=0, atol=1e-6
    )


def test_nothing_is_captured_and_no_final_tokens_are_returned_by_default(model, images):
    features = _encode(model, images)
    assert features.layers == {}
    assert features.final_layer_tokens is None


def test_an_off_size_image_is_squared_before_the_processor(model):
    wide = _noise_image(24, 12, seed=4)
    squared = wide.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
    torch.testing.assert_close(_encode(model, [wide]).global_embeds, _encode(model, [squared]).global_embeds)


def test_the_forward_carries_gradients_to_the_patch_embedding(model, images):
    features = _encode(model, images, capture_layers=(2,))
    assert features.layers[2].requires_grad
    (features.global_embeds.sum() + features.patch_embeds.pow(2).sum()).backward()
    assert model.vision_model.patch_conv.weight.grad.abs().sum() > 0


def test_rope_table_comes_from_the_module_of_the_towers_class_with_height_before_width(model):
    table = precompute_rope_freqs_2d(model.vision_model, 2, 3, CPU)
    assert torch.equal(table, precompute_freqs_cis_2d(HEAD_DIM, 2, 3, ROPE_THETA, CPU))
    # The last token of a 2x3 grid sits at row 1, column 2.
    assert torch.equal(table[-1], torch.tensor([1.0, 2.0]) * HEAD_DIM / ROPE_THETA)


def test_square_images_passes_a_matching_image_through_and_resizes_the_rest_bicubically():
    matching = _noise_image(IMAGE_SIZE, IMAGE_SIZE, seed=5)
    tall = _noise_image(10, 30, seed=6)
    squared = square_images([matching, tall], IMAGE_SIZE)
    assert squared[0] is matching
    assert squared[1].size == (IMAGE_SIZE, IMAGE_SIZE)
    assert squared[1].tobytes() == tall.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC).tobytes()
    assert tall.size == (10, 30)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
