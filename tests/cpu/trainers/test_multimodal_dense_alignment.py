"""Unit tests for the dense alignment stage: config validation, optimizer grouping and the anchor cache."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from halo.configs.multimodal_alignment import DenseAlignmentConfig
from halo.configs.parser import HaloArgumentParser
from halo.trainers.multimodal_embedding.dense_alignment import (
    HELPER_WEIGHT_DECAY,
    build_dense_alignment_optimizer,
)
from halo.trainers.multimodal_embedding.dense_objectives import BaseAnchorCache


def _config(**overrides: object) -> DenseAlignmentConfig:
    values: dict[str, object] = {"output_dir": "out", "data_root": "data", "max_steps": 10, "report_to": "none"}
    values.update(overrides)
    return DenseAlignmentConfig(**values)


class _TinyClipstral(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_model = nn.ModuleDict({"block": nn.Linear(4, 4), "visual_projection": nn.Linear(4, 2, bias=False)})
        self.text_model = nn.ModuleDict({"block": nn.Linear(4, 4)})
        self.text_projection = nn.Linear(4, 2, bias=False)
        self.temporal_encoder = nn.Linear(4, 4)
        self.logit_scale = nn.Parameter(torch.tensor(1.0))


class DenseAlignmentConfigTest(unittest.TestCase):
    def test_auxiliary_objectives_are_off_by_default(self) -> None:
        cfg = _config()
        self.assertEqual(cfg.corlip_weight, 1.0)
        for name in (
            "siglip_weight",
            "proto_weight",
            "base_anchor_weight",
            "anti_sink_weight",
            "sinder_weight",
            "self_distill_weight",
            "teacher_distill_weight",
            "gram_anchor_weight",
            "captioning_weight",
            "coordinate_head_weight",
            "resolution_consistency_weight",
            "grounding_weight",
            "counterfactual_weight",
            "slice_replay_weight",
            "delta_weight",
        ):
            self.assertEqual(getattr(cfg, name), 0.0, name)

    def test_data_root_is_required(self) -> None:
        with self.assertRaisesRegex(ValueError, "data_root"):
            _config(data_root="")

    def test_epoch_mode_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_steps"):
            _config(max_steps=-1)

    def test_warmup_steps_cli_override_stays_a_step_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            recipe = Path(tmp) / "recipe.yaml"
            recipe.write_text("output_dir: out\ndata_root: data\nmax_steps: 10\nreport_to: none\n")
            parser = HaloArgumentParser((DenseAlignmentConfig,))
            (cfg,) = parser.parse_dict(parser.load_values([str(recipe), "--warmup_steps=3"]))
        self.assertIs(type(cfg.warmup_steps), int)
        self.assertEqual(cfg.warmup_steps, 3)

    def test_fractional_warmup_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "warmup_steps"):
            _config(warmup_steps=0.1)

    def test_contrastive_weight_must_be_positive(self) -> None:
        with self.assertRaisesRegex(ValueError, "corlip_weight"):
            _config(corlip_weight=0.0)

    def test_negative_weight_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "grounding_weight"):
            _config(grounding_weight=-0.1)

    def test_blank_image_captioning_needs_the_captioning_objective(self) -> None:
        with self.assertRaisesRegex(ValueError, "captioning_weight"):
            _config(blank_image_every=2)

    def test_dense_slice_replay_needs_slice_replay(self) -> None:
        with self.assertRaisesRegex(ValueError, "slice_replay_weight"):
            _config(dense_on_slice_replay=True)

    def test_ema_starts_halfway_by_default(self) -> None:
        self.assertEqual(_config(max_steps=1200).ema_start_step, 600)
        self.assertEqual(_config(max_steps=1).ema_start_step, 1)

    def test_resolve_joins_relative_paths_and_keeps_absolute_ones(self) -> None:
        cfg = _config(data_root="/data/radstral")
        self.assertEqual(cfg.resolve("manifests/train_3d.jsonl"), Path("/data/radstral/manifests/train_3d.jsonl"))
        self.assertEqual(cfg.resolve("/elsewhere/train.jsonl"), Path("/elsewhere/train.jsonl"))

    def test_resolve_is_absolute_for_a_relative_data_root(self) -> None:
        resolved = _config(data_root="data/radstral").resolve("manifests/train_3d.jsonl")
        self.assertEqual(resolved, Path.cwd() / "data/radstral/manifests/train_3d.jsonl")


class DenseAlignmentOptimizerTest(unittest.TestCase):
    def test_groups_split_towers_heads_and_helpers_and_freeze_the_temporal_encoder(self) -> None:
        model = _TinyClipstral()
        helper = nn.Linear(2, 2)
        optimizer, backbone, helpers = build_dense_alignment_optimizer(
            model, [helper], vision_lr=1e-5, text_lr=2e-5, head_lr=3e-5, helper_lr=4e-5, weight_decay=0.02
        )

        self.assertFalse(any(param.requires_grad for param in model.temporal_encoder.parameters()))
        vision, text, heads, helper_group = optimizer.param_groups
        self.assertEqual(
            [vision["base_lr"], text["base_lr"], heads["base_lr"], helper_group["base_lr"]], [1e-5, 2e-5, 3e-5, 4e-5]
        )
        self.assertEqual([vision["weight_decay"], text["weight_decay"], heads["weight_decay"]], [0.02, 0.02, 0.0])
        self.assertEqual(helper_group["weight_decay"], HELPER_WEIGHT_DECAY)

        head_ids = {id(param) for param in heads["params"]}
        self.assertEqual(
            head_ids,
            {
                id(model.vision_model["visual_projection"].weight),
                id(model.text_projection.weight),
                id(model.logit_scale),
            },
        )
        self.assertEqual({id(p) for p in vision["params"]}, {id(p) for p in model.vision_model["block"].parameters()})
        self.assertEqual({id(p) for p in text["params"]}, {id(p) for p in model.text_model.parameters()})
        self.assertEqual({id(p) for p in helpers}, {id(p) for p in helper.parameters()})
        self.assertEqual(len(backbone), len(vision["params"]) + len(text["params"]) + len(heads["params"]))

    def test_no_helper_group_without_helper_modules(self) -> None:
        optimizer, _, helpers = build_dense_alignment_optimizer(
            _TinyClipstral(), [], vision_lr=1e-5, text_lr=1e-5, head_lr=1e-5, helper_lr=1e-5, weight_decay=0.0
        )
        self.assertEqual(len(optimizer.param_groups), 3)
        self.assertEqual(helpers, [])


class BaseAnchorCacheTest(unittest.TestCase):
    def test_lookup_fills_matched_rows_and_masks_the_rest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "anchor.npz"
            np.savez(
                path,
                row_ids=np.array(["a", "b"]),
                img_embs=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float16),
                txt_embs=np.array([[0.5, 0.5], [0.25, 0.75]], dtype=np.float16),
            )
            cache = BaseAnchorCache(path)
        like = torch.zeros(3, 2)
        image_targets, text_targets, mask = cache.lookup([{"row_id": "b"}, {"row_id": "missing"}, {}], like, like)
        self.assertEqual(mask.tolist(), [True, False, False])
        self.assertEqual(image_targets.tolist(), [[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
        self.assertEqual(text_targets[0].tolist(), [0.25, 0.75])

    def test_missing_cache_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            BaseAnchorCache(Path("/nonexistent/anchor.npz"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
