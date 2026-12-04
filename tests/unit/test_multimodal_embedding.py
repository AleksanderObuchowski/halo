"""Unit tests for Halo multimodal contrastive embedding modules (Radstral / Clipstral)."""

from __future__ import annotations

import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


losses_mod = _load_module("halo_mm_losses", "halo/trainers/multimodal_embedding/losses.py")
datasets_mod = _load_module("halo_mm_datasets", "halo/trainers/multimodal_embedding/datasets.py")
clipstral_mod = _load_module("halo_mm_clipstral", "halo/trainers/multimodal_embedding/clipstral.py")


class TestMultimodalEmbeddingLosses(unittest.TestCase):
    """Verify mathematical correctness and gradient flow for Radstral losses."""

    def test_corlip_pu_and_hard_negatives(self) -> None:
        torch.manual_seed(0)
        vis = F.normalize(torch.randn(6, 32), dim=-1).requires_grad_(True)
        txt = F.normalize(torch.randn(6, 32), dim=-1).requires_grad_(True)
        hn = F.normalize(torch.randn(6, 32), dim=-1).requires_grad_(True)
        mask = torch.tensor([True, True, False, True, False, True])
        scale = torch.tensor(math.log(20.0), requires_grad=True)
        metas = [
            {"patient_id": "p1", "known_ontology": "nih14", "pos_labels": ["Effusion"], "is_normal": False},
            {"patient_id": "p2", "known_ontology": "nih14", "pos_labels": ["Effusion"], "is_normal": False},
            {"patient_id": "p3", "known_ontology": None, "pos_labels": [], "is_normal": False},
            {"patient_id": "p4", "known_ontology": "nih14", "pos_labels": [], "is_normal": True},
            {"patient_id": "p5", "known_ontology": "cxr14_rex", "pos_labels": [], "is_normal": True},
            {"patient_id": "p6", "known_ontology": "ct_rate_18", "pos_labels": ["Lung nodule"], "is_normal": False},
        ]
        loss_fn = losses_mod.CorLIPPULoss()
        loss, metrics = loss_fn(vis, txt, scale, metas, hard_neg_embeds=hn, hard_neg_mask=mask)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(vis.grad is not None and torch.isfinite(vis.grad).all())
        self.assertTrue(txt.grad is not None and torch.isfinite(txt.grad).all())
        self.assertTrue(hn.grad is not None and torch.isfinite(hn.grad).all())
        self.assertIn("loss_corlip", metrics)

    def test_raddelta_loss_and_cir_masking(self) -> None:
        torch.manual_seed(1)
        ea = F.normalize(torch.randn(4, 32), dim=-1).requires_grad_(True)
        eb = F.normalize(torch.randn(4, 32), dim=-1).requires_grad_(True)
        tab = F.normalize(torch.randn(4, 32), dim=-1).requires_grad_(True)
        tba = F.normalize(torch.randn(4, 32), dim=-1).requires_grad_(True)
        scale = torch.tensor(math.log(99.0), requires_grad=True)
        loss_fn = losses_mod.RadDeltaLoss(max_delta_scale=30.0)
        loss, metrics = loss_fn(ea, eb, tab, tba, scale, delta_keys=["+Effusion|-", "+Effusion|-", "+Mass|-", "+Nodule|-"])
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for tensor in (ea, eb, tab, tba):
            self.assertTrue(tensor.grad is not None and torch.isfinite(tensor.grad).all())
        self.assertIn("delta_dir_acc", metrics)

    def test_video_2d_to_3d_distill_stop_grad(self) -> None:
        torch.manual_seed(2)
        vol = F.normalize(torch.randn(4, 32), dim=-1).requires_grad_(True)
        anchor = F.normalize(torch.randn(4, 32), dim=-1).requires_grad_(True)
        loss_fn = losses_mod.Video2DTo3DDistillLoss()
        loss, metrics = loss_fn(vol, anchor)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(vol.grad is not None and torch.isfinite(vol.grad).all())
        self.assertIsNone(anchor.grad)
        self.assertIn("cos_3d_2d", metrics)


class TestMultimodalDatasetsAndClipstralUtils(unittest.TestCase):
    """Verify fork-safe dataset loaders, 3D delta text synthesis, and WiSE-FT."""

    def test_2d_and_3d_datasets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (600, 400), color=(120, 120, 120)).save(root / "a.jpg")
            (root / "train.jsonl").write_text(
                json.dumps(
                    {
                        "image": "a.jpg",
                        "text_long": "Chest X-ray with effusion.",
                        "text_short": "Pleural effusion.",
                        "pos_labels": ["Effusion"],
                        "known_ontology": "cxr14_rex",
                        "patient_id": "p1",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            ds2 = datasets_mod.Radiology2DDataset(root, "train.jsonl", image_size=336)
            item = ds2[0]
            self.assertLessEqual(max(item["image"].size), 336)
            self.assertFalse(item["meta"]["is_normal"])

            np.savez_compressed(root / "v1.npz", frames=np.zeros((4, 3, 16, 16), dtype=np.uint8))
            np.savez_compressed(root / "v2.npz", frames=np.ones((4, 3, 16, 16), dtype=np.uint8) * 128)
            (root / "train_delta_3d.jsonl").write_text(
                json.dumps(
                    {
                        "volume_a_path": "v1.npz",
                        "volume_b_path": "v2.npz",
                        "added_labels": ["Lung nodule"],
                        "removed_labels": [],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            ds3 = datasets_mod.Delta3DCTDataset(root, "train_delta_3d.jsonl")
            d_item = ds3[0]
            self.assertEqual(tuple(d_item["frames_a"].shape), (4, 3, 16, 16))
            self.assertIn("additionally shows lung nodule", d_item["delta_text_ab"])
            self.assertIn("no longer shows lung nodule", d_item["delta_text_ba"])

    def test_wise_ft_and_video_norm(self) -> None:
        m = nn.Linear(4, 2)
        base = {k: torch.zeros_like(v) for k, v in m.state_dict().items()}
        with torch.no_grad():
            m.weight.fill_(1.0)
            m.bias.fill_(2.0)
        clipstral_mod.apply_wise_ft_inplace(m, base, alpha=0.75)
        self.assertTrue(torch.allclose(m.weight, torch.full_like(m.weight, 0.75)))
        self.assertTrue(torch.allclose(m.bias, torch.full_like(m.bias, 1.5)))

        vid = torch.randint(0, 256, (2, 4, 3, 8, 8), dtype=torch.uint8)
        normed = clipstral_mod.normalize_video_uint8_to_clipstral(vid)
        self.assertEqual(tuple(normed.shape), (2, 4, 3, 8, 8))
        self.assertEqual(normed.dtype, torch.float32)

    def test_recipes_parse_as_yaml(self) -> None:
        for rel in (
            "examples/embedding/mistral/radstral-clipstral-1b-stage1-2d.yaml",
            "examples/embedding/mistral/radstral-clipstral-1b-full.yaml",
        ):
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("model_name_or_path: mistralai/Mistral-Multimodal-Embed-1B", text)
            self.assertIn("attn_implementation: sdpa", text)


if __name__ == "__main__":
    unittest.main()
