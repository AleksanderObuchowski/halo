"""Unit tests for Halo multimodal contrastive embedding modules (Radstral / Clipstral)."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import socket
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from halo.configs.multimodal_embedding import MultimodalEmbeddingConfig

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


losses_mod = _load_module("halo_mm_losses", "halo/trainers/multimodal_embedding/losses.py")
datasets_mod = _load_module("halo_mm_datasets", "halo/trainers/multimodal_embedding/datasets.py")
clipstral_mod = _load_module("halo_mm_clipstral", "halo/trainers/multimodal_embedding/clipstral.py")
gradcache_mod = _load_module("halo_mm_gradcache", "halo/trainers/multimodal_embedding/gradcache.py")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _two_rank_worker(rank: int, world_size: int, port: int, out_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(123)
        full_x = torch.randn(4, 8)
        full_y = torch.randn(4, 8)

        w_vis = nn.Linear(8, 6, bias=False)
        w_txt = nn.Linear(8, 6, bias=False)
        unused = nn.Linear(4, 4, bias=False)
        scale = nn.Parameter(torch.tensor(math.log(14.0)))
        model = nn.ModuleDict({"vis": w_vis, "txt": w_txt, "unused": unused})
        model.register_parameter("scale", scale)

        local_x = full_x[rank * 2 : (rank + 1) * 2]
        local_y = full_y[rank * 2 : (rank + 1) * 2]
        ve = F.normalize(w_vis(local_x), dim=-1)
        te = F.normalize(w_txt(local_y), dim=-1)

        ve_all = clipstral_mod.all_gather_with_grad(ve)
        te_all = clipstral_mod.all_gather_with_grad(te)
        loss, _ = losses_mod.VanillaInfoNCELoss()(ve_all, te_all, scale)
        loss.backward()
        clipstral_mod.sync_gradients(model)

        if rank == 0:
            torch.save(
                {
                    "vis_grad": w_vis.weight.grad.detach().cpu(),
                    "txt_grad": w_txt.weight.grad.detach().cpu(),
                    "scale_grad": scale.grad.detach().cpu(),
                    "unused_is_none": unused.weight.grad is None,
                },
                Path(out_dir) / "ddp_grads.pt",
            )
    finally:
        dist.destroy_process_group()


def _two_rank_gradcache_worker(
    rank: int, world_size: int, port: int, out_dir: str, all_false_and_proto: bool = False
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(456)
        full_x = torch.randn(8, 10)
        full_y = torch.randn(8, 10)
        full_h = torch.randn(8, 10)
        proto_in = torch.randn(28, 10) if all_false_and_proto else None

        w_vis = nn.Linear(10, 8, bias=False)
        w_txt = nn.Linear(10, 8, bias=False)
        scale = nn.Parameter(torch.tensor(math.log(16.0)))
        model = nn.ModuleDict({"vis": w_vis, "txt": w_txt})
        model.register_parameter("scale", scale)

        local_x = [full_x[i] for i in range(rank * 4, (rank + 1) * 4)]
        local_y = [full_y[i] for i in range(rank * 4, (rank + 1) * 4)]
        local_h = [full_h[i] for i in range(rank * 4, (rank + 1) * 4)]
        all_metas = [
            {
                "patient_id": f"p{i}",
                "known_ontology": "nih14",
                "pos_labels": ["Effusion"] if i % 2 == 0 else [],
                "neg_labels": [],
                "is_normal": i % 2 == 1,
            }
            for i in range(8)
        ]
        local_metas = all_metas[rank * 4 : (rank + 1) * 4]
        local_hn_mask = (
            torch.zeros(4, dtype=torch.bool)
            if all_false_and_proto
            else torch.tensor([True, False, True, True], dtype=torch.bool)
        )
        loss_corlip = losses_mod.CorLIPPULoss()
        loss_proto = losses_mod.PathologyPrototypeLoss()

        def _enc_v(items):
            return F.normalize(w_vis(torch.stack(list(items), dim=0)), dim=-1)

        def _enc_t(items):
            return F.normalize(w_txt(torch.stack(list(items), dim=0)), dim=-1)

        def _enc_th(t_items, h_items):
            both = F.normalize(w_txt(torch.stack(list(t_items) + list(h_items), dim=0)), dim=-1)
            return both.chunk(2, dim=0)

        def _loss_fn(v_loc, t_loc, h_loc):
            v_all = clipstral_mod.all_gather_with_grad(v_loc)
            t_all = clipstral_mod.all_gather_with_grad(t_loc)
            h_all = clipstral_mod.all_gather_with_grad(h_loc)
            hm_all = clipstral_mod.all_gather_with_grad(local_hn_mask.long()).bool()
            m_all = clipstral_mod.all_gather_objects_flat(local_metas)
            total, metrics = loss_corlip(v_all, t_all, scale, m_all, hard_neg_embeds=h_all, hard_neg_mask=hm_all)
            if all_false_and_proto and proto_in is not None:
                p_all = F.normalize(w_txt(proto_in), dim=-1)
                p_pos, p_neg = p_all.chunk(2, dim=0)
                l_p, m_p = loss_proto(v_all, p_pos, p_neg, scale, m_all, ontology="nih14")
                total = total + 0.25 * l_p
                metrics.update(m_p)
            return total, metrics

        gradcache_mod.grad_cache_contrastive_step(
            vis_items=local_x,
            txt_items=local_y,
            hn_items=local_h,
            encode_vis=_enc_v,
            encode_txt=_enc_t,
            encode_txt_pair=_enc_th,
            loss_fn=_loss_fn,
            chunk_size=2,
            device=torch.device("cpu"),
            loss_scale=1.0,
        )
        clipstral_mod.sync_gradients(model)

        if rank == 0:
            torch.save(
                {
                    "vis_grad": w_vis.weight.grad.detach().cpu(),
                    "txt_grad": w_txt.weight.grad.detach().cpu(),
                    "scale_grad": scale.grad.detach().cpu(),
                },
                Path(out_dir) / "ddp_gc_grads.pt",
            )
    finally:
        dist.destroy_process_group()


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
        soft_p, neg_w = losses_mod.build_corlip_pu_targets(metas, device=vis.device)
        self.assertEqual(neg_w[2, 5].item(), 1.0)
        loss_fn = losses_mod.CorLIPPULoss()
        loss, metrics = loss_fn(vis, txt, scale, metas, hard_neg_embeds=hn, hard_neg_mask=mask)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(vis.grad is not None and torch.isfinite(vis.grad).all())
        self.assertTrue(txt.grad is not None and torch.isfinite(txt.grad).all())
        self.assertTrue(hn.grad is not None and torch.isfinite(hn.grad).all())
        self.assertIn("loss_corlip", metrics)
        self.assertTrue(torch.allclose(soft_p.sum(dim=-1), torch.ones(6)))

    def test_raddelta_loss_and_cir_masking(self) -> None:
        torch.manual_seed(1)
        ea = F.normalize(torch.randn(4, 32), dim=-1).requires_grad_(True)
        eb = F.normalize(torch.randn(4, 32), dim=-1).requires_grad_(True)
        tab = F.normalize(torch.randn(4, 32), dim=-1).requires_grad_(True)
        tba = F.normalize(torch.randn(4, 32), dim=-1).requires_grad_(True)
        scale = torch.tensor(math.log(99.0), requires_grad=True)
        loss_fn = losses_mod.RadDeltaLoss(max_delta_scale=30.0)
        loss, metrics = loss_fn(
            ea, eb, tab, tba, scale, delta_keys=["+Effusion|-", "+Effusion|-", "+Mass|-", "+Nodule|-"]
        )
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

    def test_vectorized_corlip_matches_reference_rules(self) -> None:
        metas = [
            {"patient_id": "p1", "known_ontology": "nih14", "pos_labels": ["Effusion", "Mass"], "is_normal": False},
            {"patient_id": "p1", "known_ontology": "nih14", "pos_labels": ["Effusion", "Mass"], "is_normal": False},
            {"patient_id": "p1", "known_ontology": "nih14", "pos_labels": ["Nodule"], "is_normal": False},
            {"patient_id": "p2", "known_ontology": "cxr14_rex", "pos_labels": ["Effusion"], "is_normal": False},
            {"patient_id": "p3", "known_ontology": "nih14", "pos_labels": [], "is_normal": True},
            {"patient_id": "p4", "known_ontology": "cxr14_rex", "pos_labels": [], "is_normal": True},
            {"patient_id": "p5", "known_ontology": "natural_replay", "pos_labels": [], "is_normal": False},
            {"patient_id": "p6", "known_ontology": "natural_replay", "pos_labels": [], "is_normal": False},
        ]
        soft_p, neg_w = losses_mod.build_corlip_pu_targets(metas, device=torch.device("cpu"))
        self.assertTrue(torch.allclose(soft_p.sum(dim=-1), torch.ones(len(metas))))
        # Same patient with identical vs different labels
        self.assertGreater(soft_p[0, 1].item(), 0.0)
        self.assertEqual(soft_p[0, 2].item(), 0.0)
        self.assertAlmostEqual(neg_w[0, 2].item(), 0.25, places=5)
        # Normal CXR pair across nih14 & cxr14_rex
        self.assertGreater(soft_p[4, 5].item(), 0.0)
        self.assertAlmostEqual(neg_w[4, 5].item(), 0.15, places=5)
        # Natural-image replay stays pure InfoNCE (zero cross-compatibility, unit negative weight)
        self.assertEqual(soft_p[6, 7].item(), 0.0)
        self.assertEqual(neg_w[6, 7].item(), 1.0)

    def test_pathology_prototype_loss_pu_masking_and_3d(self) -> None:
        torch.manual_seed(7)
        vis = F.normalize(torch.randn(4, 16), dim=-1).requires_grad_(True)
        p_pos = F.normalize(torch.randn(14, 16), dim=-1).requires_grad_(True)
        p_neg = F.normalize(torch.randn(14, 16), dim=-1).requires_grad_(True)
        scale = torch.tensor(math.log(25.0), requires_grad=True)
        metas = [
            {"known_ontology": "nih14", "pos_labels": ["Fibrosis"], "neg_labels": [], "is_normal": False},
            {
                "known_ontology": "cxr14_rex",
                "pos_labels": ["Effusion"],
                "neg_labels": ["Pneumothorax"],
                "is_normal": False,
            },
            {"known_ontology": "rocov2", "pos_labels": [], "neg_labels": [], "is_normal": False},
            {"known_ontology": "natural_replay", "pos_labels": [], "neg_labels": [], "is_normal": False},
        ]
        loss_fn = losses_mod.PathologyPrototypeLoss()
        loss, metrics = loss_fn(vis, p_pos, p_neg, scale, metas, ontology="nih14")
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        # Non-CXR rows (rocov2, natural_replay) must receive zero prototype gradient.
        self.assertTrue(torch.allclose(vis.grad[2], torch.zeros(16)))
        self.assertTrue(torch.allclose(vis.grad[3], torch.zeros(16)))
        self.assertGreater(vis.grad[0].abs().sum().item(), 0.0)
        self.assertGreater(vis.grad[1].abs().sum().item(), 0.0)
        self.assertIn("loss_proto_2d", metrics)

        # 3D CT-RATE 18-class prototype loss + prompt sampling
        pos_p, neg_p = losses_mod.sample_prototype_prompts("ct_rate_18")
        self.assertEqual(len(pos_p), 18)
        self.assertEqual(len(neg_p), 18)
        vis3 = F.normalize(torch.randn(2, 16), dim=-1).requires_grad_(True)
        p3_pos = F.normalize(torch.randn(18, 16), dim=-1).requires_grad_(True)
        p3_neg = F.normalize(torch.randn(18, 16), dim=-1).requires_grad_(True)
        metas3 = [
            {
                "known_ontology": "ct_rate_18",
                "pos_labels": ["Lung nodule"],
                "neg_labels": ["Pleural effusion"],
                "is_normal": False,
            },
            {"known_ontology": "totalseg_mri", "pos_labels": [], "neg_labels": [], "is_normal": False},
        ]
        loss3, metrics3 = loss_fn(vis3, p3_pos, p3_neg, scale.detach(), metas3, ontology="ct_rate_18")
        loss3.backward()
        self.assertGreater(vis3.grad[0].abs().sum().item(), 0.0)
        self.assertTrue(torch.allclose(vis3.grad[1], torch.zeros(16)))
        self.assertIn("loss_proto_3d", metrics3)

    def test_gradcache_single_process_matches_full_batch_with_dropout(self) -> None:
        torch.manual_seed(99)
        xs = torch.randn(6, 10)
        ys = torch.randn(6, 10)
        hs = torch.randn(6, 10)
        hn_mask = torch.tensor([True, True, False, True, False, True])
        metas = [
            {
                "patient_id": f"p{i}",
                "known_ontology": "nih14",
                "pos_labels": ["Mass"] if i % 2 == 0 else [],
                "neg_labels": [],
                "is_normal": i % 2 == 1,
            }
            for i in range(6)
        ]

        vis_a = nn.Sequential(nn.Linear(10, 12), nn.Dropout(p=0.2), nn.Linear(12, 8))
        txt_a = nn.Sequential(nn.Linear(10, 12), nn.Dropout(p=0.2), nn.Linear(12, 8))
        scale_a = nn.Parameter(torch.tensor(math.log(18.0)))

        vis_b = nn.Sequential(nn.Linear(10, 12), nn.Dropout(p=0.2), nn.Linear(12, 8))
        txt_b = nn.Sequential(nn.Linear(10, 12), nn.Dropout(p=0.2), nn.Linear(12, 8))
        scale_b = nn.Parameter(scale_a.detach().clone())
        vis_b.load_state_dict(vis_a.state_dict())
        txt_b.load_state_dict(txt_a.state_dict())
        vis_a.train()
        txt_a.train()
        vis_b.train()
        txt_b.train()

        loss_corlip = losses_mod.CorLIPPULoss()

        # Reference single-pass using identical chunked RNG sequence so dropout masks match identically
        torch.manual_seed(2026)
        v_chunks = [F.normalize(vis_a(xs[i : i + 2]), dim=-1) for i in range(0, 6, 2)]
        t_chunks, h_chunks = [], []
        for i in range(0, 6, 2):
            both = F.normalize(txt_a(torch.cat([ys[i : i + 2], hs[i : i + 2]], dim=0)), dim=-1)
            t_c, h_c = both.chunk(2, dim=0)
            t_chunks.append(t_c)
            h_chunks.append(h_c)
        loss_ref, _ = loss_corlip(
            torch.cat(v_chunks, dim=0),
            torch.cat(t_chunks, dim=0),
            scale_a,
            metas,
            hard_neg_embeds=torch.cat(h_chunks, dim=0),
            hard_neg_mask=hn_mask,
        )
        loss_ref.backward()

        torch.manual_seed(2026)
        gc_loss, _ = gradcache_mod.grad_cache_contrastive_step(
            vis_items=[xs[i] for i in range(6)],
            txt_items=[ys[i] for i in range(6)],
            hn_items=[hs[i] for i in range(6)],
            encode_vis=lambda items: F.normalize(vis_b(torch.stack(list(items), dim=0)), dim=-1),
            encode_txt=lambda items: F.normalize(txt_b(torch.stack(list(items), dim=0)), dim=-1),
            encode_txt_pair=lambda ts, hs_c: F.normalize(
                txt_b(torch.stack(list(ts) + list(hs_c), dim=0)), dim=-1
            ).chunk(2, dim=0),
            loss_fn=lambda v, t, h: loss_corlip(v, t, scale_b, metas, hard_neg_embeds=h, hard_neg_mask=hn_mask),
            chunk_size=2,
            device=torch.device("cpu"),
            loss_scale=1.0,
        )
        self.assertAlmostEqual(gc_loss, loss_ref.item(), places=5)
        for p_a, p_b in zip(vis_a.parameters(), vis_b.parameters(), strict=True):
            self.assertTrue(torch.allclose(p_a.grad, p_b.grad, atol=1e-5))
        for p_a, p_b in zip(txt_a.parameters(), txt_b.parameters(), strict=True):
            self.assertTrue(torch.allclose(p_a.grad, p_b.grad, atol=1e-5))
        self.assertTrue(torch.allclose(scale_a.grad, scale_b.grad, atol=1e-5))


class TestMultimodalDatasetsAndClipstralUtils(unittest.TestCase):
    """Verify fork-safe dataset loaders, 2-rank DDP gradient equivalence, and WiSE-FT."""

    def test_two_rank_all_gather_matches_single_process_gradient(self) -> None:
        torch.manual_seed(123)
        full_x = torch.randn(4, 8)
        full_y = torch.randn(4, 8)
        w_vis = nn.Linear(8, 6, bias=False)
        w_txt = nn.Linear(8, 6, bias=False)
        _unused = nn.Linear(4, 4, bias=False)
        scale = nn.Parameter(torch.tensor(math.log(14.0)))
        ve = F.normalize(w_vis(full_x), dim=-1)
        te = F.normalize(w_txt(full_y), dim=-1)
        loss, _ = losses_mod.VanillaInfoNCELoss()(ve, te, scale)
        loss.backward()

        port = _find_free_port()
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(_two_rank_worker, args=(2, port, tmp), nprocs=2, join=True)
            ddp = torch.load(Path(tmp) / "ddp_grads.pt", weights_only=True)

        self.assertTrue(ddp["unused_is_none"])
        # Because each rank runs the full-batch InfoNCE loss and sync_gradients averages across ranks,
        # the per-rank gradient from all_gather_with_grad sums to the exact single-process gradient.
        self.assertTrue(torch.allclose(ddp["vis_grad"], w_vis.weight.grad, atol=1e-5))
        self.assertTrue(torch.allclose(ddp["txt_grad"], w_txt.weight.grad, atol=1e-5))
        self.assertTrue(torch.allclose(ddp["scale_grad"], scale.grad, atol=1e-5))

    def test_two_rank_gradcache_matches_single_process_gradient(self) -> None:
        torch.manual_seed(456)
        full_x = torch.randn(8, 10)
        full_y = torch.randn(8, 10)
        full_h = torch.randn(8, 10)
        w_vis = nn.Linear(10, 8, bias=False)
        w_txt = nn.Linear(10, 8, bias=False)
        scale = nn.Parameter(torch.tensor(math.log(16.0)))
        all_metas = [
            {
                "patient_id": f"p{i}",
                "known_ontology": "nih14",
                "pos_labels": ["Effusion"] if i % 2 == 0 else [],
                "neg_labels": [],
                "is_normal": i % 2 == 1,
            }
            for i in range(8)
        ]
        all_hn_mask = torch.tensor([True, False, True, True, True, False, True, True], dtype=torch.bool)
        ve = F.normalize(w_vis(full_x), dim=-1)
        te = F.normalize(w_txt(full_y), dim=-1)
        he = F.normalize(w_txt(full_h), dim=-1)
        loss, _ = losses_mod.CorLIPPULoss()(ve, te, scale, all_metas, hard_neg_embeds=he, hard_neg_mask=all_hn_mask)
        loss.backward()

        port = _find_free_port()
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(_two_rank_gradcache_worker, args=(2, port, tmp), nprocs=2, join=True)
            ddp = torch.load(Path(tmp) / "ddp_gc_grads.pt", weights_only=True)

        self.assertTrue(torch.allclose(ddp["vis_grad"], w_vis.weight.grad, atol=1e-5))
        self.assertTrue(torch.allclose(ddp["txt_grad"], w_txt.weight.grad, atol=1e-5))
        self.assertTrue(torch.allclose(ddp["scale_grad"], scale.grad, atol=1e-5))

    def test_two_rank_gradcache_all_false_hn_with_prototype_loss(self) -> None:
        torch.manual_seed(456)
        full_x = torch.randn(8, 10)
        full_y = torch.randn(8, 10)
        full_h = torch.randn(8, 10)
        proto_in = torch.randn(28, 10)
        w_vis = nn.Linear(10, 8, bias=False)
        w_txt = nn.Linear(10, 8, bias=False)
        scale = nn.Parameter(torch.tensor(math.log(16.0)))
        all_metas = [
            {
                "patient_id": f"p{i}",
                "known_ontology": "nih14",
                "pos_labels": ["Effusion"] if i % 2 == 0 else [],
                "neg_labels": [],
                "is_normal": i % 2 == 1,
            }
            for i in range(8)
        ]
        all_hn_mask = torch.zeros(8, dtype=torch.bool)
        ve = F.normalize(w_vis(full_x), dim=-1)
        te = F.normalize(w_txt(full_y), dim=-1)
        he = F.normalize(w_txt(full_h), dim=-1)
        p_all = F.normalize(w_txt(proto_in), dim=-1)
        p_pos, p_neg = p_all.chunk(2, dim=0)
        l_c, _ = losses_mod.CorLIPPULoss()(ve, te, scale, all_metas, hard_neg_embeds=he, hard_neg_mask=all_hn_mask)
        l_p, _ = losses_mod.PathologyPrototypeLoss()(ve, p_pos, p_neg, scale, all_metas, ontology="nih14")
        (l_c + 0.25 * l_p).backward()

        port = _find_free_port()
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(_two_rank_gradcache_worker, args=(2, port, tmp, True), nprocs=2, join=True)
            ddp = torch.load(Path(tmp) / "ddp_gc_grads.pt", weights_only=True)

        self.assertTrue(torch.allclose(ddp["vis_grad"], w_vis.weight.grad, atol=1e-5))
        self.assertTrue(torch.allclose(ddp["txt_grad"], w_txt.weight.grad, atol=1e-5))
        self.assertTrue(torch.allclose(ddp["scale_grad"], scale.grad, atol=1e-5))

    def test_vectorized_corlip_targets_match_reference_loop(self) -> None:
        metas = [
            {"patient_id": "p1", "known_ontology": "nih14", "pos_labels": ["Effusion"], "is_normal": False},
            {"patient_id": "p1", "known_ontology": "nih14", "pos_labels": ["Effusion"], "is_normal": False},
            {"patient_id": "p1", "known_ontology": "nih14", "pos_labels": ["Edema"], "is_normal": False},
            {"patient_id": "p2", "known_ontology": "cxr14_rex", "pos_labels": [], "is_normal": True},
            {"patient_id": "p3", "known_ontology": "nih14", "pos_labels": [], "is_normal": True},
            {
                "patient_id": "p4",
                "known_ontology": "cxr14_rex",
                "pos_labels": ["Effusion", "Edema"],
                "is_normal": False,
            },
            {"patient_id": "p5", "known_ontology": "ct_rate_18", "pos_labels": ["Effusion"], "is_normal": False},
            {"patient_id": None, "known_ontology": None, "pos_labels": [], "is_normal": False},
        ]
        soft_vec, neg_vec = losses_mod.build_corlip_pu_targets(
            metas, torch.device("cpu"), pu_unknown_weight=0.25, normal_compat=0.35
        )
        bsz = len(metas)
        compat_ref = torch.eye(bsz, dtype=torch.float32)
        neg_ref = torch.ones((bsz, bsz), dtype=torch.float32)
        cxr_onts = frozenset({"nih14", "cxr14_rex"})
        for i in range(bsz):
            for j in range(bsz):
                if i == j:
                    continue
                mi, mj = metas[i], metas[j]
                pi, pj = mi.get("patient_id"), mj.get("patient_id")
                oi, oj = mi.get("known_ontology"), mj.get("known_ontology")
                si, sj = set(mi.get("pos_labels") or []), set(mj.get("pos_labels") or [])
                ni, nj = bool(mi.get("is_normal")), bool(mj.get("is_normal"))
                if pi and pi == pj:
                    compat_ref[i, j] = 0.5 if si == sj else 0.0
                    neg_ref[i, j] = 0.25
                    continue
                same_ont = (oi is not None and oj is not None) and (oi == oj or (oi in cxr_onts and oj in cxr_onts))
                inter = len(si & sj)
                union = len(si | sj)
                if same_ont:
                    if ni and nj:
                        compat_ref[i, j] = 0.35
                        neg_ref[i, j] = 0.15
                    elif si and sj and inter > 0:
                        jacc = inter / max(1, union)
                        compat_ref[i, j] = 0.85 * jacc
                        neg_ref[i, j] = max(0.15, 1.0 - jacc)
                    elif si and sj and inter == 0 and oi in cxr_onts:
                        neg_ref[i, j] = 1.0 - 0.25 * 0.5
                elif si and sj and inter > 0:
                    jacc = inter / max(1, union)
                    compat_ref[i, j] = 0.5 * jacc
                    neg_ref[i, j] = max(0.3, 1.0 - 0.7 * jacc)
        soft_ref = compat_ref / compat_ref.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        self.assertTrue(torch.allclose(soft_vec, soft_ref, atol=1e-6))
        self.assertTrue(torch.allclose(neg_vec, neg_ref, atol=1e-6))

    def test_prototype_loss_rexgradient_empty_pos_uses_only_explicit_negatives(self) -> None:
        torch.manual_seed(0)
        vis = F.normalize(torch.randn(2, 16), dim=-1)
        p_pos = F.normalize(torch.randn(14, 16), dim=-1)
        p_neg = F.normalize(torch.randn(14, 16), dim=-1)
        scale = torch.tensor(math.log(15.0))
        loss_fn = losses_mod.PathologyPrototypeLoss()

        # ReXGradient row with NO positives and only 2 explicit negatives must ONLY activate those 2 entries (not 14!).
        metas_partial = [
            {"known_ontology": "cxr14_rex", "pos_labels": [], "neg_labels": ["Effusion", "Pneumothorax"]},
            {"known_ontology": "cxr14_rex", "pos_labels": [], "neg_labels": []},
        ]
        _, metrics_partial = loss_fn(vis, p_pos, p_neg, scale, metas_partial, ontology="nih14")
        self.assertAlmostEqual(metrics_partial["proto_2d_active"], 2.0 / 28.0, places=6)

        # When explicit_normal=True is set, all 14 entries of that row are active negatives (14/28 = 0.5).
        metas_explicit = [
            {
                "known_ontology": "cxr14_rex",
                "pos_labels": [],
                "neg_labels": [],
                "explicit_normal": True,
            },
            {"known_ontology": "cxr14_rex", "pos_labels": [], "neg_labels": []},
        ]
        _, metrics_explicit = loss_fn(vis, p_pos, p_neg, scale, metas_explicit, ontology="nih14")
        self.assertAlmostEqual(metrics_explicit["proto_2d_active"], 14.0 / 28.0, places=6)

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
                        "neg_labels": ["Pneumothorax"],
                        "known_ontology": "cxr14_rex",
                        "patient_id": "p1",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            ds2 = datasets_mod.Radiology2DDataset(root, "train.jsonl", image_size=336, augment=True)
            item = ds2[0]
            self.assertLessEqual(max(item["image"].size), 336)
            self.assertFalse(item["meta"]["is_normal"])
            self.assertFalse(item["meta"]["explicit_normal"])
            self.assertEqual(item["meta"]["neg_labels"], ["Pneumothorax"])

            # Verify z-jitter from 24->16 produces 16 unique strictly increasing slices (zero repeats).
            vol_unique = np.arange(24, dtype=np.uint8).reshape(24, 1, 1, 1) * np.ones((1, 3, 8, 8), dtype=np.uint8)
            for _ in range(50):
                sampled = datasets_mod.resample_video_frames(vol_unique, 16, jitter=True)
                slice_ids = sampled[:, 0, 0, 0].tolist()
                self.assertEqual(len(set(slice_ids)), 16)
                self.assertEqual(slice_ids, sorted(slice_ids))

            np.savez_compressed(root / "v1.npz", frames=np.zeros((24, 3, 32, 32), dtype=np.uint8))
            np.savez_compressed(root / "v2.npz", frames=np.ones((24, 3, 32, 32), dtype=np.uint8) * 128)
            (root / "train_3d.jsonl").write_text(
                json.dumps(
                    {
                        "volume_path": "v1.npz",
                        "text_long": "Full chest CT report.",
                        "text_short": "Normal CT.",
                        "region_reports": {
                            "lung": "Lungs: clear bilateral lung fields.",
                            "pleura": "Pleura: no pleural effusion.",
                        },
                        "pos_labels": ["Lung nodule"],
                        "neg_labels": ["Pleural effusion"],
                        "known_ontology": "ct_rate_18",
                        "hard_neg_text": "Chest CT showing lung nodule.",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            ds3_reg = datasets_mod.Radiology3DCTDataset(
                root, "train_3d.jsonl", num_frames=16, augment=True, region_text_prob=1.0
            )
            r_item = ds3_reg[0]
            self.assertEqual(tuple(r_item["frames"].shape), (16, 3, 32, 32))
            self.assertIsNone(r_item["hard_neg_text"])
            self.assertTrue("Lungs:" in r_item["text"] or "Pleura:" in r_item["text"])
            # Region text must NOT inherit whole-scan ontology or soft-target labels!
            self.assertTrue(r_item["meta"]["is_region_text"])
            self.assertIsNone(r_item["meta"]["known_ontology"])
            self.assertEqual(r_item["meta"]["pos_labels"], [])
            self.assertFalse(r_item["meta"]["is_normal"])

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
            ds3 = datasets_mod.Delta3DCTDataset(root, "train_delta_3d.jsonl", num_frames=16, augment=True)
            d_item = ds3[0]
            self.assertEqual(tuple(d_item["frames_a"].shape), (16, 3, 32, 32))
            self.assertEqual(d_item["id_a"], "v1.npz")
            self.assertEqual(d_item["id_b"], "v2.npz")
            self.assertIn("additionally shows lung nodule", d_item["delta_text_ab"])
            self.assertIn("no longer shows lung nodule", d_item["delta_text_ba"])

    def test_weighted_sampler_balances_rare_classes_replay_and_zero_batch_duplicates(self) -> None:
        rows = (
            [{"source": "nih14", "known_ontology": "nih14", "pos_labels": ["Effusion"]}] * 20
            + [{"source": "nih14", "known_ontology": "nih14", "pos_labels": ["Fibrosis"]}] * 2
            + [{"source": "rocov2", "known_ontology": None, "pos_labels": []}] * 10
            + [{"source": "coco_replay", "known_ontology": "natural_replay", "pos_labels": []}] * 4
        )
        weights = datasets_mod.compute_2d_sample_weights(rows, replay_ratio=0.10, multimodality_boost=1.5)
        self.assertGreater(weights[20], weights[0])  # Rare Fibrosis boosted above common Effusion
        self.assertAlmostEqual(weights[22], 1.5, places=6)  # ROCOv2 boosted via source even with known_ontology=None
        replay_frac = sum(weights[32:]) / sum(weights)
        self.assertAlmostEqual(replay_frac, 0.10, places=4)

        gbs = 16
        s0 = datasets_mod.DistributedWeightedSampler(weights, num_replicas=2, rank=0, seed=42, global_batch_size=gbs)
        s1 = datasets_mod.DistributedWeightedSampler(weights, num_replicas=2, rank=1, seed=42, global_batch_size=gbs)
        s0.set_epoch(1)
        s1.set_epoch(1)
        idx0 = list(s0)
        idx1 = list(s1)
        self.assertEqual(len(idx0), len(idx1))
        per_rank = gbs // 2
        for b in range(0, len(idx0), per_rank):
            global_batch = idx0[b : b + per_rank] + idx1[b : b + per_rank]
            self.assertEqual(len(global_batch), len(set(global_batch)), "Duplicate row inside a global batch!")

    def test_raddelta_id_masking_handles_augmented_same_image(self) -> None:
        torch.manual_seed(7)
        ea = F.normalize(torch.randn(4, 16), dim=-1)
        eb = F.normalize(torch.randn(4, 16), dim=-1)
        # Ensure eb[0] and eb[1] have cosine well below 0.999 (simulating distinct augmentations of same image).
        eb[1] = F.normalize(eb[0] + 0.3 * torch.randn(16), dim=-1)
        tab = F.normalize(eb - ea, dim=-1)
        tba = -tab
        scale = torch.tensor(math.log(15.0))
        loss_fn = losses_mod.RadDeltaLoss()
        l_no_id, _ = loss_fn(ea, eb, tab, tba, scale)
        l_with_id, _ = loss_fn(
            ea,
            eb,
            tab,
            tba,
            scale,
            ids_a=["a0", "a1", "a2", "a3"],
            ids_b=["same_img", "same_img", "b2", "b3"],
        )
        self.assertTrue(torch.isfinite(l_with_id))
        self.assertNotAlmostEqual(l_no_id.item(), l_with_id.item(), places=4)

    def test_config_validation_rejects_invalid_phase3_knobs(self) -> None:
        with self.assertRaises(ValueError):
            MultimodalEmbeddingConfig(replay_ratio=0.9)
        with self.assertRaises(ValueError):
            MultimodalEmbeddingConfig(proto_pos_weight_max=0.5)
        with self.assertRaises(ValueError):
            MultimodalEmbeddingConfig(loss_mode="radstral_2d", proto_3d_loss_weight=0.25)
        with self.assertRaises(ValueError):
            MultimodalEmbeddingConfig(loss_mode="radstral_2d", augment_3d=True)
        with self.assertRaises(ValueError):
            MultimodalEmbeddingConfig(loss_mode="radstral_2d", num_frames_3d=24)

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
            "examples/embedding/mistral/radstral-clipstral-1b-2d.yaml",
            "examples/embedding/mistral/radstral-clipstral-1b-full.yaml",
        ):
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("model_name_or_path: mistralai/Mistral-Multimodal-Embed-1B", text)
            self.assertIn("trust_remote_code: true", text)
            self.assertIn("attn_implementation: sdpa", text)

    def test_prototype_loss_pu_neg_prior_and_multilingual_prompts(self) -> None:
        torch.manual_seed(99)
        vis = F.normalize(torch.randn(2, 16), dim=-1)
        p_pos = F.normalize(torch.randn(14, 16), dim=-1)
        p_neg = F.normalize(torch.randn(14, 16), dim=-1)
        scale = torch.tensor(math.log(14.0))
        metas = [
            {
                "known_ontology": "cxr14_rex",
                "pos_labels": ["Cardiomegaly"],
                "neg_labels": [],
                "is_normal": False,
                "explicit_normal": False,
            },
            {
                "known_ontology": "cxr14_rex",
                "pos_labels": [],
                "neg_labels": ["Effusion"],
                "is_normal": False,
                "explicit_normal": False,
            },
        ]
        loss_zero, m_zero = losses_mod.PathologyPrototypeLoss(pu_neg_weight=0.0)(
            vis, p_pos, p_neg, scale, metas, ontology="nih14"
        )
        loss_pu, m_pu = losses_mod.PathologyPrototypeLoss(pu_neg_weight=0.12)(
            vis, p_pos, p_neg, scale, metas, ontology="nih14"
        )
        self.assertTrue(torch.isfinite(loss_pu))
        self.assertGreater(m_pu["proto_2d_active"], m_zero["proto_2d_active"])
        self.assertNotAlmostEqual(loss_zero.item(), loss_pu.item(), places=4)

        # Multilingual prompts stay synchronized across identical RNG seeds.
        p1, n1 = losses_mod.sample_prototype_prompts("nih14", rng=random.Random(1234), multilingual_prob=1.0)
        p2, n2 = losses_mod.sample_prototype_prompts("nih14", rng=random.Random(1234), multilingual_prob=1.0)
        self.assertEqual(p1, p2)
        self.assertEqual(n1, n2)
        self.assertEqual(len(p1), 14)
        self.assertFalse(p1[0].startswith("Chest "))

        p3, n3 = losses_mod.sample_prototype_prompts("ct_rate_18", rng=random.Random(5678), multilingual_prob=1.0)
        self.assertEqual(len(p3), 18)
        self.assertEqual(len(n3), 18)

    def test_v4_multilingual_and_paraphrase_text_picker(self) -> None:
        row = {
            "text_long": "English full report",
            "text_short": "English short",
            "text_paraphrase": "Concise paraphrase",
            "text_es": "Informe en espanol",
            "text_pl": "Opis po polsku",
            "hard_neg_text": "English hard neg",
            "hard_neg_text_es": "Negativo en espanol",
            "hard_neg_text_pl": "Negatyw po polsku",
        }
        t_ml, hn_ml = datasets_mod._pick_2d_or_3d_text(
            row, short_text_prob=0.0, multilingual_text_prob=1.0, paraphrase_text_prob=0.0
        )
        self.assertIn(t_ml, ("Informe en espanol", "Opis po polsku"))
        if t_ml == "Informe en espanol":
            self.assertEqual(hn_ml, "Negativo en espanol")
        else:
            self.assertEqual(hn_ml, "Negatyw po polsku")

        t_para, hn_para = datasets_mod._pick_2d_or_3d_text(
            row, short_text_prob=0.0, multilingual_text_prob=0.0, paraphrase_text_prob=1.0
        )
        self.assertEqual(t_para, "Concise paraphrase")
        self.assertEqual(hn_para, "English hard neg")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
