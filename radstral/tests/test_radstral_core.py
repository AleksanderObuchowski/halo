"""Core tests for Radstral. Synthetic data only; nothing under data/ is read.

CPU tests:          python -m unittest -v tests.test_radstral_core        (also collectable by pytest)
With GPU tests:     RADSTRAL_GPU=1 python -m unittest -v tests.test_radstral_core.TestGPU
Other source tree:  RADSTRAL_ROOT=/path/containing/src python -m unittest ...

Tests named ``test_defect_*`` assert the CORRECT behaviour for a bug found in review.
They fail until that bug is fixed in src/.
"""

import json
import math
import os
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock

ROOT = Path(os.environ.get("RADSTRAL_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src import clipstral_utils as U
from src import eval_suite as E
from src import train_radstral as T
from src.losses import CorLIPPULoss, RadDeltaLoss, VanillaInfoNCELoss, build_corlip_pu_targets

LOGIT_SCALE = math.log(98.9)  # value stored in the released checkpoint


def unit(*shape, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(*shape, generator=g), dim=-1).to(dtype)


def leaf(x):
    return x.detach().clone().requires_grad_()


def meta(i, pos, patient=None, ont="nih14"):
    return dict(patient_id=patient or f"p{i}", known_ontology=ont, pos_labels=list(pos), is_normal=not pos)


def scale(v=LOGIT_SCALE):
    return torch.tensor([v], requires_grad=True)


class TestVanilla(unittest.TestCase):
    def test_finite_and_grads_reach_every_input(self):
        v, t, s = leaf(unit(8, 32)), leaf(unit(8, 32, seed=1)), scale(2.0)
        loss, _ = VanillaInfoNCELoss()(v, t, s)
        loss.backward()
        self.assertEqual(loss.ndim, 0)
        for x in (v, t, s):
            self.assertTrue(torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0)

    def test_matched_pairs_score_lower_than_shuffled(self):
        v = unit(8, 32)
        good, m = VanillaInfoNCELoss()(v, v, scale())
        bad, _ = VanillaInfoNCELoss()(v, v.roll(1, 0), scale())
        self.assertLess(good.item(), bad.item())
        self.assertEqual(m["batch_acc"], 1.0)

    def test_bf16_inputs_and_oversized_scale(self):
        loss, m = VanillaInfoNCELoss()(unit(8, 32, dtype=torch.bfloat16), unit(8, 32, seed=1, dtype=torch.bfloat16), scale(50.0))
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(loss.dtype, torch.float32)
        self.assertAlmostEqual(m["logit_scale"], 100.0, places=2)


class TestCorLIP(unittest.TestCase):
    def test_finite_and_grads_reach_every_input(self):
        v, t, h, s = leaf(unit(6, 32)), leaf(unit(6, 32, seed=1)), leaf(unit(6, 32, seed=2)), scale(2.0)
        metas = [meta(0, []), meta(1, []), meta(2, ["a"]), meta(3, ["a", "b"]), meta(4, ["c"]), meta(5, ["d"])]
        loss, _ = CorLIPPULoss()(v, t, s, metas, h, torch.tensor([1, 0, 1, 1, 1, 1]).bool())
        loss.backward()
        for x in (v, t, h, s):
            self.assertTrue(torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0)
        self.assertEqual(h.grad[1].abs().sum().item(), 0.0)  # masked-out hard negative gets no gradient

    def test_targets_are_distributions_and_monotone_in_overlap(self):
        p, w = build_corlip_pu_targets(
            [meta(0, ["a", "b"]), meta(1, ["a", "b"]), meta(2, ["a", "c"]), meta(3, ["z"])], torch.device("cpu")
        )
        torch.testing.assert_close(p.sum(-1), torch.ones(4))
        self.assertTrue(p[0, 0] > p[0, 1] > p[0, 2] > p[0, 3])
        self.assertEqual(p[0, 3].item(), 0.0)
        self.assertTrue(w[0, 1] < w[0, 2] < w[0, 3])
        self.assertTrue(((w > 0) & (w <= 1)).all())

    def test_false_negative_is_repelled_less_than_true_negative(self):
        # Texts 1 and 2 are equally similar to image 0; text 1 shares its finding, text 2 does not.
        t = torch.eye(8)[:3]
        v = leaf(torch.stack([F.normalize(torch.tensor([2.0, 1, 1, 0, 0, 0, 0, 0]), dim=0), t[1], t[2]]))
        loss, _ = CorLIPPULoss()(v, t, scale(1.0), [meta(0, ["a"]), meta(1, ["a"]), meta(2, ["b"])])
        loss.backward()
        self.assertLess(v.grad[0, 1].item(), v.grad[0, 2].item())

    def test_all_offdiagonals_masked_and_no_hard_negatives(self):
        v = leaf(unit(4, 16, dtype=torch.bfloat16))
        loss, m = CorLIPPULoss()(
            v, unit(4, 16, seed=1), scale(), [meta(i, []) for i in range(4)], unit(4, 16, seed=2), torch.zeros(4).bool()
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss) and torch.isfinite(v.grad).all())
        self.assertEqual(m["loss_hn"], 0.0)

    def test_defect_optimum_must_rank_own_report_first(self):
        # Soft target AND log-weight bias both correct for the same pair, so the optimum ranks the neighbour first.
        metas = [meta(0, ["Hernia"]), meta(1, ["Hernia"])] + [meta(i, [f"x{i}"]) for i in range(2, 6)]
        torch.manual_seed(0)
        v, t = leaf(torch.randn(6, 32)), leaf(torch.randn(6, 32))
        opt = torch.optim.Adam([v, t], lr=0.01)
        for _ in range(3000):
            loss, _ = CorLIPPULoss()(F.normalize(v, dim=-1), F.normalize(t, dim=-1), scale(), metas)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sim = F.normalize(v, dim=-1) @ F.normalize(t, dim=-1).t()
        self.assertEqual(sim.argmax(1).tolist(), list(range(6)))

    def test_defect_same_patient_contradictory_studies_are_not_positives(self):
        p, _ = build_corlip_pu_targets([meta(0, [], "X"), meta(1, ["Effusion"], "X")], torch.device("cpu"))
        self.assertEqual(p[0, 1].item(), 0.0)


class TestRadDelta(unittest.TestCase):
    def test_finite_and_grads_reach_every_input(self):
        xs = [leaf(unit(6, 32, seed=i)) for i in range(4)]
        s = scale(2.0)
        loss, _ = RadDeltaLoss()(*xs, s, [f"k{i}" for i in range(6)])
        loss.backward()
        for x in (*xs, s):
            self.assertTrue(torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0)

    def test_correct_direction_beats_reversed(self):
        a, b = unit(6, 64), unit(6, 64, seed=1)
        d = F.normalize(b - a, dim=-1)
        right, m1 = RadDeltaLoss()(a, b, d, -d, scale())
        wrong, m0 = RadDeltaLoss()(a, b, -d, d, scale())
        self.assertLess(right.item(), wrong.item())
        self.assertEqual((m1["delta_dir_acc"], m1["delta_txt_acc"]), (1.0, 1.0))
        self.assertEqual((m0["delta_dir_acc"], m0["delta_txt_acc"]), (0.0, 0.0))

    def test_same_delta_key_is_masked(self):
        a, b, t, u = (unit(4, 32, seed=i) for i in range(4))
        _, masked = RadDeltaLoss()(a, b, t, u, scale(), ["same"] * 4)
        _, plain = RadDeltaLoss()(a, b, t, u, scale(), list("abcd"))
        self.assertAlmostEqual(masked["loss_delta_nce"], 0.0, places=5)
        self.assertGreater(plain["loss_delta_nce"], 0.1)

    def test_bf16_inputs(self):
        loss, _ = RadDeltaLoss()(*(unit(4, 32, seed=i, dtype=torch.bfloat16) for i in range(4)), scale())
        self.assertTrue(torch.isfinite(loss))

    def test_identical_images_are_finite(self):
        a, b = leaf(unit(4, 64)), leaf(unit(4, 64))
        loss, _ = RadDeltaLoss()(a, b, unit(4, 64, seed=1), unit(4, 64, seed=2), scale())
        loss.backward()
        self.assertTrue(torch.isfinite(loss) and torch.isfinite(b.grad).all())

    def test_defect_near_identical_pair_must_not_dominate_batch_gradient(self):
        a, b = unit(8, 256), unit(8, 256, seed=1)
        b[0] = a[0]
        b = leaf(b)
        loss, _ = RadDeltaLoss()(a, b, unit(8, 256, seed=2), unit(8, 256, seed=3), scale())
        loss.backward()
        self.assertLess(b.grad[0].norm().item(), 10 * b.grad[1:].norm().item())

    def test_defect_cir_duplicate_target_image_is_not_a_negative(self):
        # An image used as target B by two pairs must not cost a perfect model log(2) in the CIR term.
        b = unit(4, 256)
        b[1] = b[0]
        # With A = B = text, the composed query equals its target exactly.
        _, m = RadDeltaLoss()(b, b, b, b, scale(), ["k", "k", "x", "y"])
        self.assertLess(m["loss_cir"], 0.05)


class ToyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)

    def forward(self, x, flag=False):
        return x + torch.tanh(self.lin(x))


def toy_clipstral(temporal="blocks"):
    def tower(attr):
        m = nn.Module()
        setattr(m, attr, nn.ModuleList([ToyBlock(), ToyBlock()]))
        return m

    m = nn.Module()
    m.vision_model, m.text_model, m.temporal_encoder = tower("layers"), tower("layers"), tower(temporal)
    return m


class TestUtils(unittest.TestCase):
    def test_video_normalisation_5d(self):
        x = torch.randint(0, 256, (2, 3, 3, 28, 28), dtype=torch.uint8)
        y = U.normalize_video_uint8_to_clipstral(x)
        self.assertEqual((y.shape, y.dtype), (x.shape, torch.float32))
        for c in range(3):
            want = (x[:, :, c].float() / 255 - U.CLIPSTRAL_IMAGE_MEAN[c]) / U.CLIPSTRAL_IMAGE_STD[c]
            torch.testing.assert_close(y[:, :, c], want)

    def test_defect_video_normalisation_does_not_modify_float_input(self):
        x = torch.full((3, 4, 4), 255.0)
        U.normalize_video_uint8_to_clipstral(x)
        self.assertEqual(x.max().item(), 255.0)

    def test_wise_ft(self):
        base, ft = nn.Linear(4, 4), nn.Linear(4, 4)
        b = {k: v.detach().clone() for k, v in base.named_parameters()}
        f = {k: v.detach().clone() for k, v in ft.named_parameters()}
        for alpha in (0.0, 0.5, 1.0):
            m = nn.Linear(4, 4)
            U.apply_wise_ft_inplace(m, b, f, alpha)
            for k, p in m.named_parameters():
                torch.testing.assert_close(p.detach(), (1 - alpha) * b[k] + alpha * f[k])

    def test_defect_wise_ft_rejects_mismatched_keys(self):
        m = nn.Linear(4, 4)
        sd = {f"module.{k}": v.detach().clone() for k, v in m.named_parameters()}
        with self.assertRaises(Exception):  # today: every key is skipped and nothing is interpolated
            U.apply_wise_ft_inplace(m, sd, sd, 0.5)

    def test_all_gather_single_process(self):
        x = torch.randn(3, 4, requires_grad=True)
        y = U.all_gather_with_grad(x)
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.ones(3, 4))
        self.assertEqual(U.all_gather_objects_flat([1, 2]), [1, 2])

    def test_checkpointing_keeps_gradients_and_is_idempotent(self):
        m = toy_clipstral().train()
        x = torch.randn(3, 4)

        def grads():
            m.zero_grad()
            h = x
            for b in m.vision_model.layers:
                h = b(h, flag=True)
            h.sum().backward()
            return [p.grad.clone() for p in m.vision_model.parameters()]

        before = grads()
        self.assertGreater(U.enable_clipstral_gradient_checkpointing(m), 0)
        torch.testing.assert_close(before, grads())
        self.assertEqual(U.enable_clipstral_gradient_checkpointing(m), 0)

    def test_defect_checkpointing_covers_temporal_encoder_blocks(self):
        # The released TemporalTokenEncoder keeps its layers in ``.blocks``, not ``.layers``.
        self.assertEqual(U.enable_clipstral_gradient_checkpointing(toy_clipstral()), 6)

    def test_defect_two_rank_gradient_equals_full_batch_gradient(self):
        # Convention: every rank computes the global loss, then gradients are AVERAGED over ranks (as DDP does).
        code = textwrap.dedent("""
            import sys, torch, torch.distributed as dist, torch.nn.functional as F
            sys.path.insert(0, sys.argv[1]); rank = int(sys.argv[2])
            from src.clipstral_utils import all_gather_with_grad as g
            from src.losses import VanillaInfoNCELoss
            torch.manual_seed(0); X, Y = torch.randn(8, 16), torch.randn(8, 16); W = torch.randn(8, 16)
            def grad(x, y):
                w = W.clone().requires_grad_()
                VanillaInfoNCELoss()(g(F.normalize(x @ w.t(), dim=-1)), g(F.normalize(y @ w.t(), dim=-1)), torch.ones(1))[0].backward()
                return w.grad
            ref = grad(X, Y)
            dist.init_process_group("gloo", init_method="file://" + sys.argv[3], rank=rank, world_size=2)
            got = grad(X[rank*4:rank*4+4], Y[rank*4:rank*4+4]); dist.all_reduce(got); got /= 2
            print("RATIO", (got.norm() / ref.norm()).item(), "ERR", ((got - ref).norm() / ref.norm()).item())
        """)
        with tempfile.TemporaryDirectory() as d:
            env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""}
            ps = [
                subprocess.Popen([sys.executable, "-c", code, str(ROOT), str(r), f"{d}/init"], env=env, text=True,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                for r in range(2)
            ]
            outs = [p.communicate(timeout=180)[0] for p in ps]
        line = next((l for l in outs[0].splitlines() if l.startswith("RATIO")), None)
        self.assertIsNotNone(line, outs[0])
        self.assertLess(float(line.split()[-1]), 1e-4, line)


class FakeEncoder(E.BaseEncoderWrapper):
    """Returns planted embeddings. Axis c encodes NIH class c; axis 14 is shared by all negative prompts."""

    name = "fake"

    def __init__(self, images, texts=None, dim=64):
        self.images, self.texts, self.dim = images, texts or {}, dim

    def encode_texts(self, texts, batch_size=128):
        out = torch.zeros(len(texts), self.dim)
        for i, s in enumerate(texts):
            if s in self.texts:
                out[i] = self.texts[s]
                continue
            for c, cls in enumerate(E.NIH14_CLASSES):
                if s in E.NIH14_PROMPTS[cls][0]:
                    out[i, c] = 1.0
                    break
            else:
                out[i, 14] = 1.0
        return out

    def encode_images(self, paths, batch_size=64):
        return torch.stack([self.images[Path(p).name] for p in paths])


class EvalCase(unittest.TestCase):
    def setUp(self):
        warnings.simplefilter("ignore")
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def write(self, name, rows):
        (self.dir / name).write_text("\n".join(map(json.dumps, rows)))


class TestNIH(EvalCase):
    def build(self, n=420, perfect=True):
        rng, rows, images = np.random.default_rng(0), [], {}
        for i in range(n):
            k = [] if i % 3 == 0 else sorted({i % 14, int(rng.integers(14))})
            v = torch.zeros(64)
            v[k if k else [14]] = 1.0
            rows.append(dict(image=f"{i}.png", patient_id=f"p{i}", pos_labels=[E.NIH14_CLASSES[c] for c in k]))
            images[f"{i}.png"] = F.normalize(v if perfect else torch.tensor(rng.normal(size=64)).float(), dim=0)
        self.write("eval_nih14.jsonl", rows)
        return FakeEncoder(images)

    def test_perfect_embeddings(self):
        m, _ = E.eval_nih14(self.build(), self.dir)
        for k in ("zs_macro_auroc", "zs_sick_vs_sick_macro_auroc", "linear_probe_macro_auroc"):
            self.assertGreater(m[k], 0.999, k)
        self.assertEqual(m["n_sick"], 280)

    def test_random_embeddings(self):
        m, _ = E.eval_nih14(self.build(perfect=False), self.dir)
        for k in ("zs_macro_auroc", "zs_sick_vs_sick_macro_auroc", "linear_probe_macro_auroc"):
            self.assertAlmostEqual(m[k], 0.5, delta=0.08, msg=k)

    def test_absent_class_is_skipped(self):
        enc = self.build()
        rows = E.load_jsonl(self.dir / "eval_nih14.jsonl")
        for r in rows:
            r["pos_labels"] = [l for l in r["pos_labels"] if l != "Hernia"]
        self.write("eval_nih14.jsonl", rows)
        m, _ = E.eval_nih14(enc, self.dir)
        self.assertNotIn("Hernia", m["per_class_zs_auroc"])
        self.assertTrue(math.isfinite(m["zs_macro_auroc"]))

    def test_defect_linear_probe_class_confined_to_one_patient(self):
        # A separable class whose positives share one patient is scored 0.0 because skipped folds are filled with 0.
        enc = self.build()
        rows = E.load_jsonl(self.dir / "eval_nih14.jsonl")
        for i, r in enumerate(rows):
            r["pos_labels"] = [l for l in r["pos_labels"] if l != "Hernia"]
            if i in (0, 3, 6):
                r["pos_labels"], r["patient_id"] = ["Hernia"], "same"
                enc.images[r["image"]] = torch.eye(64)[E.NIH14_CLASSES.index("Hernia")]
        self.write("eval_nih14.jsonl", rows)
        m, _ = E.eval_nih14(enc, self.dir)
        self.assertGreaterEqual(m["per_class_lp_auroc"].get("Hernia", 1.0), 0.5)


class TestDeltaAndCIR(EvalCase):
    def build(self, missing_target=False):
        beta, n = 0.45, 12
        emb, t = unit(n, 64, seed=3), unit(1, 64, seed=4)[0]
        emb[1] = F.normalize(emb[0] + beta * t, dim=0)
        images = {f"{i}.png": emb[i] for i in range(n)}
        cached = [i for i in range(n) if not (missing_target and i == 1)]
        cache = dict(
            img_embs=emb[cached],
            path_to_idx={f"{i}.png": j for j, i in enumerate(cached)},
            pos_sets=[frozenset() if i == 0 else frozenset(["Mass"]) for i in cached],
        )
        pair = dict(image_a="0.png", image_b="1.png", delta_text_ab="ab", delta_text_ba="ba", pair_type="normal_vs_sick",
                    added_findings=["Mass"], removed_findings=[], pos_a=[], pos_b=["Mass"])
        return FakeEncoder(images, {"ab": t, "ba": -t}), cache, pair

    def test_perfect(self):
        enc, cache, pair = self.build()
        self.write("eval_delta_pairs.jsonl", [pair])
        m = E.eval_raddelta_and_cir(enc, self.dir, cache)
        for k in ("delta_dir_acc_overall", "delta_txt_antisym_acc_overall", "cir_exact_r1", "cir_exact_r10",
                  "cir_clinical_exact_set_hit5", "cir_added_finding_prec5"):
            self.assertEqual(m[k], 1.0, k)
        self.assertTrue(math.isnan(m["delta_dir_acc_sick_vs_sick"]))

    def test_defect_removal_only_pairs_do_not_lower_added_finding_precision(self):
        enc, cache, pair = self.build()
        self.write("eval_delta_pairs.jsonl", [pair, {**pair, "added_findings": [], "removed_findings": ["Mass"]}])
        self.assertEqual(E.eval_raddelta_and_cir(enc, self.dir, cache)["cir_added_finding_prec5"], 1.0)

    def test_defect_target_outside_nih_cache_is_still_retrievable(self):
        enc, cache, pair = self.build(missing_target=True)
        self.write("eval_delta_pairs.jsonl", [pair])
        self.assertEqual(E.eval_raddelta_and_cir(enc, self.dir, cache)["cir_exact_r1"], 1.0)


class TestRetrieval(unittest.TestCase):
    def test_perfect_random_and_collapsed(self):
        self.assertEqual(E.compute_retrieval_recalls(torch.eye(50))["mean_r1"], 1.0)
        rand = E.compute_retrieval_recalls(torch.randn(500, 500, generator=torch.Generator().manual_seed(0)))
        self.assertAlmostEqual(rand["mean_r10"], 0.02, delta=0.02)
        self.assertLess(E.compute_retrieval_recalls(torch.ones(50, 50))["mean_r1"], 0.1)

    def test_known_ranks(self):
        sim = torch.tensor([[1.0, 0.0, 0.0], [0.9, 0.5, 0.1], [0.0, 0.1, 0.9]])
        r = E.compute_retrieval_recalls(sim)
        self.assertAlmostEqual(r["i2t_r1"], 2 / 3, places=5)
        self.assertEqual((r["t2i_r1"], r["i2t_r5"]), (1.0, 1.0))


class TestEvalCLI(unittest.TestCase):
    def test_defect_medsiglip_default_checkpoint(self):
        args = types.SimpleNamespace(model_type="medsiglip", checkpoint=U.CLIPSTRAL_REPO, device="cpu")  # argparse default
        with mock.patch.object(E, "MedSigLIPWrapper") as w:
            E.build_wrapper(args)
        self.assertEqual(w.call_args.kwargs["repo"], "google/medsiglip-448")


class TestTrainData(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        for i in range(2):
            Image.new("L", (40, 30), i * 90).save(self.dir / f"{i}.png")
            np.savez(self.dir / f"{i}.npz", frames=np.full((4, 3, 28, 28), i, dtype=np.uint8))

    def write(self, name, rows):
        (self.dir / name).write_text("\n".join(map(json.dumps, rows)) + "\n\n")

    def test_2d(self):
        self.write("train.jsonl", [
            dict(image="0.png", text_long="long", text_short="short", patient_id="p", known_ontology="nih14", pos_labels=[]),
            dict(image="1.png", text_long="long", text_short=None, known_ontology=None, pos_labels=None),
        ])
        ds = T.Radiology2DDataset(self.dir, short_text_prob=1.0)
        self.assertEqual((len(ds), ds[0]["text"], ds[1]["text"]), (2, "short", "long"))
        self.assertEqual((ds[0]["image"].mode, ds[0]["image"].size), ("RGB", (40, 30)))
        self.assertEqual((ds[0]["meta"]["is_normal"], ds[1]["meta"]["is_normal"]), (True, False))
        self.assertEqual(T.Radiology2DDataset(self.dir, short_text_prob=0.0)[0]["text"], "long")

    def test_3d_and_deltas(self):
        self.write("train.jsonl", [dict(volume_path="1.npz", text_long="long", pos_labels=["Mass"])])
        x = T.Radiology3DCTDataset(self.dir)[0]
        self.assertEqual((x["frames"].shape, x["frames"].dtype), (torch.Size([4, 3, 28, 28]), torch.uint8))
        d = dict(delta_text_ab="ab", delta_text_ba="ba", added_findings=["b", "a"], removed_findings=["c"])
        self.write("train_delta_pairs.jsonl", [dict(image_a="0.png", image_b="1.png", **d)])
        self.write("train_delta_3d.jsonl", [dict(volume_a="0.npz", volume_b="1.npz", **d)])
        self.assertEqual(T.Delta2DDataset(self.dir)[0]["delta_key"], "+a,b|-c")
        y = T.Delta3DCTDataset(self.dir)[0]
        self.assertEqual((y["frames_a"].max().item(), y["frames_b"].max().item()), (0, 1))
        self.assertIs(T.collate_identity(batch := [y]), batch)


class TestOptimAndCLI(unittest.TestCase):
    def test_param_groups(self):
        m = nn.Module()
        m.vision_model = nn.ModuleDict(dict(layers=nn.Linear(4, 4), visual_projection=nn.Linear(4, 4, bias=False)))
        m.text_model = nn.ModuleDict(dict(layers=nn.Linear(4, 4), final_norm=nn.LayerNorm(4)))
        m.temporal_encoder = nn.Linear(4, 4)
        m.logit_scale = nn.Parameter(torch.zeros(1))
        opt = T.build_optimizer(m, 1e-5, 2e-5, 3e-5, 0.05)
        got = {id(p): (g["lr"], g["weight_decay"]) for g in opt.param_groups for p in g["params"]}
        self.assertEqual(len(got), len(list(m.parameters())))
        self.assertEqual(got[id(m.vision_model["layers"].weight)], (1e-5, 0.05))
        self.assertEqual(got[id(m.vision_model["visual_projection"].weight)], (3e-5, 0.05))
        self.assertEqual(got[id(m.text_model["final_norm"].weight)], (2e-5, 0.0))
        self.assertEqual(got[id(m.temporal_encoder.bias)], (3e-5, 0.0))
        self.assertEqual(got[id(m.logit_scale)], (3e-5, 0.0))

    def test_cosine_schedule(self):
        f = [T.cosine_lr_multiplier(s, 100, 10) for s in range(101)]
        self.assertAlmostEqual(f[0], 0.1)
        self.assertAlmostEqual(max(f), 1.0)
        self.assertAlmostEqual(f[100], 0.05)
        self.assertEqual(f[10:], sorted(f[10:], reverse=True))

    def test_run_as_module(self):
        r = subprocess.run([sys.executable, "-B", "-m", "src.train_radstral", "--help"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-400:])

    def test_defect_run_as_script(self):
        r = subprocess.run([sys.executable, "-B", "src/train_radstral.py", "--help"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-400:])


# Runs the unmodified trainer; reports per-tower gradients on step 1 and cross-rank parameter equality at the end.
GPU_DRIVER = """
import sys, torch, torch.distributed as dist
sys.path.insert(0, sys.argv.pop(1))
import src.train_radstral as T
cap, build, cleanup = {}, T.build_optimizer, T.cleanup_distributed
def build_optimizer(model, *a, **k):
    cap["m"] = raw = getattr(model, "module", model); opt = build(model, *a, **k); step = opt.step
    def wrapped(*a, **k):
        if "seen" not in cap:
            cap["seen"] = 1
            for key in ("vision_model.", "text_model.", "temporal_encoder.", "logit_scale"):
                g = [p.grad for n, p in raw.named_parameters() if n.startswith(key)]
                ok = all(x is not None and bool(torch.isfinite(x).all()) and x.abs().max() > 0 for x in g)
                print("GRAD", key, ok, flush=True)
        return step(*a, **k)
    opt.step = wrapped; return opt
def finish():
    if dist.is_initialized():
        n = 0
        for p in cap["m"].parameters():
            q = p.detach().clone(); dist.broadcast(q, 0); d = (q - p).abs().max(); dist.all_reduce(d, op=dist.ReduceOp.MAX); n += int(d > 0)
        if dist.get_rank() == 0: print("DIFFERING", n, flush=True)
    print("PEAK_GIB", torch.cuda.max_memory_allocated() / 2**30, flush=True); cleanup()
T.build_optimizer, T.cleanup_distributed, T.save_radstral_checkpoint = build_optimizer, finish, lambda *a, **k: None
T.main()
"""


@unittest.skipUnless(os.environ.get("RADSTRAL_GPU") == "1" and torch.cuda.is_available(), "set RADSTRAL_GPU=1")
class TestGPU(unittest.TestCase):
    """Real checkpoint, real trainer, radstral_joint mode, tiny synthetic data."""

    def run_trainer(self, nproc):
        with tempfile.TemporaryDirectory() as tmp:
            d, n, rng = Path(tmp), 16, np.random.default_rng(0)
            (d / "driver.py").write_text(GPU_DRIVER)
            rows = {"train": [], "train_delta_pairs": [], "train_delta_3d": []}
            for i in range(n):
                px = np.kron(rng.integers(0, 255, (8, 8), dtype=np.uint8), np.ones((28, 28), dtype=np.uint8))
                Image.fromarray(px).save(d / f"{i}.png")
                np.savez(d / f"{i}.npz", frames=np.broadcast_to(px, (16, 3, 224, 224)))
                pos = [] if i % 3 == 0 else ["Mass", "Edema"][i % 2 : i % 2 + 1]
                rows["train"].append(dict(image=f"{i}.png", volume_path=f"{i}.npz", text_long=f"study {i} {pos}", patient_id=f"p{i}",
                                          hard_neg_text="No mass" if pos else None, known_ontology="nih14", pos_labels=pos))
                dl = dict(delta_text_ab=f"new mass {i}", delta_text_ba=f"resolved mass {i}", added_findings=[str(i)])
                j = (i + 1) % n
                rows["train_delta_pairs"].append(dict(image_a=f"{i}.png", image_b=f"{j}.png", **dl))
                rows["train_delta_3d"].append(dict(volume_a=f"{i}.npz", volume_b=f"{j}.npz", **dl))
            for k, v in rows.items():
                (d / f"{k}.jsonl").write_text("\n".join(map(json.dumps, v)))
            launch = [sys.executable, "-B"]
            if nproc > 1:
                launch += ["-m", "torch.distributed.run", f"--nproc_per_node={nproc}", "--master_port=29655"]
            cmd = launch + [str(d / "driver.py"), str(ROOT), "--mode", "radstral_joint", "--data_2d", tmp, "--data_3d", tmp,
                            "--output_dir", f"{tmp}/out", "--steps", "2", "--warmup_steps", "1", "--log_every", "1",
                            "--batch_size_2d", "4", "--batch_size_delta", "2", "--batch_size_3d", "2", "--batch_size_delta_3d", "2"]
            env = {**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        return r.stdout

    def test_one_gpu_every_tower_gets_finite_nonzero_gradients(self):
        out = self.run_trainer(1)
        self.assertEqual((out.count("GRAD"), out.count(" True")), (4, 4), out)

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "needs 2 GPUs")
    def test_defect_two_gpu_parameters_stay_identical(self):
        self.assertIn("DIFFERING 0\n", self.run_trainer(2))


if __name__ == "__main__":
    unittest.main()
