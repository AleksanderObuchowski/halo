"""Unit tests for the objective loop shared by the two Radstral stages."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from halo.configs.script_arguments import DEFAULT_MAX_CONSECUTIVE_NONFINITE_STEPS
from halo.trainers.multimodal_embedding.datasets import DistributedWeightedSampler
from halo.trainers.multimodal_embedding.objective_loop import (
    ClipGroup,
    GradNormTracker,
    LoopSchedule,
    ObjectiveLoop,
    StateDictEma,
    cosine_lr_multiplier,
    infinite_loader,
)


class _NanOnStepsObjective:
    """Backpropagates ``sum(weight)``, or a NaN loss on the listed steps."""

    name = "flaky"

    def __init__(self, layer: nn.Linear, nan_steps: set[int]) -> None:
        self._layer = layer
        self._nan_steps = nan_steps

    def accumulate(self, step: int) -> dict[str, float]:
        scale = float("nan") if step in self._nan_steps else 1.0
        (scale * self._layer.weight.sum()).backward()
        return {}


class _ScaledSumObjective:
    """Backpropagates ``scale * sum(weight)`` so its gradient is ``scale`` on every weight entry."""

    def __init__(self, name: str, layer: nn.Linear, scale: float, calls: list[str]) -> None:
        self.name = name
        self._layer = layer
        self._scale = scale
        self._calls = calls

    def accumulate(self, step: int) -> dict[str, float]:
        self._calls.append(f"{self.name}@{step}")
        (self._scale * self._layer.weight.sum()).backward()
        return {f"loss_{self.name}": float(step)}


def _schedule(max_steps: int, warmup_steps: int = 0) -> LoopSchedule:
    return LoopSchedule(
        max_steps=max_steps, warmup_steps=warmup_steps, min_lr_ratio=0.1, logging_steps=1, grad_norm_logging_steps=1
    )


def _sgd(layer: nn.Linear, lr: float) -> torch.optim.SGD:
    return torch.optim.SGD([{"params": layer.parameters(), "lr": lr, "base_lr": lr}])


class CosineScheduleTest(unittest.TestCase):
    def test_warmup_is_linear_and_reaches_one_on_its_last_step(self) -> None:
        self.assertAlmostEqual(cosine_lr_multiplier(0, 100, 4, 0.1), 0.25)
        self.assertAlmostEqual(cosine_lr_multiplier(3, 100, 4, 0.1), 1.0)

    def test_decay_ends_at_the_floor(self) -> None:
        self.assertAlmostEqual(cosine_lr_multiplier(4, 104, 4, 0.1), 1.0)
        self.assertAlmostEqual(cosine_lr_multiplier(54, 104, 4, 0.1), 0.55)
        self.assertAlmostEqual(cosine_lr_multiplier(104, 104, 4, 0.1), 0.1)


class InfiniteLoaderTest(unittest.TestCase):
    def test_an_exhausted_loader_restarts_on_the_next_sampler_epoch(self) -> None:
        def sampler() -> DistributedWeightedSampler:
            return DistributedWeightedSampler([1.0] * 8, seed=3, global_batch_size=4)

        def batches_of_epoch(epoch: int) -> list[list[int]]:
            fresh = sampler()
            fresh.set_epoch(epoch)
            return [batch.tolist() for batch in DataLoader(list(range(8)), batch_size=4, sampler=fresh)]

        live = sampler()
        stream = infinite_loader(DataLoader(list(range(8)), batch_size=4, sampler=live), live, "numbers")
        drawn = [next(stream).tolist() for _ in range(6)]

        assert drawn == batches_of_epoch(0) + batches_of_epoch(1) + batches_of_epoch(2)
        assert batches_of_epoch(0) != batches_of_epoch(1)

    def test_loader_without_a_full_batch_is_rejected(self) -> None:
        sampler = DistributedWeightedSampler([1.0] * 3, seed=3)
        loader = DataLoader(list(range(3)), batch_size=4, sampler=sampler, drop_last=True)
        with self.assertRaisesRegex(ValueError, "yields 0 batches"):
            next(infinite_loader(loader, sampler, "numbers"))


class GradNormTrackerTest(unittest.TestCase):
    def test_each_objective_gets_the_norm_it_added(self) -> None:
        layer = nn.Linear(4, 1, bias=False)
        tracker = GradNormTracker(list(layer.parameters()))
        (3.0 * layer.weight[0, 0]).backward()
        tracker.record("first")
        (4.0 * layer.weight[0, 1]).backward()
        tracker.record("second")
        self.assertEqual(tracker.contributions, {"first": 3.0, "second": 4.0})


class StateDictEmaTest(unittest.TestCase):
    def test_average_follows_the_decay(self) -> None:
        layer = nn.Linear(2, 1, bias=False)
        ema = StateDictEma(0.9)
        with torch.no_grad():
            layer.weight.fill_(1.0)
        ema.update(layer)
        with torch.no_grad():
            layer.weight.fill_(2.0)
        ema.update(layer)
        self.assertTrue(torch.allclose(ema.state["weight"], torch.full((1, 2), 1.1)))

    def test_prefix_limits_the_tracked_keys(self) -> None:
        model = nn.ModuleDict({"temporal_encoder": nn.Linear(2, 2), "vision_model": nn.Linear(2, 2)})
        ema = StateDictEma(0.5, key_prefix="temporal_encoder.")
        ema.update(model)
        self.assertEqual(set(ema.state), {"temporal_encoder.weight", "temporal_encoder.bias"})

    def test_applied_to_swaps_in_the_average_and_restores_live_weights(self) -> None:
        layer = nn.Linear(2, 1, bias=False)
        ema = StateDictEma(0.5)
        with torch.no_grad():
            layer.weight.fill_(1.0)
        ema.update(layer)
        with torch.no_grad():
            layer.weight.fill_(3.0)
        ema.update(layer)
        with ema.applied_to(layer):
            self.assertTrue(torch.allclose(layer.weight, torch.full((1, 2), 2.0)))
        self.assertTrue(torch.allclose(layer.weight, torch.full((1, 2), 3.0)))

    def test_applying_before_any_update_raises(self) -> None:
        with self.assertRaises(RuntimeError), StateDictEma(0.5).applied_to(nn.Linear(2, 1)):
            pass


class ObjectiveLoopTest(unittest.TestCase):
    def test_objectives_run_in_order_and_their_gradients_add_up(self) -> None:
        layer = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            layer.weight.zero_()
        calls: list[str] = []
        objectives = [_ScaledSumObjective("a", layer, 1.0, calls), _ScaledSumObjective("b", layer, 2.0, calls)]
        history = ObjectiveLoop(
            objectives=objectives,
            optimizer=_sgd(layer, lr=0.5),
            clip_groups=[ClipGroup("all", list(layer.parameters()), max_norm=1e9)],
            schedule=_schedule(max_steps=2),
        ).run()

        self.assertEqual(calls, ["a@1", "b@1", "a@2", "b@2"])
        # Step 1 runs at the full rate 0.5 and step 2 halfway down the cosine at 0.55 of it; the gradient is 3.
        self.assertTrue(torch.allclose(layer.weight, torch.full((1, 2), -(0.5 * 3.0 + 0.275 * 3.0))))
        self.assertEqual(history[0]["loss_a"], 1.0)
        self.assertEqual(history[1]["loss_b"], 2.0)
        self.assertAlmostEqual(history[0]["grad_norm_all"], round(3.0 * math.sqrt(2.0), 3))
        self.assertEqual(
            history[0]["objective_grad_norms"], {"a": round(math.sqrt(2.0), 3), "b": round(math.sqrt(18.0 - 2.0), 3)}
        )

    def test_clip_group_bounds_the_update(self) -> None:
        layer = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            layer.weight.zero_()
        ObjectiveLoop(
            objectives=[_ScaledSumObjective("a", layer, 100.0, [])],
            optimizer=_sgd(layer, lr=1.0),
            clip_groups=[ClipGroup("all", list(layer.parameters()), max_norm=2.0)],
            schedule=_schedule(max_steps=1),
        ).run()
        self.assertAlmostEqual(float(layer.weight.item()), -2.0, places=4)

    def test_ema_starts_at_the_configured_step(self) -> None:
        layer = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            layer.weight.zero_()
        ema = StateDictEma(0.5)
        ObjectiveLoop(
            objectives=[_ScaledSumObjective("a", layer, 1.0, [])],
            optimizer=_sgd(layer, lr=1.0),
            clip_groups=[ClipGroup("all", list(layer.parameters()), max_norm=1e9)],
            schedule=LoopSchedule(
                max_steps=3, warmup_steps=0, min_lr_ratio=1.0, logging_steps=1, grad_norm_logging_steps=1
            ),
            ema=ema,
            ema_model=layer,
            ema_start_step=2,
        ).run()
        # Weights after steps 1..3 are -1, -2, -3; the average starts at step 2 with -2, then 0.5*-2 + 0.5*-3.
        self.assertAlmostEqual(float(ema.state["weight"].item()), -2.5)

    def test_after_optimizer_step_hook_runs_every_step(self) -> None:
        layer = nn.Linear(1, 1, bias=False)
        seen: list[float] = []
        ObjectiveLoop(
            objectives=[_ScaledSumObjective("a", layer, 1.0, [])],
            optimizer=_sgd(layer, lr=1.0),
            clip_groups=[ClipGroup("all", list(layer.parameters()), max_norm=1e9)],
            schedule=_schedule(max_steps=3),
            after_optimizer_step=lambda: seen.append(float(layer.weight.item())),
        ).run()
        self.assertEqual(len(seen), 3)

    def test_non_finite_step_is_skipped_and_the_run_goes_on(self) -> None:
        layer = nn.Linear(1, 1, bias=False)
        nn.init.constant_(layer.weight, 0.0)
        ema = StateDictEma(0.5)
        history = ObjectiveLoop(
            objectives=[_NanOnStepsObjective(layer, nan_steps={2})],
            optimizer=_sgd(layer, lr=1.0),
            clip_groups=[ClipGroup("model", list(layer.parameters()), max_norm=1e9)],
            schedule=LoopSchedule(
                max_steps=3, warmup_steps=0, min_lr_ratio=1.0, logging_steps=1, grad_norm_logging_steps=1
            ),
            ema=ema,
            ema_model=layer,
        ).run()

        # Steps 1 and 3 each move the weight by -1; step 2 changes neither the weight nor the average.
        self.assertAlmostEqual(float(layer.weight.item()), -2.0)
        self.assertAlmostEqual(float(ema.state["weight"].item()), 0.5 * -1.0 + 0.5 * -2.0)
        self.assertEqual([row.get("step_skipped", False) for row in history], [False, True, False])
        self.assertTrue(math.isnan(history[1]["grad_norm_model"]))

    def test_too_many_non_finite_steps_in_a_row_raise_with_the_weights_untouched(self) -> None:
        layer = nn.Linear(2, 1, bias=False)
        before = layer.weight.detach().clone()
        limit = DEFAULT_MAX_CONSECUTIVE_NONFINITE_STEPS
        loop = ObjectiveLoop(
            objectives=[_NanOnStepsObjective(layer, nan_steps=set(range(1, limit + 2)))],
            optimizer=_sgd(layer, 0.5),
            clip_groups=[ClipGroup("model", list(layer.parameters()), 1.0)],
            schedule=_schedule(limit + 5),
        )
        with self.assertRaisesRegex(FloatingPointError, rf"Steps 1-{limit + 1} had a non-finite gradient norm"):
            loop.run()
        self.assertTrue(torch.equal(layer.weight.detach(), before))

    def test_history_file_gains_one_line_per_finished_step(self) -> None:
        layer = nn.Linear(1, 1, bias=False)
        seen: list[int] = []
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.jsonl"

            def count_lines() -> None:
                seen.append(len(path.read_text(encoding="utf-8").splitlines()))

            history = ObjectiveLoop(
                objectives=[_ScaledSumObjective("a", layer, 1.0, [])],
                optimizer=_sgd(layer, lr=1.0),
                clip_groups=[ClipGroup("all", list(layer.parameters()), max_norm=1e9)],
                schedule=_schedule(max_steps=3),
                after_optimizer_step=count_lines,
                history_path=path,
            ).run()
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

        # During step N the file already holds the N - 1 steps before it.
        self.assertEqual(seen, [0, 1, 2])
        self.assertEqual(rows, history)
        self.assertEqual([row["step"] for row in rows], [1, 2, 3])

    def test_param_group_without_base_lr_is_rejected(self) -> None:
        layer = nn.Linear(1, 1, bias=False)
        with self.assertRaisesRegex(ValueError, "base_lr"):
            ObjectiveLoop(
                objectives=[_ScaledSumObjective("a", layer, 1.0, [])],
                optimizer=torch.optim.SGD(layer.parameters(), lr=1.0),
                clip_groups=[ClipGroup("all", list(layer.parameters()), max_norm=1.0)],
                schedule=_schedule(max_steps=1),
            )

    def test_empty_objective_list_is_rejected(self) -> None:
        layer = nn.Linear(1, 1, bias=False)
        with self.assertRaisesRegex(ValueError, "at least one objective"):
            ObjectiveLoop(
                objectives=[],
                optimizer=_sgd(layer, lr=1.0),
                clip_groups=[ClipGroup("all", list(layer.parameters()), max_norm=1.0)],
                schedule=_schedule(max_steps=1),
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
