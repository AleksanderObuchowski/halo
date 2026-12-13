"""Optimizer loop that accumulates gradients from an ordered list of objectives each step."""

from __future__ import annotations

import json
import logging
import math
import random
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TextIO

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader

from halo.configs.script_arguments import DEFAULT_MAX_CONSECUTIVE_NONFINITE_STEPS

logger = logging.getLogger(__name__)

HISTORY_FILENAME = "train_history.jsonl"
RUN_CONFIG_FILENAME = "run_config.json"


def average_gradients(params: list[nn.Parameter]) -> None:
    """Average after all objectives. Some ranks may have no examples for an auxiliary head."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return
    used = torch.tensor([p.grad is not None for p in params], dtype=torch.int32, device=params[0].device)
    dist.all_reduce(used, op=dist.ReduceOp.MAX)
    for p, active in zip(params, used.tolist(), strict=True):
        if active:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            dist.all_reduce(p.grad)
            p.grad.div_(dist.get_world_size())


class Objective(Protocol):
    """One loss term group: draws its own batch, runs forward, and calls ``backward`` on its weighted loss."""

    name: str

    def accumulate(self, step: int) -> dict[str, float]:
        """Add this objective's gradients to the parameters and return its scalar metrics."""
        ...


@dataclass(frozen=True)
class ClipGroup:
    """Parameters clipped together to ``max_norm`` before the optimizer step."""

    name: str
    params: list[nn.Parameter]
    max_norm: float


@dataclass(frozen=True)
class LoopSchedule:
    """Step budget, cosine schedule shape, and logging cadence of one training stage."""

    max_steps: int
    warmup_steps: int
    min_lr_ratio: float
    logging_steps: int
    grad_norm_logging_steps: int


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    """Linear warmup to 1.0, then cosine decay to ``min_ratio``; ``step`` is zero-based."""
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def infinite_loader(loader: DataLoader, sampler: Any, name: str) -> Iterator[Any]:
    """Cycle a loader forever, advancing the sampler epoch so every pass reshuffles."""
    if len(loader) == 0:
        raise ValueError(
            f"DataLoader '{name}' yields 0 batches (dataset size {len(loader.dataset)} is below its batch size)."
        )
    epoch = 0
    while True:
        sampler.set_epoch(epoch)
        yield from loader
        epoch += 1


class GradNormTracker:
    """Attributes the accumulated gradient norm to the objective that added it."""

    def __init__(self, params: Sequence[nn.Parameter]) -> None:
        self._params = params
        self._accumulated_sq = 0.0
        self.contributions: dict[str, float] = {}

    def record(self, name: str) -> None:
        """Store the norm increase since the previous call under ``name``."""
        total_sq = 0.0
        for param in self._params:
            if param.grad is not None:
                total_sq += float(param.grad.detach().float().pow(2).sum().item())
        self.contributions[name] = round(math.sqrt(max(total_sq - self._accumulated_sq, 0.0)), 3)
        self._accumulated_sq = total_sq


def _overwrite_state(model: nn.Module, replacement: dict[str, torch.Tensor]) -> None:
    state = model.state_dict()
    for key, value in replacement.items():
        state[key] = value.to(device=state[key].device, dtype=state[key].dtype)
    model.load_state_dict(state, strict=True)


class StateDictEma:
    """Float32 CPU exponential moving average of the state-dict entries under ``key_prefix``."""

    def __init__(self, decay: float, *, key_prefix: str = "") -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}.")
        self.decay = decay
        self.key_prefix = key_prefix
        self.state: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for key, value in model.state_dict().items():
            if not key.startswith(self.key_prefix):
                continue
            if not value.is_floating_point():
                self.state[key] = value.detach().cpu().clone()
                continue
            current = value.detach().to(device="cpu", dtype=torch.float32)
            if key in self.state:
                self.state[key].mul_(self.decay).add_(current, alpha=1.0 - self.decay)
            else:
                self.state[key] = current.clone()

    @contextmanager
    def applied_to(self, model: nn.Module) -> Iterator[None]:
        """Swap the averaged weights into ``model`` and restore the live weights on exit."""
        if not self.state:
            raise RuntimeError("EMA holds no weights yet; update() was never called.")
        live = {key: value.detach().cpu().clone() for key, value in model.state_dict().items() if key in self.state}
        _overwrite_state(model, self.state)
        try:
            yield
        finally:
            _overwrite_state(model, live)


def _format(metrics: dict[str, Any]) -> str:
    parts = []
    for key, value in metrics.items():
        if key == "step":
            continue
        parts.append(f"{key}={value:.4g}" if isinstance(value, float) else f"{key}={value}")
    return " ".join(parts)


class ObjectiveLoop:
    """Runs ``schedule.max_steps`` optimizer steps; each step sums the gradients of all objectives in order.

    Objectives run in list order because they may share one Python RNG, so the order is part of the recipe.
    Every optimizer param group must carry a ``base_lr`` entry that the cosine schedule scales.
    """

    def __init__(
        self,
        *,
        objectives: Sequence[Objective],
        optimizer: torch.optim.Optimizer,
        clip_groups: Sequence[ClipGroup],
        schedule: LoopSchedule,
        ema: StateDictEma | None = None,
        ema_model: nn.Module | None = None,
        ema_start_step: int = 1,
        after_optimizer_step: Callable[[], None] | None = None,
        history_path: Path | None = None,
    ) -> None:
        if not objectives:
            raise ValueError("ObjectiveLoop needs at least one objective.")
        if (ema is None) != (ema_model is None):
            raise ValueError("ema and ema_model must be given together.")
        for group in optimizer.param_groups:
            if "base_lr" not in group:
                raise ValueError("Every optimizer param group needs a 'base_lr' entry for the cosine schedule.")
        self.objectives = list(objectives)
        self.optimizer = optimizer
        self.clip_groups = list(clip_groups)
        self.schedule = schedule
        self.ema = ema
        self.ema_model = ema_model
        self.ema_start_step = ema_start_step
        self.after_optimizer_step = after_optimizer_step
        self.history_path = history_path
        self._tracked_params = [param for group in self.clip_groups for param in group.params]

    def run(self) -> list[dict[str, Any]]:
        """Train to ``max_steps`` and return the per-step metric history, which is also appended to
        ``history_path`` one JSON line per step as the run goes.

        A step whose gradient norm is not finite in any clip group is not applied: weights, optimizer moments and
        the weight average stay as they were, and the schedule moves on. Raises ``FloatingPointError`` when more
        than ``DEFAULT_MAX_CONSECUTIVE_NONFINITE_STEPS`` such steps follow one another.
        """
        if self.history_path is None:
            return self._run(None)
        with self.history_path.open("w", encoding="utf-8") as history_file:
            return self._run(history_file)

    def _run(self, history_file: TextIO | None) -> list[dict[str, Any]]:
        schedule = self.schedule
        history: list[dict[str, Any]] = []
        nonfinite_streak = 0
        started = time.time()
        for step in range(1, schedule.max_steps + 1):
            step_started = time.time()
            multiplier = cosine_lr_multiplier(
                step - 1, schedule.max_steps, schedule.warmup_steps, schedule.min_lr_ratio
            )
            for group in self.optimizer.param_groups:
                group["lr"] = group["base_lr"] * multiplier
            self.optimizer.zero_grad(set_to_none=True)

            metrics: dict[str, Any] = {"step": step, "lr": self.optimizer.param_groups[0]["lr"]}
            track_grads = step == 1 or step % schedule.grad_norm_logging_steps == 0
            tracker = GradNormTracker(self._tracked_params) if track_grads else None
            for objective in self.objectives:
                metrics.update(objective.accumulate(step))
                if tracker is not None:
                    tracker.record(objective.name)

            average_gradients(self._tracked_params)
            norms = {
                group.name: float(torch.nn.utils.clip_grad_norm_(group.params, group.max_norm).item())
                for group in self.clip_groups
            }
            metrics.update({f"grad_norm_{name}": round(norm, 3) for name, norm in norms.items()})
            if all(math.isfinite(norm) for norm in norms.values()):
                nonfinite_streak = 0
                self.optimizer.step()
                if dist.is_initialized() and dist.get_world_size() > 1 and (step == 1 or step % 100 == 0):
                    with torch.no_grad():
                        probe = torch.stack([p.flatten()[0].float() for p in self._tracked_params])
                        ref = probe.clone()
                        dist.broadcast(ref, src=0)
                        if not torch.equal(ref, probe):
                            raise RuntimeError("Parameters diverged between dense workers")
                        logger.info("Step %s rank %s parameter probe OK", step, dist.get_rank())
                if self.after_optimizer_step is not None:
                    self.after_optimizer_step()
                if self.ema is not None and self.ema_model is not None and step >= self.ema_start_step:
                    self.ema.update(self.ema_model)
            else:
                nonfinite_streak += 1
                metrics["step_skipped"] = True
                if nonfinite_streak > DEFAULT_MAX_CONSECUTIVE_NONFINITE_STEPS:
                    raise FloatingPointError(
                        f"Steps {step - nonfinite_streak + 1}-{step} had a non-finite gradient norm (clip groups "
                        f"{norms}), more than the {DEFAULT_MAX_CONSECUTIVE_NONFINITE_STEPS} in a row that are "
                        f"skipped; the metrics of the last one were {metrics}."
                    )
                logger.warning(
                    "step=%d skipped: non-finite gradient norm %s (%d in a row, limit %d).",
                    step,
                    norms,
                    nonfinite_streak,
                    DEFAULT_MAX_CONSECUTIVE_NONFINITE_STEPS,
                )

            metrics["step_sec"] = round(time.time() - step_started, 2)
            if tracker is not None:
                metrics["objective_grad_norms"] = tracker.contributions
            history.append(metrics)
            if history_file is not None:
                history_file.write(json.dumps(metrics) + "\n")
                history_file.flush()
            if step == 1 or step % schedule.logging_steps == 0 or step == schedule.max_steps:
                logger.info(
                    "step=%d/%d (%.1fs) | %s", step, schedule.max_steps, time.time() - started, _format(metrics)
                )
        return history
