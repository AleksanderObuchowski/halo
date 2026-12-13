"""Exact two-pass distributed GradCache for large-batch multimodal contrastive training."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Any

import torch


class _ChunkRNGState:
    """Capture and restore CPU (and optional CUDA) RNG states for deterministic two-pass re-forwarding."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.cpu_state = torch.get_rng_state()
        self.cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None

    def context(self) -> Any:
        devices = [self.device.index] if self.device.type == "cuda" else []
        return _RestoreRNG(self.cpu_state, self.cuda_state, devices, self.device)


class _RestoreRNG:
    def __init__(
        self,
        cpu_state: torch.Tensor,
        cuda_state: torch.Tensor | None,
        devices: list[int],
        device: torch.device,
    ) -> None:
        self._fork = torch.random.fork_rng(devices=devices, enabled=True)
        self._cpu_state = cpu_state
        self._cuda_state = cuda_state
        self._device = device

    def __enter__(self) -> None:
        self._fork.__enter__()
        torch.set_rng_state(self._cpu_state)
        if self._cuda_state is not None and self._device.type == "cuda":
            torch.cuda.set_rng_state(self._cuda_state, self._device)

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._fork.__exit__(exc_type, exc_val, exc_tb)


def _chunk_slices(total: int, chunk_size: int) -> list[tuple[int, int]]:
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    return [(start, min(start + chunk_size, total)) for start in range(0, total, chunk_size)]


def grad_cache_contrastive_step[TVis, TTxt](
    *,
    vis_items: Sequence[TVis],
    txt_items: Sequence[TTxt],
    encode_vis: Callable[[Sequence[TVis]], torch.Tensor],
    encode_txt: Callable[[Sequence[TTxt]], torch.Tensor],
    loss_fn: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor | None],
        tuple[torch.Tensor, dict[str, float]],
    ],
    chunk_size: int,
    device: torch.device,
    loss_scale: float = 1.0,
    hn_items: Sequence[TTxt] | None = None,
    encode_txt_pair: Callable[[Sequence[TTxt], Sequence[TTxt]], tuple[torch.Tensor, torch.Tensor]] | None = None,
    autocast_ctx: Callable[[], Any] | None = None,
) -> tuple[float, dict[str, float]]:
    """Run an exact two-pass GradCache forward/backward step for large global contrastive batches.

    Pass 1 encodes all vision and text micro-chunks under ``torch.no_grad()`` and caches only the
    low-dimensional embeddings. A detached leaf-tensor loss pass computes exact gradients with
    respect to every local embedding (compatible with distributed ``all_gather_with_grad`` and
    auxiliary prototype losses). Pass 2 re-forwards each micro-chunk with saved RNG states and
    backpropagates the cached embedding gradients via vector-Jacobian products.
    """
    n_items = len(vis_items)
    if len(txt_items) != n_items:
        raise ValueError(f"vis_items ({n_items}) and txt_items ({len(txt_items)}) must have equal length")
    if hn_items is not None and len(hn_items) != n_items:
        raise ValueError(f"hn_items ({len(hn_items)}) must match vis_items ({n_items})")
    if hn_items is not None and encode_txt_pair is None:
        raise ValueError("encode_txt_pair is required when hn_items is provided")

    slices = _chunk_slices(n_items, chunk_size)
    amp_factory = autocast_ctx if autocast_ctx is not None else nullcontext

    vis_rngs: list[_ChunkRNGState] = []
    txt_rngs: list[_ChunkRNGState] = []
    vis_cached_list: list[torch.Tensor] = []
    txt_cached_list: list[torch.Tensor] = []
    hn_cached_list: list[torch.Tensor] = []

    with torch.no_grad():
        for start, end in slices:
            vis_rngs.append(_ChunkRNGState(device))
            with amp_factory():
                v_out = encode_vis(vis_items[start:end])
            vis_cached_list.append(v_out.detach().float())

        for start, end in slices:
            txt_rngs.append(_ChunkRNGState(device))
            with amp_factory():
                if hn_items is not None and encode_txt_pair is not None:
                    t_out, h_out = encode_txt_pair(txt_items[start:end], hn_items[start:end])
                    txt_cached_list.append(t_out.detach().float())
                    hn_cached_list.append(h_out.detach().float())
                else:
                    t_out = encode_txt(txt_items[start:end])
                    txt_cached_list.append(t_out.detach().float())

    vis_leaf = torch.cat(vis_cached_list, dim=0).detach().requires_grad_(True)
    txt_leaf = torch.cat(txt_cached_list, dim=0).detach().requires_grad_(True)
    hn_leaf = torch.cat(hn_cached_list, dim=0).detach().requires_grad_(True) if hn_items is not None else None

    loss, metrics = loss_fn(vis_leaf, txt_leaf, hn_leaf)
    scaled_loss = loss * loss_scale
    scaled_loss.backward()

    vis_grad = vis_leaf.grad
    txt_grad = txt_leaf.grad
    hn_grad = hn_leaf.grad if hn_leaf is not None else None
    if vis_grad is None or txt_grad is None:
        raise RuntimeError("GradCache loss_fn did not produce gradients for vision or text embeddings")

    for (start, end), rng_state in zip(slices, vis_rngs, strict=True):
        with rng_state.context(), amp_factory():
            v_out = encode_vis(vis_items[start:end])
        v_out.float().backward(vis_grad[start:end])

    for (start, end), rng_state in zip(slices, txt_rngs, strict=True):
        with rng_state.context(), amp_factory():
            if hn_items is not None and encode_txt_pair is not None:
                t_out, h_out = encode_txt_pair(txt_items[start:end], hn_items[start:end])
                if hn_grad is not None:
                    torch.autograd.backward(
                        [t_out.float(), h_out.float()],
                        [txt_grad[start:end], hn_grad[start:end]],
                    )
                else:
                    t_out.float().backward(txt_grad[start:end])
            else:
                t_out = encode_txt(txt_items[start:end])
                t_out.float().backward(txt_grad[start:end])

    return float(scaled_loss.item()), metrics
