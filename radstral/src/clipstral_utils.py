"""Utilities for Clipstral (Mistral-Multimodal-Embed-1B):
- Gradient checkpointing injection for TransformerBlock layers (vision, text, temporal)
- Native resolution & 3D multi-window CT tensor normalization matching Clipstral preprocessing
- FP32 master-weight / mixed-precision helpers
- Differentiable multi-GPU all_gather for large-batch contrastive learning
- WiSE-FT weight-space interpolation
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

CLIPSTRAL_REPO = "mistralai/Mistral-Multimodal-Embed-1B"

# Default normalization constants from MistralContrastiveImageProcessor
CLIPSTRAL_IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIPSTRAL_IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)


def enable_clipstral_gradient_checkpointing(model: nn.Module) -> int:
    """Wrap forward of vision, text, and temporal transformer blocks with non-reentrant checkpointing.

    Clipstral's remote modeling file sets ``supports_gradient_checkpointing = False``,
    so we wrap the layer loops cleanly at the module level to enable large batches
    and 16-frame 3D CT volumetric training without OOM.
    """
    wrapped_count = 0

    def _wrap_block(block: nn.Module) -> None:
        nonlocal wrapped_count
        if getattr(block, "_radstral_gc_wrapped", False):
            return
        orig_forward = block.forward

        def _ckpt_forward(self, *args, **kwargs):
            if self.training and torch.is_grad_enabled():
                if kwargs:
                    return checkpoint(lambda *a: orig_forward(*a, **kwargs), *args, use_reentrant=False)
                return checkpoint(orig_forward, *args, use_reentrant=False)
            return orig_forward(*args, **kwargs)

        block.forward = types.MethodType(_ckpt_forward, block)
        block._radstral_gc_wrapped = True
        wrapped_count += 1

    for tower_name in ("vision_model", "text_model", "temporal_encoder"):
        tower = getattr(model, tower_name, None)
        if tower is None:
            continue
        layers = getattr(tower, "layers", None) or getattr(tower, "blocks", None)  # temporal_encoder uses .blocks
        if layers is None:
            continue
        for block in layers:
            _wrap_block(block)

    return wrapped_count


def load_clipstral(
    repo_or_path: str = CLIPSTRAL_REPO,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    gradient_checkpointing: bool = False,
    fp32_master_weights: bool = False,
) -> tuple[nn.Module, Any, Any]:
    """Load Clipstral model, tokenizer, and image processor.

    When ``fp32_master_weights=True``, weights stay in fp32 and forward runs under
    ``torch.amp.autocast('cuda', dtype=torch.bfloat16)`` so small vision-tower updates
    are never swallowed by bf16 rounding.
    """
    load_dtype = torch.float32 if fp32_master_weights else dtype
    model = AutoModel.from_pretrained(
        repo_or_path,
        trust_remote_code=True,
        dtype=load_dtype,
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(CLIPSTRAL_REPO, trust_remote_code=True)
    processor = AutoImageProcessor.from_pretrained(CLIPSTRAL_REPO, trust_remote_code=True)

    if gradient_checkpointing:
        enable_clipstral_gradient_checkpointing(model)

    return model, tokenizer, processor


def normalize_video_uint8_to_clipstral(
    frames_uint8: torch.Tensor,
    mean: tuple[float, float, float] = CLIPSTRAL_IMAGE_MEAN,
    std: tuple[float, float, float] = CLIPSTRAL_IMAGE_STD,
) -> torch.Tensor:
    """Convert uint8 tensor ``(..., 3, H, W)`` in ``[0, 255]`` to Clipstral-normalized float tensor."""
    x = frames_uint8.float() / 255.0
    m = torch.tensor(mean, device=x.device, dtype=torch.float32).view(*([1] * (x.ndim - 3)), 3, 1, 1)
    s = torch.tensor(std, device=x.device, dtype=torch.float32).view(*([1] * (x.ndim - 3)), 3, 1, 1)
    return (x - m) / s


class _AllGatherWithGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor) -> torch.Tensor:
        world_size = dist.get_world_size()
        gathered = [torch.empty_like(tensor) for _ in range(world_size)]
        dist.all_gather(gathered, tensor.contiguous())
        return torch.cat(gathered, dim=0)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        chunks = grad_output.chunk(world_size, dim=0)
        # x world_size: the global loss is computed on every rank and sync_gradients() averages.
        return chunks[rank].contiguous() * world_size


def all_gather_with_grad(tensor: torch.Tensor) -> torch.Tensor:
    """Gather tensors across distributed ranks while keeping local gradients intact."""
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return tensor
    return _AllGatherWithGrad.apply(tensor)


def sync_gradients(model: nn.Module) -> None:
    """Average gradients across ranks. Call once per optimizer step, before clipping."""
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return
    for p in model.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.div_(dist.get_world_size())


def all_gather_objects_flat(items: list[Any]) -> list[Any]:
    """Gather Python lists across distributed ranks into one flat list."""
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return items
    world_size = dist.get_world_size()
    gathered: list[list[Any]] = [None] * world_size  # type: ignore[list-item]
    dist.all_gather_object(gathered, items)
    flat: list[Any] = []
    for chunk in gathered:
        flat.extend(chunk)
    return flat


def apply_wise_ft_inplace(
    model: nn.Module,
    base_state_dict: dict[str, torch.Tensor],
    ft_state_dict: dict[str, torch.Tensor],
    alpha: float,
) -> None:
    """Set model weights in-place to ``(1 - alpha) * base + alpha * ft``."""
    missing = [n for n, _ in model.named_parameters() if n not in base_state_dict or n not in ft_state_dict]
    if missing:
        raise KeyError(f"WiSE-FT: {len(missing)} parameters missing from a state dict, e.g. {missing[:3]}")
    with torch.no_grad():
        for name, param in model.named_parameters():
            b = base_state_dict[name].to(device=param.device, dtype=torch.float32)
            f = ft_state_dict[name].to(device=param.device, dtype=torch.float32)
            param.copy_(((1.0 - alpha) * b + alpha * f).to(param.dtype))


def save_radstral_checkpoint(
    model: nn.Module,
    output_dir: str | Path,
    extra_state: dict[str, Any] | None = None,
) -> None:
    """Save fine-tuned Clipstral weights in HF-loadable format alongside optional extra heads."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = model.module if hasattr(model, "module") else model
    raw.save_pretrained(out)  # keep fp32: bf16 rounding discards part of the fine-tuning delta
    if extra_state is not None:
        torch.save(extra_state, out / "radstral_extra.pt")
