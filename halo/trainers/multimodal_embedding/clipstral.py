"""Clipstral (Mistral-Multimodal-Embed-1B) model loading, checkpointing, distributed sync, and WiSE-FT utilities."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as ckpt_fn
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

logger = logging.getLogger(__name__)

CLIPSTRAL_REPO = "mistralai/Mistral-Multimodal-Embed-1B"
CLIPSTRAL_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIPSTRAL_STD = (0.26862954, 0.26130258, 0.27577711)


def enable_clipstral_gradient_checkpointing(model: nn.Module) -> int:
    """Wrap Clipstral vision, text, and temporal transformer blocks with non-reentrant checkpointing."""
    wrapped = 0
    block_containers = []
    for attr in ("vision_model", "text_model"):
        sub = getattr(model, attr, None)
        if sub is not None and hasattr(sub, "layers"):
            block_containers.append(sub.layers)
    temporal = getattr(model, "temporal_encoder", None)
    if temporal is not None:
        if hasattr(temporal, "layers"):
            block_containers.append(temporal.layers)
        elif hasattr(temporal, "blocks"):
            block_containers.append(temporal.blocks)

    def _wrap_block(module: nn.Module) -> None:
        if getattr(module, "_radstral_gc_wrapped", False):
            return
        orig_forward: Callable[..., Any] = module.forward

        def _ckpt_forward(*args: Any, **kwargs: Any) -> Any:
            if not module.training or not torch.is_grad_enabled():
                return orig_forward(*args, **kwargs)

            def _run(*inner_args: Any) -> Any:
                return orig_forward(*inner_args, **kwargs)

            return ckpt_fn(_run, *args, use_reentrant=False)

        module.forward = _ckpt_forward  # type: ignore[method-assign]
        module._radstral_gc_wrapped = True

    for container in block_containers:
        for module in container:
            _wrap_block(module)
            wrapped += 1
    return wrapped


def load_clipstral(
    repo_or_path: str = CLIPSTRAL_REPO,
    *,
    tokenizer_source: str | None = None,
    device: str | torch.device = "cuda",
    gradient_checkpointing: bool = False,
    fp32_master_weights: bool = True,
    attn_implementation: str | None = None,
    trust_remote_code: bool = True,
) -> tuple[nn.Module, Any, Any]:
    """Load Clipstral with optional FP32 master weights, gradient checkpointing, and SDPA validation."""
    if attn_implementation not in (None, "sdpa"):
        raise ValueError(f"Clipstral uses SDPA internally and supports only 'sdpa', got {attn_implementation!r}")
    local_only = os.environ.get("HF_HUB_OFFLINE") == "1"
    dtype = torch.float32 if fp32_master_weights else torch.bfloat16
    model = AutoModel.from_pretrained(
        repo_or_path,
        trust_remote_code=trust_remote_code,
        dtype=dtype,
        local_files_only=local_only,
    )

    src = tokenizer_source or repo_or_path
    tokenizer = AutoTokenizer.from_pretrained(src, trust_remote_code=trust_remote_code, local_files_only=local_only)
    processor = AutoImageProcessor.from_pretrained(
        src, trust_remote_code=trust_remote_code, local_files_only=local_only
    )
    if getattr(processor, "use_cv2_resize", False) and importlib.util.find_spec("cv2") is None:
        processor.use_cv2_resize = False
        logger.warning("OpenCV (cv2) not installed; falling back to torchvision bicubic resize for image processor.")
    model = model.to(device)
    if gradient_checkpointing:
        n_wrapped = enable_clipstral_gradient_checkpointing(model)
        logger.info("Enabled non-reentrant gradient checkpointing on %d Clipstral blocks.", n_wrapped)
    return model, tokenizer, processor


def configure_processor_image_size(processor: Any, image_size: int) -> None:
    """Configure an image processor's target resolution without breaking int or dict ``size`` layouts."""
    current = getattr(processor, "size", None)
    if isinstance(current, dict):
        if "longest_edge" in current:
            processor.size = {**current, "longest_edge": image_size}
        elif "shortest_edge" in current:
            processor.size = {**current, "shortest_edge": image_size}
        elif "height" in current and "width" in current:
            processor.size = {**current, "height": image_size, "width": image_size}
        else:
            processor.size = image_size
    else:
        processor.size = image_size


def encode_texts(
    model: nn.Module,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    *,
    max_length: int,
) -> torch.Tensor:
    """Tokenize ``texts`` and return the model's unnormalized text features."""
    tokens = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return model.get_text_features(
        input_ids=tokens["input_ids"].to(device, non_blocking=True),
        attention_mask=tokens["attention_mask"].to(device, non_blocking=True),
    )


def normalize_video_uint8_to_clipstral(frames_u8: torch.Tensor) -> torch.Tensor:
    """Normalize (T, 3, H, W) or (B, T, 3, H, W) uint8/float video tensors with Clipstral statistics."""
    x = frames_u8.float() / 255.0 if frames_u8.dtype == torch.uint8 else frames_u8.float()
    if x.ndim == 4:
        mean = torch.tensor(CLIPSTRAL_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        std = torch.tensor(CLIPSTRAL_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    elif x.ndim == 5:
        mean = torch.tensor(CLIPSTRAL_MEAN, device=x.device, dtype=x.dtype).view(1, 1, 3, 1, 1)
        std = torch.tensor(CLIPSTRAL_STD, device=x.device, dtype=x.dtype).view(1, 1, 3, 1, 1)
    else:
        raise ValueError(f"Expected 4D or 5D video tensor, got shape {tuple(x.shape)}")
    return (x - mean) / std


class _AllGatherWithGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, tensor: torch.Tensor) -> torch.Tensor:
        if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
            return tensor
        world_size = dist.get_world_size()
        gathered = [torch.empty_like(tensor) for _ in range(world_size)]
        dist.all_gather(gathered, tensor.contiguous())
        return torch.cat(gathered, dim=0)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
        if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
            return grad_output
        grad = grad_output.clone()
        dist.all_reduce(grad, op=dist.ReduceOp.SUM)
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        chunk = grad.shape[0] // world_size
        return grad.narrow(0, rank * chunk, chunk)


def all_gather_with_grad(tensor: torch.Tensor) -> torch.Tensor:
    """Gather tensors along dim 0 across DDP ranks while preserving exact per-rank gradients."""
    return _AllGatherWithGrad.apply(tensor)


def all_gather_objects_flat(items: list[Any]) -> list[Any]:
    """Gather per-rank metadata lists across all DDP ranks in rank order."""
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        return items
    gathered: list[list[Any] | None] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, items)
    flat: list[Any] = []
    for part in gathered:
        if part:
            flat.extend(part)
    return flat


def sync_gradients(model: nn.Module) -> None:
    """Average non-None parameter gradients across all DDP ranks without touching unused towers."""
    if not dist.is_available() or not dist.is_initialized():
        return
    world_size = dist.get_world_size()
    if world_size <= 1:
        return
    for param in model.parameters():
        if not param.requires_grad or param.grad is None:
            continue
        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
        param.grad.div_(world_size)


@torch.no_grad()
def apply_wise_ft_inplace(
    ft_model: nn.Module,
    base_state_dict: dict[str, torch.Tensor],
    alpha: float,
) -> None:
    """Interpolate model parameters in-place: theta = (1 - alpha) * theta_base + alpha * theta_ft."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    ft_keys = set(ft_model.state_dict().keys())
    base_keys = set(base_state_dict.keys())
    if ft_keys != base_keys:
        missing = sorted(ft_keys - base_keys)[:5]
        extra = sorted(base_keys - ft_keys)[:5]
        raise KeyError(f"WiSE-FT state_dict key mismatch: missing={missing}, extra={extra}")
    for name, param in ft_model.named_parameters():
        base_p = base_state_dict[name].to(device=param.device, dtype=torch.float32)
        blended = (1.0 - alpha) * base_p + alpha * param.data.float()
        param.data.copy_(blended.to(dtype=param.dtype))


def save_clipstral_checkpoint(
    model: nn.Module,
    output_dir: Path,
    *,
    tokenizer: Any | None = None,
    processor: Any | None = None,
    extra_state: dict[str, Any] | None = None,
) -> None:
    """Save a HuggingFace-compatible Clipstral checkpoint in FP32 without mutating training weights."""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = model.module if hasattr(model, "module") else model
    fp32_state = {k: v.detach().to(device="cpu", dtype=torch.float32) for k, v in raw.state_dict().items()}
    raw.save_pretrained(output_dir, state_dict=fp32_state, safe_serialization=True)
    if tokenizer is not None:
        tokenizer.save_pretrained(output_dir)
    if processor is not None:
        processor.save_pretrained(output_dir)
    if extra_state is not None:
        (output_dir / "radstral_meta.json").write_text(json.dumps(extra_state, indent=2), encoding="utf-8")
