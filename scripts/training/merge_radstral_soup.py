#!/usr/bin/env python
"""Create the final Radstral-1B 3-way WiSE-FT Model Soup checkpoint (Base + Stage 1 2D + Stage 2 Joint 2D+3D).

Because Stage 1 (`radstral-clipstral-1b-2d.yaml`) does not update Clipstral's 3D `temporal_encoder`,
temporal encoder weights are interpolated purely between Base and Stage 2, while 2D vision/text weights
combine Base (preserving general-domain capabilities), Stage 1 (peak 2D CXR), and Stage 2 (joint 2D+3D).
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

from halo.trainers.multimodal_embedding.clipstral import CLIPSTRAL_REPO

logger = logging.getLogger(__name__)

REQUIRED_FILES = (
    "config.json",
    "configuration_mistral_contrastive.py",
    "image_processing_mistral_contrastive.py",
    "image_transforms.py",
    "modeling_mistral_contrastive.py",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def _load_stage_avg(ckpt_dirs: list[Path]) -> dict[str, torch.Tensor]:
    if not ckpt_dirs:
        raise ValueError("At least one checkpoint directory is required per stage.")
    acc: dict[str, torch.Tensor] = {}
    dtypes: dict[str, torch.dtype] = {}
    for idx, d in enumerate(ckpt_dirs):
        sd = load_file(str(d / "model.safetensors"), device="cpu")
        if idx == 0:
            for k, v in sd.items():
                dtypes[k] = v.dtype
                acc[k] = v.float() if v.is_floating_point() else v.clone()
        else:
            if set(sd.keys()) != set(acc.keys()):
                raise ValueError(f"State dict key mismatch in {d}")
            for k, v in sd.items():
                if v.is_floating_point():
                    acc[k] = acc[k] + v.float()
    n = float(len(ckpt_dirs))
    return {k: (v / n).to(dtype=dtypes[k]) if v.is_floating_point() else v for k, v in acc.items()}


def _parse_dirs(spec: str | Path | list[Path]) -> list[Path]:
    if isinstance(spec, list):
        return [Path(p) for p in spec]
    if isinstance(spec, Path):
        return [spec]
    return [Path(part.strip()) for part in str(spec).split(",") if part.strip()]


def merge_radstral_soup(
    stage1_dir: Path | str | list[Path],
    stage2_dir: Path | str | list[Path],
    output_dir: Path,
    *,
    w_base: float = 0.0,
    w_stage1: float = 0.25,
    w_stage2: float = 0.75,
    base_repo: str = CLIPSTRAL_REPO,
) -> Path:
    if abs((w_base + w_stage1 + w_stage2) - 1.0) > 1e-6:
        raise ValueError(f"Weights must sum to 1.0, got {w_base + w_stage1 + w_stage2:.6f}")

    s1_dirs = _parse_dirs(stage1_dir)
    s2_dirs = _parse_dirs(stage2_dir)
    sd_s1 = _load_stage_avg(s1_dirs)
    sd_s2 = _load_stage_avg(s2_dirs)
    if set(sd_s1.keys()) != set(sd_s2.keys()):
        raise ValueError("State dict key mismatch between Stage 1 and Stage 2 checkpoints.")

    sd_base: dict[str, torch.Tensor] | None = None
    base_snap: Path | None = None
    if w_base > 0.0:
        base_snap = Path(snapshot_download(repo_id=base_repo))
        sd_base = load_file(str(base_snap / "model.safetensors"), device="cpu")
        if set(sd_base.keys()) != set(sd_s2.keys()):
            raise ValueError("State dict key mismatch between Base and Stage 2 checkpoints.")

    w_temp_s2 = 1.0 - w_base
    merged: dict[str, torch.Tensor] = {}
    for key, s2_t in sd_s2.items():
        if not s2_t.is_floating_point():
            merged[key] = s2_t.contiguous()
            continue
        if "temporal" in key:
            acc = w_temp_s2 * s2_t.float()
            if sd_base is not None:
                acc = acc + w_base * sd_base[key].float()
        else:
            acc = w_stage1 * sd_s1[key].float() + w_stage2 * s2_t.float()
            if sd_base is not None:
                acc = acc + w_base * sd_base[key].float()
        merged[key] = acc.to(dtype=s2_t.dtype).contiguous()

    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(output_dir / "model.safetensors"), metadata={"format": "pt"})
    ref_dir = s2_dirs[-1]
    for fname in REQUIRED_FILES:
        src = ref_dir / fname
        if not src.exists() and base_snap is not None:
            src = base_snap / fname
        if src.exists():
            shutil.copy2(src, output_dir / fname)

    meta = {
        "model": "Radstral-1B",
        "base_model": base_repo,
        "merge_type": "Modality-Aware 2-Stage Checkpoint Soup (Stage 1 2D + Stage 2 Joint 2D+3D)",
        "stage1_checkpoints": [str(p) for p in s1_dirs],
        "stage2_checkpoints": [str(p) for p in s2_dirs],
        "weights_2d": {"base": w_base, "stage1": w_stage1, "stage2": w_stage2},
        "weights_temporal": {"base": w_base, "stage2": w_temp_s2},
        "num_tensors": len(merged),
        "safetensors_bytes": (output_dir / "model.safetensors").stat().st_size,
    }
    (output_dir / "radstral_release_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved Radstral-1B modality-aware soup -> %s (%.2f GB)", output_dir, meta["safetensors_bytes"] / 1e9)
    return output_dir


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    parser = argparse.ArgumentParser(description="Merge Stage 1 + Stage 2 checkpoints into Radstral-1B Model Soup")
    parser.add_argument("--stage1", type=str, required=True, help="Stage-1 checkpoint dir (or comma-separated list)")
    parser.add_argument("--stage2", type=str, required=True, help="Stage-2 checkpoint dir (or comma-separated list)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--w_base", type=float, default=0.0)
    parser.add_argument("--w_stage1", type=float, default=0.25)
    parser.add_argument("--w_stage2", type=float, default=0.75)
    parser.add_argument("--base_repo", type=str, default=CLIPSTRAL_REPO)
    args = parser.parse_args()
    merge_radstral_soup(
        args.stage1,
        args.stage2,
        args.output,
        w_base=args.w_base,
        w_stage1=args.w_stage1,
        w_stage2=args.w_stage2,
        base_repo=args.base_repo,
    )


if __name__ == "__main__":
    main()
