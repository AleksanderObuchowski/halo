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


def merge_radstral_soup(
    stage1_dir: Path,
    stage2_dir: Path,
    output_dir: Path,
    *,
    w_base: float = 0.15,
    w_stage1: float = 0.35,
    w_stage2: float = 0.50,
    base_repo: str = CLIPSTRAL_REPO,
) -> Path:
    if abs((w_base + w_stage1 + w_stage2) - 1.0) > 1e-6:
        raise ValueError(f"Weights must sum to 1.0, got {w_base + w_stage1 + w_stage2:.6f}")

    base_snap = Path(snapshot_download(repo_id=base_repo))
    sd_base = load_file(str(base_snap / "model.safetensors"), device="cpu")
    sd_s1 = load_file(str(stage1_dir / "model.safetensors"), device="cpu")
    sd_s2 = load_file(str(stage2_dir / "model.safetensors"), device="cpu")

    if set(sd_base.keys()) != set(sd_s1.keys()) or set(sd_base.keys()) != set(sd_s2.keys()):
        raise ValueError("State dict key mismatch between Base, Stage 1, and Stage 2 checkpoints.")

    w_temp_s2 = 1.0 - w_base
    merged: dict[str, torch.Tensor] = {}
    for key, base_t in sd_base.items():
        if not base_t.is_floating_point():
            merged[key] = sd_s2[key].to(dtype=base_t.dtype).contiguous()
            continue
        if "temporal" in key:
            acc = w_base * base_t.float() + w_temp_s2 * sd_s2[key].float()
        else:
            acc = w_base * base_t.float() + w_stage1 * sd_s1[key].float() + w_stage2 * sd_s2[key].float()
        merged[key] = acc.to(dtype=base_t.dtype).contiguous()

    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(output_dir / "model.safetensors"), metadata={"format": "pt"})
    for fname in REQUIRED_FILES:
        src = stage2_dir / fname if (stage2_dir / fname).exists() else base_snap / fname
        if src.exists():
            shutil.copy2(src, output_dir / fname)

    meta = {
        "model": "Radstral-1B",
        "base_model": base_repo,
        "merge_type": "3-way WiSE-FT Model Soup (Base + Stage 1 2D + Stage 2 Joint 2D+3D)",
        "weights_2d": {"base": w_base, "stage1": w_stage1, "stage2": w_stage2},
        "weights_temporal": {"base": w_base, "stage2": w_temp_s2},
        "num_tensors": len(merged),
        "safetensors_bytes": (output_dir / "model.safetensors").stat().st_size,
    }
    (output_dir / "radstral_release_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved Radstral-1B 3-way soup -> %s (%.2f GB)", output_dir, meta["safetensors_bytes"] / 1e9)
    return output_dir


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    parser = argparse.ArgumentParser(description="Merge Base + Stage 1 + Stage 2 into Radstral-1B WiSE-FT Model Soup")
    parser.add_argument("--stage1", type=Path, required=True)
    parser.add_argument("--stage2", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--w_base", type=float, default=0.15)
    parser.add_argument("--w_stage1", type=float, default=0.35)
    parser.add_argument("--w_stage2", type=float, default=0.50)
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
