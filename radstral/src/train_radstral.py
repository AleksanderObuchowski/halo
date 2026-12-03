"""Radstral Pilot Contrastive Trainer (supports 1-GPU or multi-GPU torchrun DDP).

Ablation modes:
  - vanilla_infonce: standard CLIP/Clipstral InfoNCE on 2D radiology
  - corlip_pu: CorLIP assertion-compatibility soft targets + PU partial-ontology masking +
               counterfactual hard negatives + dual short/long text supervision
  - radstral_2d: corlip_pu + RadDelta (pairwise visual difference alignment + directional
                 antisymmetry + Composed Image Retrieval loss)
  - radstral_joint: radstral_2d + joint 3D Chest CT (16-slice multi-window HU) training via
                    Clipstral's native 3D RoPE temporal encoder + 3D RadDelta loss

Key engineering safeguards (incorporating MedDecider Omni lessons):
  - FP32 master weights with bf16 autocast (prevents bf16 rounding swallowing small LR updates)
  - Non-reentrant gradient checkpointing on all vision/text/temporal TransformerBlocks
  - Tower-specific learning rates (lower vision LR, higher text/projection/temporal LR)
  - Differentiable all_gather across GPUs for large global negative pools
  - Deterministic seeding and clean HF-compatible checkpoint export
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

if len(tempfile.gettempdir()) > 40 and os.path.isdir("/tmp"):
    os.environ["TMPDIR"] = "/tmp"
    tempfile.tempdir = "/tmp"

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

torch.multiprocessing.set_sharing_strategy("file_system")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `python src/train_radstral.py`

from src.clipstral_utils import (
    CLIPSTRAL_REPO,
    all_gather_objects_flat,
    all_gather_with_grad,
    load_clipstral,
    normalize_video_uint8_to_clipstral,
    save_radstral_checkpoint,
    sync_gradients,
)
from src.losses import CorLIPPULoss, RadDeltaLoss, VanillaInfoNCELoss


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_distributed() -> tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world_size, local_rank
    return 0, 1, 0


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _format_3d_delta_texts(added: list[str], removed: list[str]) -> tuple[str, str]:
    def _join(items: list[str]) -> str:
        clean = [x.replace("_", " ").lower() for x in items]
        if len(clean) == 1:
            return clean[0]
        if len(clean) == 2:
            return f"{clean[0]} and {clean[1]}"
        return ", ".join(clean[:-1]) + f", and {clean[-1]}"

    def _describe(pos_add: list[str], pos_rem: list[str]) -> str:
        parts = []
        if pos_add:
            parts.append(f"additionally shows {_join(pos_add)}")
        if pos_rem:
            parts.append(f"no longer shows {_join(pos_rem)}")
        if not parts:
            return "Compared to the reference 3D chest CT, the target scan has similar thoracic findings."
        return f"Compared to the reference 3D chest CT, the target scan {' and '.join(parts)}."

    return _describe(added, removed), _describe(removed, added)


class Radiology2DDataset(Dataset):
    def __init__(
        self,
        data_dir: Path,
        jsonl_name: str = "train.jsonl",
        short_text_prob: float = 0.4,
        image_size: int | None = None,
    ) -> None:
        self.data_dir = data_dir
        self.rows = load_jsonl(data_dir / jsonl_name)
        self.short_text_prob = short_text_prob
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        img = Image.open(self.data_dir / r["image"]).convert("RGB")
        if self.image_size is not None and max(img.size) > self.image_size:
            img.thumbnail((self.image_size, self.image_size), Image.BICUBIC)
        use_short = bool(r.get("text_short")) and random.random() < self.short_text_prob
        text = r["text_short"] if use_short else r["text_long"]
        return {
            "image": img,
            "text": text,
            "hard_neg_text": r.get("hard_neg_text"),
            "meta": {
                "patient_id": r.get("patient_id"),
                "known_ontology": r.get("known_ontology"),
                "pos_labels": r.get("pos_labels") or [],
                "is_normal": len(r.get("pos_labels") or []) == 0 and r.get("known_ontology") in ("nih14", "ct_rate_18"),
            },
        }


class Delta2DDataset(Dataset):
    def __init__(
        self,
        data_dir: Path,
        jsonl_name: str = "train_delta_pairs.jsonl",
        image_size: int | None = None,
    ) -> None:
        self.data_dir = data_dir
        self.rows = load_jsonl(data_dir / jsonl_name)
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        img_a = Image.open(self.data_dir / r["image_a"]).convert("RGB")
        img_b = Image.open(self.data_dir / r["image_b"]).convert("RGB")
        if self.image_size is not None:
            if max(img_a.size) > self.image_size:
                img_a.thumbnail((self.image_size, self.image_size), Image.BICUBIC)
            if max(img_b.size) > self.image_size:
                img_b.thumbnail((self.image_size, self.image_size), Image.BICUBIC)
        added = sorted(r.get("added_findings") or [])
        removed = sorted(r.get("removed_findings") or [])
        return {
            "image_a": img_a,
            "image_b": img_b,
            "delta_text_ab": r["delta_text_ab"],
            "delta_text_ba": r["delta_text_ba"],
            "delta_key": f"+{','.join(added)}|-{','.join(removed)}",
        }


class Radiology3DCTDataset(Dataset):
    def __init__(self, data_dir: Path, jsonl_name: str = "train.jsonl", short_text_prob: float = 0.35) -> None:
        self.data_dir = data_dir
        self.rows = load_jsonl(data_dir / jsonl_name)
        self.short_text_prob = short_text_prob

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        frames = np.load(self.data_dir / r["volume_path"])["frames"]  # (T, 3, H, W) uint8
        use_short = bool(r.get("text_short")) and random.random() < self.short_text_prob
        text = r["text_short"] if use_short else r["text_long"]
        return {
            "frames": torch.from_numpy(frames),
            "text": text,
            "hard_neg_text": r.get("hard_neg_text"),
            "meta": {
                "patient_id": r.get("patient_id"),
                "known_ontology": r.get("known_ontology", "ct_rate_18"),
                "pos_labels": r.get("pos_labels") or [],
                "is_normal": len(r.get("pos_labels") or []) == 0,
            },
        }


class Delta3DCTDataset(Dataset):
    def __init__(self, data_dir: Path, jsonl_name: str = "train_delta_3d.jsonl") -> None:
        self.data_dir = data_dir
        self.rows = load_jsonl(data_dir / jsonl_name)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        vol_a = r.get("volume_a_path") or r["volume_a"]
        vol_b = r.get("volume_b_path") or r["volume_b"]
        fa = np.load(self.data_dir / vol_a)["frames"]
        fb = np.load(self.data_dir / vol_b)["frames"]
        added = sorted(r.get("added_labels") or r.get("added_findings") or [])
        removed = sorted(r.get("removed_labels") or r.get("removed_findings") or [])
        if "delta_text_ab" in r and "delta_text_ba" in r:
            t_ab, t_ba = r["delta_text_ab"], r["delta_text_ba"]
        else:
            t_ab, t_ba = _format_3d_delta_texts(added, removed)
        return {
            "frames_a": torch.from_numpy(fa),
            "frames_b": torch.from_numpy(fb),
            "delta_text_ab": t_ab,
            "delta_text_ba": t_ba,
            "delta_key": f"+{','.join(added)}|-{','.join(removed)}",
        }


def collate_identity(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return batch


def build_optimizer(
    model: nn.Module,
    vision_lr: float,
    text_lr: float,
    head_lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    raw = model.module if hasattr(model, "module") else model
    vision_decay, vision_no_decay = [], []
    text_decay, text_no_decay = [], []
    head_decay, head_no_decay = [], []

    for name, p in raw.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = p.ndim < 2 or "norm" in name or "bias" in name or "logit_scale" in name
        if any(k in name for k in ("visual_projection", "text_projection", "temporal_encoder", "logit_scale")):
            (head_no_decay if is_no_decay else head_decay).append(p)
        elif name.startswith("vision_model."):
            (vision_no_decay if is_no_decay else vision_decay).append(p)
        else:
            (text_no_decay if is_no_decay else text_decay).append(p)

    groups = [
        {"params": vision_decay, "lr": vision_lr, "weight_decay": weight_decay},
        {"params": vision_no_decay, "lr": vision_lr, "weight_decay": 0.0},
        {"params": text_decay, "lr": text_lr, "weight_decay": weight_decay},
        {"params": text_no_decay, "lr": text_lr, "weight_decay": 0.0},
        {"params": head_decay, "lr": head_lr, "weight_decay": weight_decay},
        {"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0},
    ]
    groups = [g for g in groups if len(g["params"]) > 0]
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)


def cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def preprocess_2d_batch(processor, images: list[Any], image_size: int, device: torch.device) -> torch.Tensor | list[torch.Tensor]:
    # Fast path: DataLoader workers already produced (C, H, W) tensors via processor
    if images and isinstance(images[0], torch.Tensor):
        shapes = {t.shape for t in images}
        if len(shapes) == 1:
            return torch.stack(images, dim=0).to(device=device, dtype=torch.bfloat16, non_blocking=True)
        return [t.to(device=device, dtype=torch.bfloat16, non_blocking=True) for t in images]
    # Fallback for raw PIL images (e.g., unit tests)
    processor.size = image_size
    pv = processor(images)["pixel_values"]
    if isinstance(pv, list):
        return [p.to(device=device, dtype=torch.bfloat16, non_blocking=True) for p in pv]
    return pv.to(device=device, dtype=torch.bfloat16, non_blocking=True)


def encode_texts_grad(
    raw_model: nn.Module,
    tokenizer,
    texts: list[str],
    device: torch.device,
    max_length: int = 384,
) -> torch.Tensor:
    tok = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return raw_model.get_text_features(
        tok.input_ids.to(device, non_blocking=True),
        tok.attention_mask.to(device, non_blocking=True),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Radstral pilot contrastive trainer")
    parser.add_argument("--mode", choices=["vanilla_infonce", "corlip_pu", "radstral_2d", "radstral_joint"], required=True)
    parser.add_argument("--data_2d", type=str, default="data/pilot_2d")
    parser.add_argument("--data_3d", type=str, default="data/pilot_3d_ct")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch_size_2d", type=int, default=64)
    parser.add_argument("--batch_size_delta", type=int, default=24)
    parser.add_argument("--batch_size_3d", type=int, default=8)
    parser.add_argument("--batch_size_delta_3d", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--image_size", type=int, default=448)
    parser.add_argument("--vision_lr", type=float, default=1.2e-5)
    parser.add_argument("--text_lr", type=float, default=2.5e-5)
    parser.add_argument("--head_lr", type=float, default=5.0e-5)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--warmup_steps", type=int, default=40)
    parser.add_argument("--delta_weight", type=float, default=0.5)
    parser.add_argument("--ct3d_every", type=int, default=2)
    parser.add_argument("--ct3d_weight", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--trackio_project", type=str, default="radstral-pilot")
    parser.add_argument("--trackio_run", type=str, default=None)
    parser.add_argument("--no_trackio", action="store_true")
    args = parser.parse_args()

    rank, world_size, local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")
    seed_everything(args.seed + rank)
    is_main = rank == 0

    use_trackio = False
    trackio_mod = None
    if is_main:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        print(f"[Radstral] mode={args.mode} | world_size={world_size} | steps={args.steps} | out={args.output_dir}")
        if not args.no_trackio and args.trackio_project and os.environ.get("HF_HUB_OFFLINE") != "1":
            try:
                import trackio as _trackio

                run_name = args.trackio_run or Path(args.output_dir).name
                _trackio.init(
                    project=args.trackio_project,
                    name=run_name,
                    group=args.mode,
                    config={**vars(args), "world_size": world_size},
                    auto_log_gpu=True,
                )
                trackio_mod = _trackio
                use_trackio = True
                print(f"[Radstral] trackio initialized: project={args.trackio_project} run={run_name}", flush=True)
            except Exception as exc:
                print(f"[Radstral] trackio init skipped ({exc})", flush=True)

    # Load Clipstral with FP32 master weights + gradient checkpointing on all TransformerBlocks
    model, tokenizer, processor = load_clipstral(
        CLIPSTRAL_REPO,
        device=device,
        gradient_checkpointing=True,
        fp32_master_weights=True,
    )
    model.train()

    raw_model = model.module if hasattr(model, "module") else model

    optimizer = build_optimizer(model, args.vision_lr, args.text_lr, args.head_lr, args.weight_decay)
    base_lrs = [g["lr"] for g in optimizer.param_groups]

    # Datasets & loaders (pure-PIL pre-resize inside DataLoader workers; fair short/long text mix for all modes)
    data_2d_dir = Path(args.data_2d)
    ds_2d = Radiology2DDataset(
        data_2d_dir,
        "train.jsonl",
        short_text_prob=0.4,
        image_size=args.image_size,
    )
    samp_2d = (
        DistributedSampler(ds_2d, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True, seed=args.seed)
        if world_size > 1
        else None
    )
    dl_2d = DataLoader(
        ds_2d,
        batch_size=args.batch_size_2d,
        shuffle=(samp_2d is None),
        sampler=samp_2d,
        num_workers=args.num_workers,
        collate_fn=collate_identity,
        drop_last=True,
        pin_memory=False,
    )

    use_delta_2d = args.mode in ("radstral_2d", "radstral_joint")
    dl_delta_2d = None
    samp_delta_2d = None
    if use_delta_2d:
        ds_delta = Delta2DDataset(
            data_2d_dir,
            "train_delta_pairs.jsonl",
            image_size=args.image_size,
        )
        samp_delta_2d = (
            DistributedSampler(ds_delta, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True, seed=args.seed)
            if world_size > 1
            else None
        )
        delta_workers = max(2, args.num_workers // 2) if args.num_workers > 0 else 0
        dl_delta_2d = DataLoader(
            ds_delta,
            batch_size=args.batch_size_delta,
            shuffle=(samp_delta_2d is None),
            sampler=samp_delta_2d,
            num_workers=delta_workers,
            collate_fn=collate_identity,
            drop_last=True,
        )

    use_3d = args.mode == "radstral_joint"
    if use_3d and not (Path(args.data_3d) / "train.jsonl").exists():
        raise FileNotFoundError(f"radstral_joint needs {args.data_3d}/train.jsonl")
    dl_3d = None
    samp_3d = None
    dl_delta_3d = None
    samp_delta_3d = None
    if use_3d:
        data_3d_dir = Path(args.data_3d)
        ds_3d = Radiology3DCTDataset(data_3d_dir, "train.jsonl")
        samp_3d = (
            DistributedSampler(ds_3d, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True, seed=args.seed)
            if world_size > 1
            else None
        )
        workers_3d = min(2, args.num_workers)
        dl_3d = DataLoader(
            ds_3d,
            batch_size=args.batch_size_3d,
            shuffle=(samp_3d is None),
            sampler=samp_3d,
            num_workers=workers_3d,
            collate_fn=collate_identity,
            drop_last=True,
        )
        if (data_3d_dir / "train_delta_3d.jsonl").exists():
            ds_d3 = Delta3DCTDataset(data_3d_dir, "train_delta_3d.jsonl")
            samp_delta_3d = (
                DistributedSampler(ds_d3, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True, seed=args.seed)
                if world_size > 1
                else None
            )
            dl_delta_3d = DataLoader(
                ds_d3,
                batch_size=args.batch_size_delta_3d,
                shuffle=(samp_delta_3d is None),
                sampler=samp_delta_3d,
                num_workers=workers_3d,
                collate_fn=collate_identity,
                drop_last=True,
            )

    # Loss functions
    loss_vanilla = VanillaInfoNCELoss()
    loss_corlip = CorLIPPULoss()
    loss_delta = RadDeltaLoss()

    def _infinite_loader(dl, sampler):
        if len(dl) == 0:
            raise ValueError(f"{type(dl.dataset).__name__}: {len(dl.dataset)} rows is fewer than one batch per rank")
        epoch = 0
        while True:
            if sampler is not None:
                sampler.set_epoch(epoch)
            for batch in dl:
                yield batch
            epoch += 1

    it_2d = _infinite_loader(dl_2d, samp_2d)
    it_delta_2d = _infinite_loader(dl_delta_2d, samp_delta_2d) if dl_delta_2d is not None else None
    it_3d = _infinite_loader(dl_3d, samp_3d) if dl_3d is not None else None
    it_delta_3d = _infinite_loader(dl_delta_3d, samp_delta_3d) if dl_delta_3d is not None else None

    history: list[dict[str, Any]] = []
    t_start = time.time()
    step_metrics: dict[str, float] = {}  # kept across steps so 3D metrics from skipped steps are still logged

    for step in range(args.steps):
        lr_mult = cosine_lr_multiplier(step, args.steps, args.warmup_steps)
        for g, base_lr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = base_lr * lr_mult

        optimizer.zero_grad(set_to_none=True)

        for _ in range(args.grad_accum):
            # --- 1. Core 2D Radiology Contrastive Step ---
            batch_2d = next(it_2d)
            imgs = [x["image"] for x in batch_2d]
            texts = [x["text"] for x in batch_2d]
            metas = [x["meta"] for x in batch_2d]
            hn_texts = [x["hard_neg_text"] for x in batch_2d]

            pv = preprocess_2d_batch(processor, imgs, args.image_size, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                img_e = raw_model.get_image_features(pv)
                hn_e_local = None
                hn_mask_local = None
                if args.mode != "vanilla_infonce":
                    valid_flags = [bool(t) for t in hn_texts]
                    hn_mask_local = torch.tensor(valid_flags, device=device, dtype=torch.bool)
                    filled_hn = [t if t else texts[i] for i, t in enumerate(hn_texts)]
                    both_txt = encode_texts_grad(raw_model, tokenizer, texts + filled_hn, device)
                    txt_e, hn_e_local = both_txt.chunk(2, dim=0)
                else:
                    txt_e = encode_texts_grad(raw_model, tokenizer, texts, device)

            # Gather across GPUs for full global negative pool
            img_all = all_gather_with_grad(img_e)
            txt_all = all_gather_with_grad(txt_e)
            if args.mode == "vanilla_infonce":
                l_main, m_main = loss_vanilla(img_all, txt_all, raw_model.logit_scale)
            else:
                metas_all = all_gather_objects_flat(metas)
                hn_all = all_gather_with_grad(hn_e_local) if hn_e_local is not None else None
                hn_mask_all = all_gather_with_grad(hn_mask_local.long()).bool() if hn_mask_local is not None else None
                l_main, m_main = loss_corlip(
                    img_all,
                    txt_all,
                    raw_model.logit_scale,
                    metas_all,
                    hard_neg_embeds=hn_all,
                    hard_neg_mask=hn_mask_all,
                )

            total_loss = l_main
            step_metrics.update(m_main)

            # --- 2. 2D RadDelta Pairwise Visual Difference Step ---
            if it_delta_2d is not None:
                b_del = next(it_delta_2d)
                imgs_a = [x["image_a"] for x in b_del]
                imgs_b = [x["image_b"] for x in b_del]
                t_ab = [x["delta_text_ab"] for x in b_del]
                t_ba = [x["delta_text_ba"] for x in b_del]
                d_keys = [x["delta_key"] for x in b_del]

                pv_ab = preprocess_2d_batch(processor, imgs_a + imgs_b, args.image_size, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    emb_ab = raw_model.get_image_features(pv_ab)
                    ea, eb = emb_ab.chunk(2, dim=0)
                    et_both = encode_texts_grad(raw_model, tokenizer, t_ab + t_ba, device)
                    et_ab, et_ba = et_both.chunk(2, dim=0)

                ea_all = all_gather_with_grad(ea)
                eb_all = all_gather_with_grad(eb)
                et_ab_all = all_gather_with_grad(et_ab)
                et_ba_all = all_gather_with_grad(et_ba)
                d_keys_all = all_gather_objects_flat(d_keys)

                l_del, m_del = loss_delta(ea_all, eb_all, et_ab_all, et_ba_all, raw_model.logit_scale, d_keys_all)
                total_loss = total_loss + args.delta_weight * l_del
                step_metrics.update(m_del)

            # --- 3. Joint 3D Chest CT Video-RoPE Step ---
            if it_3d is not None and (step % args.ct3d_every == 0):
                b_3d = next(it_3d)
                vids = torch.stack([x["frames"] for x in b_3d], dim=0).to(device, non_blocking=True)
                vids_norm = normalize_video_uint8_to_clipstral(vids)
                t3 = [x["text"] for x in b_3d]
                m3 = [x["meta"] for x in b_3d]
                hn3 = [x["hard_neg_text"] for x in b_3d]

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    vid_e = raw_model.get_video_features(vids_norm.to(torch.bfloat16))
                    txt3_e = encode_texts_grad(raw_model, tokenizer, t3, device, max_length=512)
                    hn3_mask_local = torch.tensor([bool(t) for t in hn3], device=device, dtype=torch.bool)
                    filled_hn3 = [t if t else t3[i] for i, t in enumerate(hn3)]
                    hn3_e_local = encode_texts_grad(raw_model, tokenizer, filled_hn3, device, max_length=512)

                vid_all = all_gather_with_grad(vid_e)
                txt3_all = all_gather_with_grad(txt3_e)
                m3_all = all_gather_objects_flat(m3)
                hn3_all = all_gather_with_grad(hn3_e_local)
                hn3_mask_all = all_gather_with_grad(hn3_mask_local.long()).bool()
                l_3d, m_3d = loss_corlip(
                    vid_all,
                    txt3_all,
                    raw_model.logit_scale,
                    m3_all,
                    hard_neg_embeds=hn3_all,
                    hard_neg_mask=hn3_mask_all,
                )
                total_loss = total_loss + args.ct3d_weight * l_3d
                step_metrics["loss_3d"] = l_3d.item()
                step_metrics["acc_3d"] = m_3d["batch_acc"]

                if it_delta_3d is not None:
                    bd3 = next(it_delta_3d)
                    va3 = normalize_video_uint8_to_clipstral(
                        torch.stack([x["frames_a"] for x in bd3], dim=0).to(device, non_blocking=True)
                    )
                    vb3 = normalize_video_uint8_to_clipstral(
                        torch.stack([x["frames_b"] for x in bd3], dim=0).to(device, non_blocking=True)
                    )
                    tab3 = [x["delta_text_ab"] for x in bd3]
                    tba3 = [x["delta_text_ba"] for x in bd3]
                    dk3 = [x["delta_key"] for x in bd3]

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        ea3 = raw_model.get_video_features(va3.to(torch.bfloat16))
                        eb3 = raw_model.get_video_features(vb3.to(torch.bfloat16))
                        et3 = encode_texts_grad(raw_model, tokenizer, tab3 + tba3, device)
                        et3_ab, et3_ba = et3.chunk(2, dim=0)

                    l_d3, m_d3 = loss_delta(
                        all_gather_with_grad(ea3),
                        all_gather_with_grad(eb3),
                        all_gather_with_grad(et3_ab),
                        all_gather_with_grad(et3_ba),
                        raw_model.logit_scale,
                        all_gather_objects_flat(dk3),
                    )
                    total_loss = total_loss + (args.delta_weight * 0.6) * l_d3
                    step_metrics["loss_delta_3d"] = l_d3.item()
                    step_metrics["delta3d_dir_acc"] = m_d3["delta_dir_acc"]

            (total_loss / args.grad_accum).backward()

        sync_gradients(model)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0).item()
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"non-finite gradient norm at step {step + 1}")
        optimizer.step()

        # Clamp logit scale cleanly
        with torch.no_grad():
            raw_model.logit_scale.clamp_(min=0.0, max=math.log(100.0))

        step_metrics["total_loss"] = total_loss.item()
        step_metrics["grad_norm"] = grad_norm
        step_metrics["lr_vision"] = optimizer.param_groups[0]["lr"]
        step_metrics["step"] = step + 1

        if is_main and use_trackio and trackio_mod is not None:
            log_payload = {f"train/{k}": float(v) for k, v in step_metrics.items() if k != "step" and isinstance(v, (int, float))}
            trackio_mod.log(log_payload, step=step + 1)

        if is_main and ((step + 1) % args.log_every == 0 or step == 0 or step + 1 == args.steps):
            elapsed = time.time() - t_start
            history.append(dict(step_metrics))
            extra_str = ""
            if "delta_dir_acc" in step_metrics:
                extra_str += f" | dDir={step_metrics['delta_dir_acc']:.3f} dTxt={step_metrics['delta_txt_acc']:.3f} cirR1={step_metrics['cir_batch_r1']:.3f}"
            if "loss_3d" in step_metrics:
                extra_str += f" | 3D_L={step_metrics['loss_3d']:.3f}"
            print(
                f"step {step+1:4d}/{args.steps} ({elapsed:6.1f}s) | loss={step_metrics['total_loss']:.4f} "
                f"| acc={step_metrics.get('batch_acc', 0):.3f} | gnorm={grad_norm:.2f} "
                f"| scale={step_metrics.get('logit_scale', 0):.1f}{extra_str}",
                flush=True,
            )

    if is_main:
        save_radstral_checkpoint(model, Path(args.output_dir) / "checkpoint_final", extra_state={"args": vars(args)})
        (Path(args.output_dir) / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"[Radstral] Done in {time.time() - t_start:.1f}s. Saved to {args.output_dir}/checkpoint_final")
        if use_trackio and trackio_mod is not None:
            trackio_mod.finish()

    cleanup_distributed()


if __name__ == "__main__":
    main()
