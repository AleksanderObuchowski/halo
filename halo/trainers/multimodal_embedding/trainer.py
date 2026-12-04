"""Halo-native multimodal contrastive trainer for Clipstral / Radstral (2D + 3D Video-RoPE)."""

from __future__ import annotations

import json
import logging
import math
import os
import random
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from halo.configs.multimodal_embedding import MultimodalEmbeddingConfig
from halo.trainers.multimodal_embedding.clipstral import (
    all_gather_objects_flat,
    all_gather_with_grad,
    apply_wise_ft_inplace,
    configure_processor_image_size,
    load_clipstral,
    normalize_video_uint8_to_clipstral,
    save_clipstral_checkpoint,
    sync_gradients,
)
from halo.trainers.multimodal_embedding.datasets import (
    Delta2DDataset,
    Delta3DCTDataset,
    Radiology2DDataset,
    Radiology3DCTDataset,
    collate_identity,
)
from halo.trainers.multimodal_embedding.losses import (
    CorLIPPULoss,
    RadDeltaLoss,
    VanillaInfoNCELoss,
    Video2DTo3DDistillLoss,
)

try:
    import trackio as _trackio
except ImportError:
    _trackio = None

logger = logging.getLogger(__name__)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _infinite_loader(loader: DataLoader, sampler: DistributedSampler | None, name: str) -> Iterator[Any]:
    if len(loader) == 0:
        raise ValueError(
            f"DataLoader '{name}' yielded 0 batches (dataset size {len(loader.dataset)} < batch size). "
            "Reduce per-device batch size or provide a larger dataset."
        )
    epoch = 0
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
        yield from loader
        epoch += 1


def _build_optimizer(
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

    for name, param in raw.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = param.ndim < 2 or "norm" in name.lower() or "bias" in name.lower() or "logit_scale" in name
        if name.startswith("vision_model."):
            (vision_no_decay if is_no_decay else vision_decay).append(param)
        elif name.startswith("text_model."):
            (text_no_decay if is_no_decay else text_decay).append(param)
        else:
            (head_no_decay if is_no_decay else head_decay).append(param)

    groups = [
        {"params": vision_decay, "lr": vision_lr, "weight_decay": weight_decay},
        {"params": vision_no_decay, "lr": vision_lr, "weight_decay": 0.0},
        {"params": text_decay, "lr": text_lr, "weight_decay": weight_decay},
        {"params": text_no_decay, "lr": text_lr, "weight_decay": 0.0},
        {"params": head_decay, "lr": head_lr, "weight_decay": weight_decay},
        {"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW([g for g in groups if g["params"]], betas=(0.9, 0.98), eps=1e-6)


def _cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _encode_images_grad(
    model: nn.Module,
    processor: Any,
    images: list[Any],
    device: torch.device,
) -> torch.Tensor:
    raw_pixels = processor(images=images, return_tensors="pt")["pixel_values"]
    if isinstance(raw_pixels, list):
        pixels: Any = [p.to(device, dtype=torch.bfloat16, non_blocking=True) for p in raw_pixels]
    else:
        pixels = raw_pixels.to(device, dtype=torch.bfloat16, non_blocking=True)
    return model.get_image_features(pixels)


def _encode_texts_grad(
    model: nn.Module,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    max_length: int = 256,
) -> torch.Tensor:
    toks = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return model.get_text_features(
        input_ids=toks["input_ids"].to(device, non_blocking=True),
        attention_mask=toks["attention_mask"].to(device, non_blocking=True),
    )


def _encode_video_2d_anchor_nograd(
    model: nn.Module,
    vids_norm: torch.Tensor,
    num_slices: int,
) -> torch.Tensor:
    """Compute stop-grad L2-normalized 2D slice-mean embeddings for evenly spaced CT slices."""
    bsz, t_dim, c_dim, h_dim, w_dim = vids_norm.shape
    k = min(num_slices, t_dim)
    idx = torch.linspace(0, t_dim - 1, steps=k, device=vids_norm.device).round().long()
    selected = vids_norm[:, idx].reshape(bsz * k, c_dim, h_dim, w_dim).to(torch.bfloat16)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        feats = model.get_image_features(selected)
    feats = feats.float().view(bsz, k, -1).mean(dim=1)
    return F.normalize(feats, p=2, dim=-1, eps=1e-6)


def _trackio_enabled_in_report_to(report_to: Any) -> bool:
    if report_to is None:
        return True
    if isinstance(report_to, str):
        return report_to.lower() in ("", "trackio", "all")
    items = [str(item).lower() for item in report_to]
    if not items:
        return True
    return any(item in ("trackio", "all") for item in items)


class RadstralContrastiveTrainer:
    """Distributed multi-objective contrastive trainer for Clipstral 2D+3D radiology post-training."""

    def __init__(
        self,
        config: MultimodalEmbeddingConfig,
        model_name_or_path: str,
        *,
        attn_implementation: str | None = None,
        trust_remote_code: bool = True,
    ) -> None:
        self.config = config
        self.model_name_or_path = model_name_or_path
        self.attn_implementation = attn_implementation
        self.trust_remote_code = trust_remote_code

        if dist.is_available() and dist.is_initialized():
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
            self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        else:
            self.rank = 0
            self.world_size = 1
            self.local_rank = 0
        self.is_main = self.rank == 0
        self.device = torch.device(f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu")

    def train(self) -> list[dict[str, float]]:
        """Execute the full distributed training loop and export the final checkpoint."""
        cfg = self.config
        _seed_everything(cfg.seed + self.rank)

        out_dir = Path(cfg.output_dir)
        if self.is_main:
            out_dir.mkdir(parents=True, exist_ok=True)
            logger.info(
                "Starting RadstralContrastiveTrainer | mode=%s | world_size=%d | max_steps=%d | out=%s",
                cfg.loss_mode,
                self.world_size,
                cfg.max_steps,
                out_dir,
            )

        use_trackio = (
            self.is_main
            and _trackio is not None
            and bool(cfg.trackio_project)
            and _trackio_enabled_in_report_to(cfg.report_to)
            and os.environ.get("HF_HUB_OFFLINE") != "1"
        )
        if use_trackio:
            run_name = cfg.trackio_run or out_dir.name
            _trackio.init(
                project=cfg.trackio_project,
                name=run_name,
                group=cfg.loss_mode,
                config={
                    "model_name_or_path": self.model_name_or_path,
                    "init_checkpoint": cfg.init_checkpoint,
                    "loss_mode": cfg.loss_mode,
                    "max_steps": cfg.max_steps,
                    "image_size": cfg.image_size,
                    "world_size": self.world_size,
                    "per_device_train_batch_size": cfg.per_device_train_batch_size,
                    "vision_lr": cfg.vision_lr,
                    "text_lr": cfg.text_lr,
                    "head_lr": cfg.head_lr,
                },
                auto_log_gpu=True,
            )

        load_source = cfg.init_checkpoint or self.model_name_or_path
        model, tokenizer, processor = load_clipstral(
            load_source,
            tokenizer_source=self.model_name_or_path,
            device=self.device,
            gradient_checkpointing=cfg.gradient_checkpointing,
            fp32_master_weights=True,
            attn_implementation=self.attn_implementation,
            trust_remote_code=self.trust_remote_code,
        )
        configure_processor_image_size(processor, cfg.image_size)
        model.train()
        raw_model = model.module if hasattr(model, "module") else model

        optimizer = _build_optimizer(model, cfg.vision_lr, cfg.text_lr, cfg.head_lr, cfg.weight_decay)
        base_lrs = [group["lr"] for group in optimizer.param_groups]

        data_2d_dir = Path(cfg.data_2d_dir)
        ds_2d = Radiology2DDataset(
            data_2d_dir,
            "train.jsonl",
            short_text_prob=cfg.short_text_prob,
            image_size=cfg.image_size,
        )
        samp_2d = (
            DistributedSampler(
                ds_2d, num_replicas=self.world_size, rank=self.rank, shuffle=True, drop_last=True, seed=cfg.seed
            )
            if self.world_size > 1
            else None
        )
        dl_2d = DataLoader(
            ds_2d,
            batch_size=cfg.per_device_train_batch_size,
            shuffle=(samp_2d is None),
            sampler=samp_2d,
            num_workers=cfg.dataloader_num_workers,
            collate_fn=collate_identity,
            drop_last=True,
            pin_memory=False,
        )
        it_2d = _infinite_loader(dl_2d, samp_2d, "2d_train")

        it_delta_2d: Iterator[Any] | None = None
        if cfg.loss_mode in ("radstral_2d", "radstral_joint"):
            ds_delta = Delta2DDataset(data_2d_dir, "train_delta_pairs.jsonl", image_size=cfg.image_size)
            samp_delta = (
                DistributedSampler(
                    ds_delta, num_replicas=self.world_size, rank=self.rank, shuffle=True, drop_last=True, seed=cfg.seed
                )
                if self.world_size > 1
                else None
            )
            delta_workers = max(2, cfg.dataloader_num_workers // 2) if cfg.dataloader_num_workers > 0 else 0
            dl_delta = DataLoader(
                ds_delta,
                batch_size=cfg.batch_size_delta,
                shuffle=(samp_delta is None),
                sampler=samp_delta,
                num_workers=delta_workers,
                collate_fn=collate_identity,
                drop_last=True,
            )
            it_delta_2d = _infinite_loader(dl_delta, samp_delta, "2d_delta")

        it_3d: Iterator[Any] | None = None
        it_delta_3d: Iterator[Any] | None = None
        if cfg.loss_mode == "radstral_joint" and cfg.data_3d_dir:
            data_3d_dir = Path(cfg.data_3d_dir)
            ds_3d = Radiology3DCTDataset(data_3d_dir, "train.jsonl", short_text_prob=cfg.short_text_prob_3d)
            samp_3d = (
                DistributedSampler(
                    ds_3d, num_replicas=self.world_size, rank=self.rank, shuffle=True, drop_last=True, seed=cfg.seed
                )
                if self.world_size > 1
                else None
            )
            workers_3d = min(2, cfg.dataloader_num_workers)
            dl_3d = DataLoader(
                ds_3d,
                batch_size=cfg.batch_size_3d,
                shuffle=(samp_3d is None),
                sampler=samp_3d,
                num_workers=workers_3d,
                collate_fn=collate_identity,
                drop_last=True,
            )
            it_3d = _infinite_loader(dl_3d, samp_3d, "3d_train")

            delta_3d_path = data_3d_dir / "train_delta_3d.jsonl"
            if delta_3d_path.exists() and cfg.ct3d_delta_weight > 0.0:
                ds_d3 = Delta3DCTDataset(data_3d_dir, "train_delta_3d.jsonl")
                samp_d3 = (
                    DistributedSampler(
                        ds_d3,
                        num_replicas=self.world_size,
                        rank=self.rank,
                        shuffle=True,
                        drop_last=True,
                        seed=cfg.seed,
                    )
                    if self.world_size > 1
                    else None
                )
                dl_d3 = DataLoader(
                    ds_d3,
                    batch_size=cfg.batch_size_delta_3d,
                    shuffle=(samp_d3 is None),
                    sampler=samp_d3,
                    num_workers=workers_3d,
                    collate_fn=collate_identity,
                    drop_last=True,
                )
                it_delta_3d = _infinite_loader(dl_d3, samp_d3, "3d_delta")

        loss_vanilla = VanillaInfoNCELoss()
        loss_corlip = CorLIPPULoss(
            pu_unknown_weight=cfg.pu_unknown_weight,
            normal_compat=cfg.normal_compat,
            hard_neg_weight=cfg.hard_neg_weight,
            hard_neg_margin=cfg.hard_neg_margin,
            soft_target_alpha=cfg.soft_target_alpha,
        )
        loss_delta = RadDeltaLoss(
            delta_margin=cfg.delta_margin,
            cir_weight=cfg.cir_weight,
            dir_weight=cfg.dir_weight,
            cir_beta=cfg.cir_beta,
            max_delta_scale=cfg.max_delta_scale,
        )
        loss_distill = Video2DTo3DDistillLoss()

        total_steps = cfg.max_steps
        warmup_steps = cfg.warmup_steps
        grad_accum = cfg.gradient_accumulation_steps
        log_every = max(1, int(cfg.logging_steps))
        save_every = int(cfg.save_steps) if cfg.save_steps and cfg.save_steps > 0 else 0
        max_grad_norm = float(cfg.max_grad_norm) if cfg.max_grad_norm is not None else 0.0

        history: list[dict[str, float]] = []
        last_loss_3d = 0.0
        t_start = time.time()

        for step in range(total_steps):
            lr_mult = _cosine_lr_multiplier(step, total_steps, warmup_steps)
            for group, base_lr in zip(optimizer.param_groups, base_lrs, strict=True):
                group["lr"] = base_lr * lr_mult

            optimizer.zero_grad(set_to_none=True)
            step_metrics: dict[str, float] = {}
            accum_loss_val = 0.0

            for _ in range(grad_accum):
                batch_2d = next(it_2d)
                imgs = [x["image"] for x in batch_2d]
                txts = [x["text"] for x in batch_2d]
                metas = [x["meta"] for x in batch_2d]
                hns = [x["hard_neg_text"] for x in batch_2d]

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    vis_e = _encode_images_grad(raw_model, processor, imgs, self.device)
                    if cfg.loss_mode == "vanilla_infonce":
                        txt_e = _encode_texts_grad(raw_model, tokenizer, txts, self.device)
                        hn_e_local = None
                        hn_mask_local = None
                    else:
                        hn_mask_local = torch.tensor([bool(t) for t in hns], device=self.device, dtype=torch.bool)
                        filled_hns = [t if t else txts[i] for i, t in enumerate(hns)]
                        both_e = _encode_texts_grad(raw_model, tokenizer, txts + filled_hns, self.device)
                        txt_e, hn_e_local = both_e.chunk(2, dim=0)

                vis_all = all_gather_with_grad(vis_e)
                txt_all = all_gather_with_grad(txt_e)
                if cfg.loss_mode == "vanilla_infonce":
                    l_2d, m_2d = loss_vanilla(vis_all, txt_all, raw_model.logit_scale)
                else:
                    metas_all = all_gather_objects_flat(metas)
                    hn_all = all_gather_with_grad(hn_e_local)
                    hn_mask_all = all_gather_with_grad(hn_mask_local.long()).bool()
                    l_2d, m_2d = loss_corlip(
                        vis_all,
                        txt_all,
                        raw_model.logit_scale,
                        metas_all,
                        hard_neg_embeds=hn_all,
                        hard_neg_mask=hn_mask_all,
                    )
                accum_loss_val += l_2d.item() / grad_accum
                (l_2d / grad_accum).backward()
                step_metrics.update(m_2d)

                if it_delta_2d is not None:
                    b_del = next(it_delta_2d)
                    imgs_a = [x["image_a"] for x in b_del]
                    imgs_b = [x["image_b"] for x in b_del]
                    t_ab = [x["delta_text_ab"] for x in b_del]
                    t_ba = [x["delta_text_ba"] for x in b_del]
                    d_keys = [x["delta_key"] for x in b_del]

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        e_ab = _encode_images_grad(raw_model, processor, imgs_a + imgs_b, self.device)
                        e_a, e_b = e_ab.chunk(2, dim=0)
                        e_tab_tba = _encode_texts_grad(raw_model, tokenizer, t_ab + t_ba, self.device)
                        e_tab, e_tba = e_tab_tba.chunk(2, dim=0)

                    l_del, m_del = loss_delta(
                        all_gather_with_grad(e_a),
                        all_gather_with_grad(e_b),
                        all_gather_with_grad(e_tab),
                        all_gather_with_grad(e_tba),
                        raw_model.logit_scale,
                        all_gather_objects_flat(d_keys),
                    )
                    w_del = cfg.delta_weight * l_del
                    accum_loss_val += w_del.item() / grad_accum
                    (w_del / grad_accum).backward()
                    step_metrics.update(m_del)

                if it_3d is not None and (step % cfg.ct3d_every == 0):
                    b_3d = next(it_3d)
                    vids = torch.stack([x["frames"] for x in b_3d], dim=0).to(self.device, non_blocking=True)
                    vids_norm = normalize_video_uint8_to_clipstral(vids)
                    t3 = [x["text"] for x in b_3d]
                    m3 = [x["meta"] for x in b_3d]
                    hn3 = [x["hard_neg_text"] for x in b_3d]

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        vid_e = raw_model.get_video_features(vids_norm.to(torch.bfloat16))
                        hn3_mask_local = torch.tensor([bool(t) for t in hn3], device=self.device, dtype=torch.bool)
                        filled_hn3 = [t if t else t3[i] for i, t in enumerate(hn3)]
                        both_t3 = _encode_texts_grad(
                            raw_model, tokenizer, t3 + filled_hn3, self.device, max_length=512
                        )
                        txt3_e, hn3_e_local = both_t3.chunk(2, dim=0)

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
                    loss_3d_block = cfg.ct3d_weight * l_3d
                    last_loss_3d = l_3d.item()
                    step_metrics["loss_3d"] = last_loss_3d
                    step_metrics["acc_3d"] = m_3d["batch_acc"]

                    if cfg.ct3d_distill_weight > 0.0:
                        anchor_2d = _encode_video_2d_anchor_nograd(raw_model, vids_norm, cfg.ct3d_distill_slices)
                        l_dist, m_dist = loss_distill(vid_e, anchor_2d)
                        loss_3d_block = loss_3d_block + cfg.ct3d_distill_weight * l_dist
                        step_metrics.update(m_dist)

                    accum_loss_val += loss_3d_block.item() / grad_accum
                    (loss_3d_block / grad_accum).backward()

                    if it_delta_3d is not None:
                        bd3 = next(it_delta_3d)
                        va3 = normalize_video_uint8_to_clipstral(
                            torch.stack([x["frames_a"] for x in bd3], dim=0).to(self.device, non_blocking=True)
                        )
                        vb3 = normalize_video_uint8_to_clipstral(
                            torch.stack([x["frames_b"] for x in bd3], dim=0).to(self.device, non_blocking=True)
                        )
                        tab3 = [x["delta_text_ab"] for x in bd3]
                        tba3 = [x["delta_text_ba"] for x in bd3]
                        dk3 = [x["delta_key"] for x in bd3]

                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            ea3 = raw_model.get_video_features(va3.to(torch.bfloat16))
                            eb3 = raw_model.get_video_features(vb3.to(torch.bfloat16))
                            et3 = _encode_texts_grad(raw_model, tokenizer, tab3 + tba3, self.device)
                            et3_ab, et3_ba = et3.chunk(2, dim=0)

                        l_d3, m_d3 = loss_delta(
                            all_gather_with_grad(ea3),
                            all_gather_with_grad(eb3),
                            all_gather_with_grad(et3_ab),
                            all_gather_with_grad(et3_ba),
                            raw_model.logit_scale,
                            all_gather_objects_flat(dk3),
                        )
                        w_d3 = cfg.ct3d_delta_weight * l_d3
                        accum_loss_val += w_d3.item() / grad_accum
                        (w_d3 / grad_accum).backward()
                        step_metrics["loss_delta_3d"] = l_d3.item()
                        step_metrics["delta3d_dir_acc"] = m_d3["delta_dir_acc"]

            sync_gradients(model)
            if max_grad_norm > 0.0:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm).item()
            else:
                sq = [p.grad.detach().float().pow(2).sum() for p in model.parameters() if p.grad is not None]
                grad_norm = torch.stack(sq).sum().sqrt().item() if sq else 0.0
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f"Non-finite gradient norm at step {step + 1}")
            optimizer.step()

            with torch.no_grad():
                raw_model.logit_scale.clamp_(min=0.0, max=math.log(100.0))

            step_metrics["total_loss"] = accum_loss_val
            step_metrics["grad_norm"] = grad_norm
            step_metrics["lr_vision"] = optimizer.param_groups[0]["lr"]
            step_metrics["step"] = float(step + 1)

            if use_trackio and _trackio is not None:
                payload = {
                    f"train/{k}": float(v)
                    for k, v in step_metrics.items()
                    if k != "step" and isinstance(v, (int, float))
                }
                _trackio.log(payload, step=step + 1)

            if self.is_main and ((step + 1) % log_every == 0 or step == 0 or step + 1 == total_steps):
                elapsed = time.time() - t_start
                history.append(dict(step_metrics))
                logger.info(
                    "step %4d/%d (%.1fs) | loss=%.4f | acc=%.3f | gnorm=%.2f | scale=%.1f | dDir=%.3f | 3D=%.3f",
                    step + 1,
                    total_steps,
                    elapsed,
                    step_metrics["total_loss"],
                    step_metrics.get("batch_acc", 0.0),
                    grad_norm,
                    step_metrics.get("logit_scale", 0.0),
                    step_metrics.get("delta_dir_acc", 0.0),
                    step_metrics.get("loss_3d", last_loss_3d),
                )

            if self.is_main and save_every > 0 and (step + 1) % save_every == 0 and (step + 1) < total_steps:
                ckpt_dir = out_dir / f"checkpoint-{step + 1}"
                save_clipstral_checkpoint(
                    model,
                    ckpt_dir,
                    tokenizer=tokenizer,
                    processor=processor,
                    extra_state={"step": step + 1, "loss_mode": cfg.loss_mode},
                )

        if self.is_main:
            save_clipstral_checkpoint(
                model,
                out_dir / "checkpoint_final",
                tokenizer=tokenizer,
                processor=processor,
                extra_state={"step": total_steps, "loss_mode": cfg.loss_mode, "model_name": self.model_name_or_path},
            )
            (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

            if cfg.wise_ft_alpha is not None:
                base_model, _, _ = load_clipstral(
                    self.model_name_or_path,
                    device="cpu",
                    gradient_checkpointing=False,
                    fp32_master_weights=True,
                    trust_remote_code=self.trust_remote_code,
                )
                apply_wise_ft_inplace(raw_model, base_model.state_dict(), cfg.wise_ft_alpha)
                del base_model
                tag = f"checkpoint_wise_{cfg.wise_ft_alpha:.2f}".replace(".", "")
                save_clipstral_checkpoint(
                    model,
                    out_dir / tag,
                    tokenizer=tokenizer,
                    processor=processor,
                    extra_state={"step": total_steps, "wise_ft_alpha": cfg.wise_ft_alpha},
                )
                logger.info("Exported WiSE-FT (alpha=%.2f) checkpoint to %s", cfg.wise_ft_alpha, out_dir / tag)

            logger.info("Finished RadstralContrastiveTrainer in %.1fs -> %s", time.time() - t_start, out_dir)
            if use_trackio and _trackio is not None:
                _trackio.finish()

        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        return history
