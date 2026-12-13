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
    DistributedWeightedSampler,
    Radiology2DDataset,
    Radiology3DCTDataset,
    SpatialMask2DDataset,
    collate_identity,
    compute_2d_sample_weights,
    compute_3d_sample_weights,
    compute_seg_sample_weights,
)
from halo.trainers.multimodal_embedding.gradcache import grad_cache_contrastive_step
from halo.trainers.multimodal_embedding.losses import (
    BaseAnchorDistillationLoss,
    CorLIPPULoss,
    GeometricAlignmentLoss,
    PathologyPrototypeLoss,
    RadDeltaLoss,
    SigLIPHybridLoss,
    SpatialGroundingLoss,
    VanillaInfoNCELoss,
    Video2DTo3DDistillLoss,
    sample_prototype_prompts,
    sample_seg_concept_prompts,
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


def _infinite_loader(loader: DataLoader, sampler: Any, name: str) -> Iterator[Any]:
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
        {"params": vision_decay, "lr": vision_lr, "weight_decay": weight_decay, "role": "vision"},
        {"params": vision_no_decay, "lr": vision_lr, "weight_decay": 0.0, "role": "vision"},
        {"params": text_decay, "lr": text_lr, "weight_decay": weight_decay, "role": "text"},
        {"params": text_no_decay, "lr": text_lr, "weight_decay": 0.0, "role": "text"},
        {"params": head_decay, "lr": head_lr, "weight_decay": weight_decay, "role": "head"},
        {"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0, "role": "head"},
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


def _encode_images_with_patches_grad(
    model: nn.Module,
    processor: Any,
    images: list[Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Encode uniform-size images returning (g_emb, h_norm, p_emb, gh, gw) with zero extra parameters."""
    raw_pixels = processor(images=images, return_tensors="pt")["pixel_values"]
    if isinstance(raw_pixels, list):
        pixels = torch.stack([p.squeeze(0) if p.ndim == 4 else p for p in raw_pixels], dim=0)
    else:
        pixels = raw_pixels
    pixels = pixels.to(device, dtype=torch.bfloat16, non_blocking=True)
    vm = model.vision_model
    h, gh, gw = vm.encode_patches(pixels)  # (B, L, vision_dim)
    h_norm = vm.contrastive_pre_norm(h)
    g_pooled = h_norm.amax(dim=1)
    g_emb = F.normalize(vm.visual_projection(g_pooled).float(), p=2, dim=-1, eps=1e-6)
    p_emb = F.normalize(vm.visual_projection(h_norm).float(), p=2, dim=-1, eps=1e-6)
    return g_emb, h_norm, p_emb, int(gh), int(gw)


def _load_base_anchor_cache(npz_path: str | None) -> tuple[dict[str, int], np.ndarray | None, np.ndarray | None]:
    if not npz_path:
        return {}, None, None
    data = np.load(npz_path, allow_pickle=True)
    id_key = "row_ids" if "row_ids" in data else "ids"
    vis_key = "img_embs" if "img_embs" in data else "vis_embeds"
    txt_key = "txt_embs" if "txt_embs" in data else "txt_embeds"
    ids = [str(x) for x in data[id_key].tolist()]
    vis = np.array(data[vis_key], dtype=np.float16, copy=True)
    txt = np.array(data[txt_key], dtype=np.float16, copy=True)
    id_to_idx = {rid: i for i, rid in enumerate(ids)}
    return id_to_idx, vis, txt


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
                    "grad_cache_chunk_size": cfg.grad_cache_chunk_size,
                    "proto_loss_weight": cfg.proto_loss_weight,
                    "proto_3d_loss_weight": cfg.proto_3d_loss_weight,
                    "augment_2d": cfg.augment_2d,
                    "augment_3d": cfg.augment_3d,
                    "num_frames_3d": cfg.num_frames_3d,
                    "use_weighted_sampling": cfg.use_weighted_sampling,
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
            cfg.train_2d_filename,
            short_text_prob=cfg.short_text_prob,
            image_size=cfg.image_size,
            augment=cfg.augment_2d,
            multilingual_text_prob=cfg.multilingual_text_prob,
            paraphrase_text_prob=cfg.paraphrase_text_prob,
            localized_short_prob=cfg.localized_short_prob,
            hard_neg_spatial_prob=cfg.hard_neg_spatial_prob,
            teacher_emb_path=cfg.teacher_text_emb_path,
        )
        if cfg.use_weighted_sampling:
            weights_2d = compute_2d_sample_weights(
                ds_2d.rows,
                replay_ratio=cfg.replay_ratio,
                multimodality_boost=cfg.multimodality_boost,
                rare_class_power=cfg.rare_class_power,
                rare_class_max_weight=cfg.rare_class_max_weight,
            )
            samp_2d: Any = DistributedWeightedSampler(
                weights_2d,
                num_replicas=self.world_size,
                rank=self.rank,
                seed=cfg.seed,
                global_batch_size=cfg.per_device_train_batch_size * self.world_size,
            )
        elif self.world_size > 1:
            samp_2d = DistributedSampler(
                ds_2d, num_replicas=self.world_size, rank=self.rank, shuffle=True, drop_last=True, seed=cfg.seed
            )
        else:
            samp_2d = None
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

        anchor_id_to_idx, anchor_vis_arr, anchor_txt_arr = (
            _load_base_anchor_cache(cfg.base_anchor_npz_path)
            if (cfg.base_anchor_npz_path and cfg.base_anchor_weight > 0.0)
            else ({}, None, None)
        )
        if self.is_main and anchor_id_to_idx:
            logger.info(
                "Loaded offline Base Clipstral anchor cache: %d rows from %s (weight=%.3f)",
                len(anchor_id_to_idx),
                cfg.base_anchor_npz_path,
                cfg.base_anchor_weight,
            )

        it_seg: Iterator[Any] | None = None
        seg_active = (
            bool(cfg.seg_manifest_path)
            and cfg.batch_size_seg > 0
            and (
                cfg.seg_patch_weight > 0.0
                or cfg.seg_cf_amax_weight > 0.0
                or cfg.seg_global_weight > 0.0
                or cfg.anti_sink_weight > 0.0
            )
        )
        if seg_active:
            assert cfg.seg_manifest_path is not None
            ds_seg = SpatialMask2DDataset(
                cfg.seg_manifest_path,
                image_size=cfg.image_size,
                grid_size=max(1, cfg.image_size // 28),
                augment=cfg.augment_2d,
            )
            weights_seg = compute_seg_sample_weights(ds_seg.rows, cxr_ratio=0.50)
            samp_seg: Any = DistributedWeightedSampler(
                weights_seg,
                num_replicas=self.world_size,
                rank=self.rank,
                seed=cfg.seed + 77,
                global_batch_size=cfg.batch_size_seg * self.world_size,
            )
            seg_workers = max(2, cfg.dataloader_num_workers // 2) if cfg.dataloader_num_workers > 0 else 0
            dl_seg = DataLoader(
                ds_seg,
                batch_size=cfg.batch_size_seg,
                shuffle=False,
                sampler=samp_seg,
                num_workers=seg_workers,
                collate_fn=collate_identity,
                drop_last=True,
            )
            it_seg = _infinite_loader(dl_seg, samp_seg, "2d_seg")
            if self.is_main:
                logger.info(
                    "Enabled multi-modal SpatialMask2DDataset: %d rows from %s (bsz=%d/gpu)",
                    len(ds_seg),
                    cfg.seg_manifest_path,
                    cfg.batch_size_seg,
                )

        it_delta_2d: Iterator[Any] | None = None
        if cfg.loss_mode in ("radstral_2d", "radstral_joint") and cfg.delta_weight > 0.0:
            ds_delta = Delta2DDataset(
                data_2d_dir,
                cfg.delta_pairs_filename,
                image_size=cfg.image_size,
                augment=cfg.augment_2d,
                multilingual_text_prob=cfg.multilingual_text_prob,
            )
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
            ml_prob_3d = (
                cfg.multilingual_text_prob_3d
                if cfg.multilingual_text_prob_3d is not None
                else cfg.multilingual_text_prob
            )
            para_prob_3d = (
                cfg.paraphrase_text_prob_3d if cfg.paraphrase_text_prob_3d is not None else cfg.paraphrase_text_prob
            )
            loc_prob_3d = (
                cfg.localized_short_prob_3d if cfg.localized_short_prob_3d is not None else cfg.localized_short_prob
            )
            ds_3d = Radiology3DCTDataset(
                data_3d_dir,
                cfg.train_3d_filename,
                short_text_prob=cfg.short_text_prob_3d,
                num_frames=cfg.num_frames_3d,
                augment=cfg.augment_3d,
                region_text_prob=cfg.region_text_prob_3d,
                multilingual_text_prob=ml_prob_3d,
                paraphrase_text_prob=para_prob_3d,
                localized_short_prob=loc_prob_3d,
                hard_neg_spatial_prob=cfg.hard_neg_spatial_prob,
                teacher_emb_path=cfg.teacher_text_3d_emb_path,
            )
            if cfg.use_weighted_sampling_3d:
                weights_3d = compute_3d_sample_weights(
                    ds_3d.rows,
                    mri_ratio=cfg.mri_3d_ratio,
                    abdomen_ratio=cfg.abdomen_3d_ratio,
                )
                samp_3d: Any = DistributedWeightedSampler(
                    weights_3d,
                    num_replicas=self.world_size,
                    rank=self.rank,
                    seed=cfg.seed + 31,
                    global_batch_size=cfg.batch_size_3d * self.world_size,
                )
            elif self.world_size > 1:
                samp_3d = DistributedSampler(
                    ds_3d, num_replicas=self.world_size, rank=self.rank, shuffle=True, drop_last=True, seed=cfg.seed
                )
            else:
                samp_3d = None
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

            delta_3d_path = data_3d_dir / cfg.delta_3d_pairs_filename
            if delta_3d_path.exists() and cfg.ct3d_delta_weight > 0.0:
                ds_d3 = Delta3DCTDataset(
                    data_3d_dir,
                    cfg.delta_3d_pairs_filename,
                    num_frames=cfg.num_frames_3d,
                    augment=cfg.augment_3d,
                )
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
            text_soft_alpha=cfg.text_soft_alpha,
            max_logit_scale=cfg.max_logit_scale,
        )
        loss_geom = GeometricAlignmentLoss(
            rankclip_weight=cfg.rankclip_weight,
            rankclip_temp=cfg.rankclip_temp,
            rankclip_target_temp=cfg.rankclip_target_temp,
            rankclip_label_blend=cfg.rankclip_label_blend,
            rankclip_teacher_blend=cfg.rankclip_teacher_blend,
            rankclip_tuple_blend=cfg.rankclip_tuple_blend,
            diff_iso_weight=cfg.diff_iso_weight,
            koleo_weight=cfg.koleo_weight,
            koleo_txt_weight=cfg.koleo_txt_weight,
            modgap_weight=cfg.modgap_weight,
            domain_scoped=cfg.domain_scoped_geom,
        )
        loss_geom_3d = GeometricAlignmentLoss(
            rankclip_weight=(cfg.rankclip_weight_3d if cfg.rankclip_weight_3d is not None else cfg.rankclip_weight),
            rankclip_temp=cfg.rankclip_temp,
            rankclip_target_temp=cfg.rankclip_target_temp,
            rankclip_label_blend=cfg.rankclip_label_blend,
            rankclip_teacher_blend=cfg.rankclip_teacher_blend,
            rankclip_tuple_blend=cfg.rankclip_tuple_blend,
            diff_iso_weight=cfg.diff_iso_weight,
            koleo_weight=cfg.koleo_weight,
            koleo_txt_weight=cfg.koleo_txt_weight,
            modgap_weight=(cfg.modgap_weight_3d if cfg.modgap_weight_3d is not None else cfg.modgap_weight),
            domain_scoped=False,
        )
        loss_siglip = SigLIPHybridLoss(
            scale=cfg.siglip_scale,
            bias=cfg.siglip_bias,
            pu_unknown_weight=cfg.pu_unknown_weight,
            normal_compat=cfg.normal_compat,
        )
        siglip_weight_3d = float(cfg.siglip_weight_3d) if cfg.siglip_weight_3d is not None else 0.0
        loss_siglip_3d = SigLIPHybridLoss(
            scale=cfg.siglip_scale,
            bias=(cfg.siglip_bias_3d if cfg.siglip_bias_3d is not None else cfg.siglip_bias),
            pu_unknown_weight=cfg.pu_unknown_weight,
            normal_compat=cfg.normal_compat,
        )
        loss_base_anchor = BaseAnchorDistillationLoss()
        loss_seg = SpatialGroundingLoss(
            patch_weight=cfg.seg_patch_weight,
            cf_amax_weight=cfg.seg_cf_amax_weight,
            global_weight=cfg.seg_global_weight,
            anti_sink_weight=cfg.anti_sink_weight,
        )
        loss_delta = RadDeltaLoss(
            delta_margin=cfg.delta_margin,
            cir_weight=cfg.cir_weight,
            dir_weight=cfg.dir_weight,
            cir_beta=cfg.cir_beta,
            max_delta_scale=cfg.max_delta_scale,
        )
        loss_distill = Video2DTo3DDistillLoss()
        loss_proto = PathologyPrototypeLoss(
            pos_weight_max=cfg.proto_pos_weight_max,
            pu_neg_weight=cfg.proto_pu_neg_weight,
        )
        proto_2d_ontology = (
            cfg.cxr_prototype_ontology
            if cfg.cxr_prototype_ontology is not None
            else ("cxr20" if cfg.use_extended_cxr_prototypes else "nih14")
        )

        def _amp_ctx() -> Any:
            return torch.amp.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda"))

        total_steps = cfg.max_steps
        warmup_steps = cfg.warmup_steps
        freeze_steps = min(int(cfg.freeze_backbones_warmup_steps), max(0, total_steps - 1))
        grad_accum = cfg.gradient_accumulation_steps
        log_every = max(1, int(cfg.logging_steps))
        save_every = int(cfg.save_steps) if cfg.save_steps and cfg.save_steps > 0 else 0
        max_grad_norm = float(cfg.max_grad_norm) if cfg.max_grad_norm is not None else 0.0

        history: list[dict[str, float]] = []
        last_loss_3d = 0.0
        t_start = time.time()

        for step in range(total_steps):
            in_backbone_freeze = step < freeze_steps
            head_mult = _cosine_lr_multiplier(step, total_steps, warmup_steps)
            if in_backbone_freeze:
                bb_mult = 0.0
            elif freeze_steps > 0:
                bb_mult = _cosine_lr_multiplier(step - freeze_steps, max(1, total_steps - freeze_steps), warmup_steps)
            else:
                bb_mult = head_mult
            for group, base_lr in zip(optimizer.param_groups, base_lrs, strict=True):
                mult = head_mult if group.get("role") == "head" else bb_mult
                group["lr"] = base_lr * mult

            optimizer.zero_grad(set_to_none=True)
            step_metrics: dict[str, float] = {}
            accum_loss_val = 0.0

            for accum_idx in range(grad_accum):
                batch_2d = next(it_2d)
                imgs = [x["image"] for x in batch_2d]
                txts = [x["text"] for x in batch_2d]
                metas = [x["meta"] for x in batch_2d]
                hns = [x["hard_neg_text"] for x in batch_2d]
                teacher_2d_local: torch.Tensor | None = None
                if batch_2d and batch_2d[0].get("teacher_emb") is not None:
                    teacher_2d_local = torch.stack([x["teacher_emb"] for x in batch_2d], dim=0).to(
                        self.device, non_blocking=True
                    )
                hn_mask_local = (
                    None
                    if cfg.loss_mode == "vanilla_infonce"
                    else torch.tensor([bool(t) for t in hns], device=self.device, dtype=torch.bool)
                )
                filled_hns = (
                    None if cfg.loss_mode == "vanilla_infonce" else [t if t else txts[i] for i, t in enumerate(hns)]
                )
                base_vis_local: torch.Tensor | None = None
                base_txt_local: torch.Tensor | None = None
                base_mask_local: torch.Tensor | None = None
                if anchor_vis_arr is not None and anchor_txt_arr is not None and cfg.base_anchor_weight > 0.0:
                    d_anc = int(anchor_vis_arr.shape[1])
                    bv_np = np.zeros((len(metas), d_anc), dtype=np.float32)
                    bt_np = np.zeros((len(metas), d_anc), dtype=np.float32)
                    bm_np = np.zeros(len(metas), dtype=np.bool_)
                    for bi, m in enumerate(metas):
                        rid = str(m.get("row_id") or "")
                        a_idx = anchor_id_to_idx.get(rid)
                        if a_idx is not None:
                            bv_np[bi] = anchor_vis_arr[a_idx].astype(np.float32)
                            bt_np[bi] = anchor_txt_arr[a_idx].astype(np.float32)
                            bm_np[bi] = True
                    base_vis_local = torch.from_numpy(bv_np).to(self.device, non_blocking=True)
                    base_txt_local = torch.from_numpy(bt_np).to(self.device, non_blocking=True)
                    base_mask_local = torch.from_numpy(bm_np).to(self.device, non_blocking=True)

                proto_rng = random.Random(cfg.seed + step * 1009 + accum_idx * 17)

                def _compute_2d_loss(
                    vis_local: torch.Tensor,
                    txt_local: torch.Tensor,
                    hn_local: torch.Tensor | None,
                    *,
                    _metas: list[dict[str, Any]] = metas,
                    _hn_mask_local: torch.Tensor | None = hn_mask_local,
                    _proto_rng: random.Random = proto_rng,
                    _teacher_local: torch.Tensor | None = teacher_2d_local,
                    _base_vis_local: torch.Tensor | None = base_vis_local,
                    _base_txt_local: torch.Tensor | None = base_txt_local,
                    _base_mask_local: torch.Tensor | None = base_mask_local,
                ) -> tuple[torch.Tensor, dict[str, float]]:
                    vis_all = all_gather_with_grad(vis_local)
                    txt_all = all_gather_with_grad(txt_local)
                    metas_all = (
                        all_gather_objects_flat(_metas)
                        if cfg.loss_mode != "vanilla_infonce" or cfg.proto_loss_weight > 0.0
                        else []
                    )
                    if cfg.loss_mode == "vanilla_infonce":
                        l_2d, m_2d = loss_vanilla(vis_all, txt_all, raw_model.logit_scale)
                    else:
                        assert hn_local is not None and _hn_mask_local is not None
                        hn_all = all_gather_with_grad(hn_local)
                        hn_mask_all = all_gather_with_grad(_hn_mask_local.long()).bool()
                        l_2d, m_2d = loss_corlip(
                            vis_all,
                            txt_all,
                            raw_model.logit_scale,
                            metas_all,
                            hard_neg_embeds=hn_all,
                            hard_neg_mask=hn_mask_all,
                        )
                    if cfg.proto_loss_weight > 0.0:
                        pos_p, neg_p = sample_prototype_prompts(
                            proto_2d_ontology,
                            rng=_proto_rng,
                            multilingual_prob=cfg.proto_multilingual_prob,
                        )
                        with _amp_ctx():
                            proto_all = _encode_texts_grad(
                                raw_model, tokenizer, pos_p + neg_p, self.device, max_length=64
                            )
                            p_pos, p_neg = proto_all.chunk(2, dim=0)
                        l_proto, m_proto = loss_proto(
                            vis_all,
                            p_pos,
                            p_neg,
                            raw_model.logit_scale,
                            metas_all,
                            ontology=proto_2d_ontology,
                        )
                        l_2d = l_2d + cfg.proto_loss_weight * l_proto
                        m_2d.update(m_proto)
                    if loss_geom.enabled:
                        teacher_all = all_gather_with_grad(_teacher_local) if _teacher_local is not None else None
                        l_geom, m_geom = loss_geom(
                            vis_all,
                            txt_all,
                            metas_all if metas_all else None,
                            teacher_embeds=teacher_all,
                        )
                        l_2d = l_2d + l_geom
                        m_2d.update(m_geom)
                    if cfg.siglip_weight > 0.0:
                        l_sig, m_sig = loss_siglip(
                            vis_all, txt_all, metas_all if metas_all else [{}] * vis_all.shape[0]
                        )
                        l_2d = l_2d + cfg.siglip_weight * l_sig
                        m_2d.update(m_sig)
                    if (
                        cfg.base_anchor_weight > 0.0
                        and _base_vis_local is not None
                        and _base_txt_local is not None
                        and _base_mask_local is not None
                    ):
                        bv_all = all_gather_with_grad(_base_vis_local)
                        bt_all = all_gather_with_grad(_base_txt_local)
                        bm_all = all_gather_with_grad(_base_mask_local.long()).bool()
                        l_anc, m_anc = loss_base_anchor(vis_all, txt_all, bv_all, bt_all, bm_all)
                        l_2d = l_2d + cfg.base_anchor_weight * l_anc
                        m_2d.update(m_anc)
                    return l_2d, m_2d

                use_grad_cache = 0 < cfg.grad_cache_chunk_size < len(imgs)
                if use_grad_cache:
                    vis_pix_cache: dict[tuple[int, ...], Any] = {}
                    txt_tok_cache: dict[tuple[str, ...], Any] = {}

                    def _enc_vis_chunk(
                        chunk_imgs: Any, _cache: dict[tuple[int, ...], Any] = vis_pix_cache
                    ) -> torch.Tensor:
                        key = tuple(id(im) for im in chunk_imgs)
                        raw_pixels = _cache.get(key)
                        if raw_pixels is None:
                            raw_pixels = processor(images=list(chunk_imgs), return_tensors="pt")["pixel_values"]
                            _cache[key] = raw_pixels
                        if isinstance(raw_pixels, list):
                            pixels: Any = [
                                p.to(self.device, dtype=torch.bfloat16, non_blocking=True) for p in raw_pixels
                            ]
                        else:
                            pixels = raw_pixels.to(self.device, dtype=torch.bfloat16, non_blocking=True)
                        return raw_model.get_image_features(pixels)

                    def _enc_txt_cached(
                        chunk_texts: list[str], _cache: dict[tuple[str, ...], Any] = txt_tok_cache
                    ) -> torch.Tensor:
                        key = tuple(chunk_texts)
                        toks = _cache.get(key)
                        if toks is None:
                            toks = tokenizer(
                                chunk_texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
                            )
                            _cache[key] = toks
                        return raw_model.get_text_features(
                            input_ids=toks["input_ids"].to(self.device, non_blocking=True),
                            attention_mask=toks["attention_mask"].to(self.device, non_blocking=True),
                        )

                    def _enc_txt_chunk(chunk_txts: Any, _fn: Any = _enc_txt_cached) -> torch.Tensor:
                        return _fn(list(chunk_txts))

                    def _enc_txt_hn_chunk(
                        chunk_txts: Any, chunk_hns: Any, _fn: Any = _enc_txt_cached
                    ) -> tuple[torch.Tensor, torch.Tensor]:
                        both = _fn(list(chunk_txts) + list(chunk_hns))
                        t_part, h_part = both.chunk(2, dim=0)
                        return t_part, h_part

                    gc_loss_val, m_2d = grad_cache_contrastive_step(
                        vis_items=imgs,
                        txt_items=txts,
                        hn_items=filled_hns,
                        encode_vis=_enc_vis_chunk,
                        encode_txt=_enc_txt_chunk,
                        encode_txt_pair=_enc_txt_hn_chunk if filled_hns is not None else None,
                        loss_fn=_compute_2d_loss,
                        chunk_size=cfg.grad_cache_chunk_size,
                        device=self.device,
                        loss_scale=1.0 / grad_accum,
                        autocast_ctx=_amp_ctx,
                    )
                    accum_loss_val += gc_loss_val
                    step_metrics.update(m_2d)
                else:
                    with _amp_ctx():
                        vis_e = _encode_images_grad(raw_model, processor, imgs, self.device)
                        if cfg.loss_mode == "vanilla_infonce":
                            txt_e = _encode_texts_grad(raw_model, tokenizer, txts, self.device)
                            hn_e_local = None
                        else:
                            assert filled_hns is not None
                            both_e = _encode_texts_grad(raw_model, tokenizer, txts + filled_hns, self.device)
                            txt_e, hn_e_local = both_e.chunk(2, dim=0)

                    l_2d, m_2d = _compute_2d_loss(vis_e, txt_e, hn_e_local)
                    accum_loss_val += l_2d.item() / grad_accum
                    (l_2d / grad_accum).backward()
                    step_metrics.update(m_2d)

                if it_seg is not None:
                    b_seg = next(it_seg)
                    seg_imgs = [x["image"] for x in b_seg]
                    concept_set: set[str] = set()
                    for item in b_seg:
                        concept_set.update((item.get("pos_masks") or {}).keys())
                        concept_set.update(item.get("neg_concepts") or [])
                    concept_names = sorted(concept_set)
                    if concept_names:
                        seg_prompts = sample_seg_concept_prompts(
                            concept_names,
                            rng=proto_rng,
                            multilingual_prob=cfg.proto_multilingual_prob,
                        )
                        with torch.no_grad(), _amp_ctx():
                            concept_embeds = _encode_texts_grad(
                                raw_model, tokenizer, seg_prompts, self.device, max_length=64
                            ).detach()
                        with _amp_ctx():
                            g_seg, h_seg, p_seg, gh_seg, gw_seg = _encode_images_with_patches_grad(
                                raw_model, processor, seg_imgs, self.device
                            )
                        l_seg, m_seg = loss_seg(
                            g_seg,
                            h_seg,
                            p_seg,
                            raw_model.vision_model.visual_projection.weight,
                            concept_embeds,
                            concept_names,
                            b_seg,
                            gh_seg,
                            gw_seg,
                        )
                        accum_loss_val += l_seg.item() / grad_accum
                        (l_seg / grad_accum).backward()
                        step_metrics.update(m_seg)

                if it_delta_2d is not None:
                    b_del = next(it_delta_2d)
                    imgs_a = [x["image_a"] for x in b_del]
                    imgs_b = [x["image_b"] for x in b_del]
                    ids_a = [x.get("id_a", "") for x in b_del]
                    ids_b = [x.get("id_b", "") for x in b_del]
                    t_ab = [x["delta_text_ab"] for x in b_del]
                    t_ba = [x["delta_text_ba"] for x in b_del]
                    d_keys = [x["delta_key"] for x in b_del]

                    with _amp_ctx():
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
                        ids_a=all_gather_objects_flat(ids_a),
                        ids_b=all_gather_objects_flat(ids_b),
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
                    teacher_3d_local: torch.Tensor | None = None
                    if b_3d and b_3d[0].get("teacher_emb") is not None:
                        teacher_3d_local = torch.stack([x["teacher_emb"] for x in b_3d], dim=0).to(
                            self.device, non_blocking=True
                        )

                    with _amp_ctx():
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

                    if cfg.proto_3d_loss_weight > 0.0:
                        pos_p3, neg_p3 = sample_prototype_prompts(
                            "ct_rate_18",
                            rng=proto_rng,
                            multilingual_prob=cfg.proto_multilingual_prob,
                        )
                        with _amp_ctx():
                            proto3_all = _encode_texts_grad(
                                raw_model, tokenizer, pos_p3 + neg_p3, self.device, max_length=64
                            )
                            p3_pos, p3_neg = proto3_all.chunk(2, dim=0)
                        l_p3, m_p3 = loss_proto(
                            vid_all,
                            p3_pos,
                            p3_neg,
                            raw_model.logit_scale,
                            m3_all,
                            ontology="ct_rate_18",
                        )
                        loss_3d_block = loss_3d_block + cfg.proto_3d_loss_weight * l_p3
                        step_metrics.update(m_p3)

                    if cfg.proto_3d_abdomen_weight > 0.0:
                        has_abd = any(bool(m.get("abdomen_pos_labels") or m.get("abdomen_neg_labels")) for m in m3_all)
                        if has_abd:
                            pos_pa, neg_pa = sample_prototype_prompts(
                                "abdomen_12",
                                rng=proto_rng,
                                multilingual_prob=cfg.proto_multilingual_prob,
                            )
                            with _amp_ctx():
                                proto_a_all = _encode_texts_grad(
                                    raw_model, tokenizer, pos_pa + neg_pa, self.device, max_length=64
                                )
                                pa_pos, pa_neg = proto_a_all.chunk(2, dim=0)
                            l_pa, m_pa = loss_proto(
                                vid_all,
                                pa_pos,
                                pa_neg,
                                raw_model.logit_scale,
                                m3_all,
                                ontology="abdomen_12",
                            )
                            loss_3d_block = loss_3d_block + cfg.proto_3d_abdomen_weight * l_pa
                            step_metrics.update(m_pa)

                        has_mri = any(bool(m.get("mri_pos_labels") or m.get("mri_neg_labels")) for m in m3_all)
                        if has_mri:
                            pos_pm, neg_pm = sample_prototype_prompts(
                                "mri_organ",
                                rng=proto_rng,
                                multilingual_prob=cfg.proto_multilingual_prob,
                            )
                            with _amp_ctx():
                                proto_m_all = _encode_texts_grad(
                                    raw_model, tokenizer, pos_pm + neg_pm, self.device, max_length=64
                                )
                                pm_pos, pm_neg = proto_m_all.chunk(2, dim=0)
                            l_pm, m_pm = loss_proto(
                                vid_all,
                                pm_pos,
                                pm_neg,
                                raw_model.logit_scale,
                                m3_all,
                                ontology="mri_organ",
                            )
                            loss_3d_block = loss_3d_block + cfg.proto_3d_abdomen_weight * l_pm
                            step_metrics.update(m_pm)

                    if cfg.ct3d_distill_weight > 0.0:
                        anchor_2d = _encode_video_2d_anchor_nograd(raw_model, vids_norm, cfg.ct3d_distill_slices)
                        l_dist, m_dist = loss_distill(vid_e, anchor_2d)
                        loss_3d_block = loss_3d_block + cfg.ct3d_distill_weight * l_dist
                        step_metrics.update(m_dist)

                    if loss_geom_3d.enabled:
                        teacher_3d_all = (
                            all_gather_with_grad(teacher_3d_local) if teacher_3d_local is not None else None
                        )
                        l_g3, m_g3 = loss_geom_3d(vid_all, txt3_all, m3_all, teacher_embeds=teacher_3d_all)
                        loss_3d_block = loss_3d_block + cfg.ct3d_weight * l_g3
                        step_metrics.update({f"{k}_3d": v for k, v in m_g3.items()})

                    if siglip_weight_3d > 0.0:
                        l_sig3, m_sig3 = loss_siglip_3d(vid_all, txt3_all, m3_all)
                        loss_3d_block = loss_3d_block + siglip_weight_3d * l_sig3
                        step_metrics["loss_siglip_3d"] = m_sig3["loss_siglip"]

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
                        ids3_a = [x.get("id_a", "") for x in bd3]
                        ids3_b = [x.get("id_b", "") for x in bd3]
                        tab3 = [x["delta_text_ab"] for x in bd3]
                        tba3 = [x["delta_text_ba"] for x in bd3]
                        dk3 = [x["delta_key"] for x in bd3]

                        with _amp_ctx():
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
                            ids_a=all_gather_objects_flat(ids3_a),
                            ids_b=all_gather_objects_flat(ids3_b),
                        )
                        w_d3 = cfg.ct3d_delta_weight * l_d3
                        accum_loss_val += w_d3.item() / grad_accum
                        (w_d3 / grad_accum).backward()
                        step_metrics["loss_delta_3d"] = l_d3.item()
                        step_metrics["delta3d_dir_acc"] = m_d3["delta_dir_acc"]

            if in_backbone_freeze:
                for group in optimizer.param_groups:
                    if group.get("role") != "head":
                        for p in group["params"]:
                            p.grad = None

            sync_gradients(model)
            if max_grad_norm > 0.0:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm).item()
            else:
                sq = [p.grad.detach().float().pow(2).sum() for p in model.parameters() if p.grad is not None]
                grad_norm = torch.stack(sq).sum().sqrt().item() if sq else 0.0
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f"Non-finite gradient norm at step {step + 1}")
            optimizer.step()
            if self.world_size > 1 and (step == 0 or (step + 1) % 100 == 0):
                with torch.no_grad():
                    probe = torch.stack([p.flatten()[0].float() for p in raw_model.parameters() if p.requires_grad])
                    ref = probe.clone()
                    dist.broadcast(ref, src=0)
                    if not torch.equal(ref, probe):
                        raise RuntimeError("Parameters diverged between joint workers")
                    logger.info("Step %s rank %s parameter probe OK", step + 1, self.rank)

            with torch.no_grad():
                raw_model.logit_scale.clamp_(min=0.0, max=math.log(cfg.max_logit_scale))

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
                    "step %4d/%d (%.1fs) | loss=%.4f | acc=%.3f | gnorm=%.2f | scale=%.1f | dDir=%.3f | 3D=%.3f | segD=%.3f | sink=%.2f",
                    step + 1,
                    total_steps,
                    elapsed,
                    step_metrics["total_loss"],
                    step_metrics.get("batch_acc", 0.0),
                    grad_norm,
                    step_metrics.get("logit_scale", 0.0),
                    step_metrics.get("delta_dir_acc", 0.0),
                    step_metrics.get("loss_3d", last_loss_3d),
                    step_metrics.get("seg_patch_dice", 0.0),
                    step_metrics.get("border_amax_frac", 0.0),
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
