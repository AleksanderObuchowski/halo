"""Stage 1 of the Radstral recipe: dense 2D image-text alignment of the Clipstral vision and text towers."""

from __future__ import annotations

import logging
import math
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from halo.configs.multimodal_alignment import DenseAlignmentConfig
from halo.trainers.multimodal_embedding.clipstral import (
    configure_processor_image_size,
    load_clipstral,
    save_clipstral_checkpoint,
)
from halo.trainers.multimodal_embedding.datasets import (
    Delta2DDataset,
    DistributedWeightedSampler,
    Radiology2DDataset,
    Radiology3DCTDataset,
    collate_identity,
    compute_2d_sample_weights,
    compute_seg_sample_weights,
)
from halo.trainers.multimodal_embedding.dense_objectives import (
    BaseAnchorCache,
    ContrastiveObjective,
    CounterfactualObjective,
    DeltaObjective,
    DenseAlignmentContext,
    GroundingObjective,
    ResolutionConsistencyObjective,
    SliceReplayObjective,
)
from halo.trainers.multimodal_embedding.dense_regularizers import DenseSpatialAdapters, FrozenRadDINO
from halo.trainers.multimodal_embedding.localization_heads import AuxiliaryLocCaDecoder, InteriorCoordinateHead
from halo.trainers.multimodal_embedding.losses import CorLIPPULoss, PathologyPrototypeLoss, SigLIPHybridLoss
from halo.trainers.multimodal_embedding.objective_loop import (
    HISTORY_FILENAME,
    RUN_CONFIG_FILENAME,
    ClipGroup,
    LoopSchedule,
    Objective,
    ObjectiveLoop,
    StateDictEma,
    infinite_loader,
    seed_everything,
)
from halo.trainers.multimodal_embedding.spatial_datasets import (
    SpatialCounterfactualPairDataset,
    SpatialMaskGridDataset,
)
from halo.trainers.multimodal_embedding.volume_sampling import load_bhsd_slice_labels, slice_replay_sample_weights

logger = logging.getLogger(__name__)

MAX_LOGIT_SCALE = 75.0
# Patch width of the ViT-B dense teacher; the adapters are built before the teacher is loaded.
DENSE_TEACHER_DIM = 768
HELPER_WEIGHT_DECAY = 0.01
# Each loader gets its own sampler seed offset so the streams stay independent for one run seed.
GROUNDING_SEED_OFFSET = 11
COUNTERFACTUAL_SEED_OFFSET = 23
DELTA_SEED_OFFSET = 37
SLICE_REPLAY_SEED_OFFSET = 53
OBJECTIVE_RNG_SEED_OFFSET = 777
# Worker counts are part of the recipe: augmentation draws depend on which worker loads a row.
MAIN_LOADER_WORKERS = 4
AUX_LOADER_WORKERS = 2
VOLUME_FRAMES = 16
# Share of the grounding batch drawn from chest radiographs; the rest is split across CT and MRI sources.
GROUNDING_CHEST_RATIO = 0.65


def single_process_device(stage: str) -> torch.device:
    """Temporal alignment keeps one global batch on one GPU; a multi-rank launch would silently change the recipe."""
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        raise ValueError(
            f"{stage} runs in one process on one GPU; launch one process per seed instead of several ranks."
        )
    return torch.device("cuda")


def build_dense_alignment_optimizer(
    model: nn.Module,
    helper_modules: list[nn.Module],
    *,
    vision_lr: float,
    text_lr: float,
    head_lr: float,
    helper_lr: float,
    weight_decay: float,
) -> tuple[torch.optim.Optimizer, list[nn.Parameter], list[nn.Parameter]]:
    """AdamW over the 2D towers and the helper modules; freezes ``temporal_encoder``, which stage 2 trains.

    Returns the optimizer, the backbone parameters and the helper parameters (the two clip groups).
    """
    vision, text, heads = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "temporal_encoder" in name:
            param.requires_grad_(False)
        elif "visual_projection" in name or "text_projection" in name or "logit_scale" in name:
            heads.append(param)
        elif name.startswith("vision_model."):
            vision.append(param)
        else:
            text.append(param)
    helpers = [param for module in helper_modules for param in module.parameters() if param.requires_grad]

    groups = [
        {"params": vision, "lr": vision_lr, "base_lr": vision_lr, "weight_decay": weight_decay},
        {"params": text, "lr": text_lr, "base_lr": text_lr, "weight_decay": weight_decay},
        {"params": heads, "lr": head_lr, "base_lr": head_lr, "weight_decay": 0.0},
    ]
    if helpers:
        groups.append({"params": helpers, "lr": helper_lr, "base_lr": helper_lr, "weight_decay": HELPER_WEIGHT_DECAY})
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-6)
    return optimizer, vision + text + heads, helpers


def weighted_batches(
    dataset: Dataset,
    weights: list[float],
    *,
    batch_size: int,
    seed: int,
    num_workers: int,
    name: str,
) -> Iterator[list[dict[str, Any]]]:
    """Endless stream of batches drawn with replacement according to ``weights``."""
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    sampler = DistributedWeightedSampler(
        weights, num_replicas=world, rank=rank, seed=seed, global_batch_size=batch_size * world
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_identity,
        drop_last=True,
    )
    return infinite_loader(loader, sampler, name)


class DenseAlignmentTrainer:
    """Trains the 2D towers with one contrastive objective and the auxiliary objectives the config enables."""

    def __init__(
        self,
        config: DenseAlignmentConfig,
        model_name_or_path: str,
        *,
        attn_implementation: str | None = None,
        trust_remote_code: bool = True,
    ) -> None:
        self.config = config
        self.model_name_or_path = model_name_or_path
        self.attn_implementation = attn_implementation
        self.trust_remote_code = trust_remote_code

    def train(self) -> list[dict[str, Any]]:
        """Run the stage and write ``checkpoint_final`` and, if averaging, ``checkpoint_ema``."""
        cfg = self.config
        seed_everything(cfg.seed)
        world = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        device = torch.device("cuda", torch.cuda.current_device())
        logger.info("Dense rank=%s world=%s global_batch=%s", rank, world, world * cfg.per_device_train_batch_size)
        output_dir = Path(cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if rank == 0:
            (output_dir / RUN_CONFIG_FILENAME).write_text(cfg.to_json_string(), encoding="utf-8")

        model, tokenizer, processor = load_clipstral(
            self.model_name_or_path,
            device=device,
            gradient_checkpointing=True,
            fp32_master_weights=True,
            attn_implementation=self.attn_implementation,
            trust_remote_code=self.trust_remote_code,
        )
        configure_processor_image_size(processor, cfg.image_size)
        model.train()

        # Helper modules are built in a fixed order because their initialisation draws from the seeded torch RNG.
        vision_dim = model.vision_model.visual_projection.in_features
        adapters = None
        if cfg.self_distill_weight > 0 or cfg.teacher_distill_weight > 0:
            adapters = DenseSpatialAdapters(vis_dim=vision_dim, dino_dim=DENSE_TEACHER_DIM).to(device)
        dense_teacher = None
        if cfg.teacher_distill_weight > 0 or cfg.gram_anchor_weight > 0:
            dense_teacher = FrozenRadDINO(cfg.dense_teacher, device=device)
            teacher_dim = dense_teacher.model.config.hidden_size
            if teacher_dim != DENSE_TEACHER_DIM:
                raise ValueError(
                    f"dense_teacher {cfg.dense_teacher!r} has patch width {teacher_dim}; "
                    f"the adapters expect {DENSE_TEACHER_DIM}."
                )
        captioner = None
        if cfg.captioning_weight > 0:
            captioner = AuxiliaryLocCaDecoder(
                vis_dim=vision_dim, text_embed_weight=model.text_model.embed_tokens.weight.detach()
            ).to(device)
        coordinate_head = (
            InteriorCoordinateHead(vis_dim=vision_dim).to(device) if cfg.coordinate_head_weight > 0 else None
        )

        helpers = [module for module in (adapters, captioner, coordinate_head) if module is not None]
        optimizer, backbone_params, helper_params = build_dense_alignment_optimizer(
            model,
            helpers,
            vision_lr=cfg.vision_lr,
            text_lr=cfg.text_lr,
            head_lr=cfg.head_lr,
            helper_lr=cfg.helper_lr,
            weight_decay=cfg.weight_decay,
        )
        clip_groups = [ClipGroup("backbone", backbone_params, cfg.max_grad_norm)]
        if helper_params:
            clip_groups.append(ClipGroup("helpers", helper_params, cfg.helper_max_grad_norm))

        ctx = DenseAlignmentContext(
            config=cfg,
            model=model,
            tokenizer=tokenizer,
            processor=processor,
            device=device,
            rng=random.Random(cfg.seed + OBJECTIVE_RNG_SEED_OFFSET),
            corlip=CorLIPPULoss(
                pu_unknown_weight=0.25,
                normal_compat=0.25,
                hard_neg_weight=0.35,
                hard_neg_margin=0.15,
                soft_target_alpha=0.15,
                text_soft_alpha=0.10,
                max_logit_scale=MAX_LOGIT_SCALE,
            ),
            proto=PathologyPrototypeLoss(pu_neg_weight=0.12),
            adapters=adapters,
            dense_teacher=dense_teacher,
        )
        if world > 1:
            for param in backbone_params + helper_params:
                dist.broadcast(param.detach(), src=0)
            seed_everything(cfg.seed + rank)
        objectives = self._build_objectives(ctx, captioner, coordinate_head)
        logger.info(
            "Dense alignment: %d steps, seed %d, objectives: %s",
            cfg.max_steps,
            cfg.seed,
            ", ".join(objective.name for objective in objectives),
        )

        updates = 0

        def clamp_logit_scale() -> None:
            nonlocal updates
            updates += 1
            with torch.no_grad():
                model.logit_scale.clamp_(max=math.log(MAX_LOGIT_SCALE))
            if rank == 0 and cfg.save_steps >= 1 and updates % int(cfg.save_steps) == 0 and updates < cfg.max_steps:
                save_clipstral_checkpoint(
                    model,
                    output_dir / f"checkpoint-{updates}",
                    tokenizer=tokenizer,
                    processor=processor,
                    extra_state={"updates": updates, "seed": cfg.seed, "stage": "dense_alignment"},
                )

        ema = StateDictEma(cfg.ema_decay) if cfg.ema_decay > 0 and rank == 0 else None
        history = ObjectiveLoop(
            objectives=objectives,
            optimizer=optimizer,
            clip_groups=clip_groups,
            schedule=LoopSchedule(
                max_steps=cfg.max_steps,
                warmup_steps=cfg.warmup_steps,
                min_lr_ratio=cfg.min_lr_ratio,
                logging_steps=cfg.logging_steps,
                grad_norm_logging_steps=cfg.grad_norm_logging_steps,
            ),
            ema=ema,
            ema_model=model if ema is not None else None,
            ema_start_step=cfg.ema_start_step,
            after_optimizer_step=clamp_logit_scale,
            history_path=output_dir / HISTORY_FILENAME if rank == 0 else None,
        ).run()

        if rank != 0:
            return history
        run_state = {"step": cfg.max_steps, "seed": cfg.seed, "stage": "dense_alignment"}
        save_clipstral_checkpoint(
            model, output_dir / "checkpoint_final", tokenizer=tokenizer, processor=processor, extra_state=run_state
        )
        if ema is not None:
            with ema.applied_to(model):
                save_clipstral_checkpoint(
                    model,
                    output_dir / "checkpoint_ema",
                    tokenizer=tokenizer,
                    processor=processor,
                    extra_state={**run_state, "ema_decay": cfg.ema_decay},
                )
        return history

    def _build_objectives(
        self,
        ctx: DenseAlignmentContext,
        captioner: AuxiliaryLocCaDecoder | None,
        coordinate_head: InteriorCoordinateHead | None,
    ) -> list[Objective]:
        """Objectives in the order they run each step; they share ``ctx.rng``, so the order is part of the recipe."""
        cfg = ctx.config
        data_root = Path(cfg.data_root)

        images_2d = Radiology2DDataset(
            data_root,
            jsonl_name=cfg.train_2d_manifest,
            short_text_prob=0.15,
            image_size=cfg.image_size,
            augment=True,
            multilingual_text_prob=0.40,
            paraphrase_text_prob=0.25,
            localized_short_prob=0.20,
            hard_neg_spatial_prob=0.50,
        )
        contrastive = ContrastiveObjective(
            ctx,
            weighted_batches(
                images_2d,
                compute_2d_sample_weights(images_2d.rows, replay_ratio=0.06, multimodality_boost=1.50),
                batch_size=cfg.per_device_train_batch_size,
                seed=cfg.seed,
                num_workers=MAIN_LOADER_WORKERS,
                name="contrastive",
            ),
            siglip=SigLIPHybridLoss(scale=20.0, bias=-11.0, pu_unknown_weight=0.25),
            base_anchor=BaseAnchorCache(cfg.resolve(cfg.base_anchor_cache)) if cfg.base_anchor_weight > 0 else None,
            captioner=captioner,
            coordinate_head=coordinate_head,
        )
        objectives: list[Objective] = [contrastive]

        if cfg.resolution_consistency_weight > 0:
            objectives.append(ResolutionConsistencyObjective(ctx, contrastive))

        if cfg.grounding_weight > 0:
            masks = SpatialMaskGridDataset(
                cfg.resolve(cfg.grounding_manifest),
                image_root=data_root,
                image_size=cfg.image_size,
                grid_size=20,
                augment=True,
            )
            objectives.append(
                GroundingObjective(
                    ctx,
                    weighted_batches(
                        masks,
                        compute_seg_sample_weights(masks.rows, cxr_ratio=GROUNDING_CHEST_RATIO),
                        batch_size=cfg.batch_size_grounding,
                        seed=cfg.seed + GROUNDING_SEED_OFFSET,
                        num_workers=AUX_LOADER_WORKERS,
                        name="grounding",
                    ),
                )
            )

        if cfg.counterfactual_weight > 0:
            pairs = SpatialCounterfactualPairDataset(
                cfg.resolve(cfg.counterfactual_manifest), root_dir=data_root, image_size=cfg.image_size
            )
            objectives.append(
                CounterfactualObjective(
                    ctx,
                    weighted_batches(
                        pairs,
                        [1.0] * len(pairs),
                        batch_size=cfg.batch_size_counterfactual,
                        seed=cfg.seed + COUNTERFACTUAL_SEED_OFFSET,
                        num_workers=AUX_LOADER_WORKERS,
                        name="counterfactual",
                    ),
                )
            )

        if cfg.slice_replay_weight > 0:
            volumes = Radiology3DCTDataset(
                data_root, jsonl_name=cfg.resolve(cfg.train_3d_manifest), num_frames=VOLUME_FRAMES, augment=True
            )
            bhsd_rows = [
                row
                for row in volumes.rows
                if str(row.get("known_ontology") or "").lower() == "head_ct_ich"
                or "bhsd" in str(row.get("source") or "").lower()
            ]
            objectives.append(
                SliceReplayObjective(
                    ctx,
                    weighted_batches(
                        volumes,
                        slice_replay_sample_weights(volumes.rows, include_bhsd=True),
                        batch_size=cfg.batch_size_slice_replay,
                        seed=cfg.seed + SLICE_REPLAY_SEED_OFFSET,
                        num_workers=AUX_LOADER_WORKERS,
                        name="slice_replay",
                    ),
                    bhsd_rows=bhsd_rows,
                    bhsd_labels=load_bhsd_slice_labels(cfg.resolve(cfg.bhsd_slice_labels)) if bhsd_rows else {},
                )
            )

        if cfg.delta_weight > 0:
            deltas = Delta2DDataset(
                data_root, jsonl_name=cfg.delta_2d_manifest, image_size=cfg.image_size, augment=True
            )
            objectives.append(
                DeltaObjective(
                    ctx,
                    weighted_batches(
                        deltas,
                        [1.0] * len(deltas),
                        batch_size=cfg.batch_size_delta,
                        seed=cfg.seed + DELTA_SEED_OFFSET,
                        num_workers=AUX_LOADER_WORKERS,
                        name="delta",
                    ),
                )
            )
        return objectives
