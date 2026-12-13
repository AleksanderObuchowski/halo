"""Stage 2 of the Radstral recipe: volume-text alignment of the Clipstral temporal encoder on frozen 2D towers."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from halo.configs.multimodal_alignment import TemporalAlignmentConfig
from halo.trainers.multimodal_embedding.clipstral import load_clipstral, save_clipstral_checkpoint
from halo.trainers.multimodal_embedding.datasets import Delta3DCTDataset, Radiology3DCTDataset
from halo.trainers.multimodal_embedding.dense_alignment import (
    AUX_LOADER_WORKERS,
    MAIN_LOADER_WORKERS,
    MAX_LOGIT_SCALE,
    VOLUME_FRAMES,
    single_process_device,
    weighted_batches,
)
from halo.trainers.multimodal_embedding.losses import CorLIPPULoss, PathologyPrototypeLoss, SigLIPHybridLoss
from halo.trainers.multimodal_embedding.objective_loop import (
    HISTORY_FILENAME,
    RUN_CONFIG_FILENAME,
    ClipGroup,
    LoopSchedule,
    Objective,
    ObjectiveLoop,
    StateDictEma,
    seed_everything,
)
from halo.trainers.multimodal_embedding.temporal_features import TEMPORAL_ENCODER_PREFIX
from halo.trainers.multimodal_embedding.temporal_objectives import (
    BhsdSliceObjective,
    CentredResidualObjective,
    TemporalAlignmentContext,
    VolumeContrastiveObjective,
    VolumeDeltaObjective,
)
from halo.trainers.multimodal_embedding.volume_sampling import balanced_volume_sample_weights, load_bhsd_slice_labels

logger = logging.getLogger(__name__)

# Each loader gets its own sampler seed offset so the streams stay independent for one run seed.
GRAM_POOL_SEED_OFFSET = 19
DELTA_SEED_OFFSET = 41
OBJECTIVE_RNG_SEED_OFFSET = 999
# CT volumes per step for the centred-residual objective, above its minimum of GRAM_MIN_VOLUMES.
GRAM_POOL_BATCH_SIZE = 10
# Share of the centred-residual batch drawn from abdominal CT; the rest is chest CT.
GRAM_POOL_ABDOMEN_SHARE = 0.35


def _checksum(param: nn.Parameter) -> float:
    return float(param.detach().float().sum().item())


def apply_temporal_only_freeze(model: nn.Module) -> tuple[list[nn.Parameter], dict[str, float]]:
    """Leave only the ``temporal_encoder.*`` parameters trainable. Returns them and, for every frozen parameter,
    the float32 sum of its entries, which ``verify_frozen_parameters`` compares after training. Raises
    ``ValueError`` on a model without a temporal encoder."""
    trainable: list[nn.Parameter] = []
    frozen_checksums: dict[str, float] = {}
    for name, param in model.named_parameters():
        if name.startswith(TEMPORAL_ENCODER_PREFIX):
            param.requires_grad_(True)
            trainable.append(param)
        else:
            param.requires_grad_(False)
            frozen_checksums[name] = _checksum(param)
    if not trainable:
        raise ValueError(
            f"The model has no parameter under '{TEMPORAL_ENCODER_PREFIX}', so this stage has nothing to train; load a "
            "Clipstral checkpoint."
        )
    return trainable, frozen_checksums


def verify_frozen_parameters(model: nn.Module, frozen_checksums: dict[str, float]) -> None:
    """Raise ``RuntimeError`` when a frozen parameter no longer sums to the checksum recorded for it."""
    for name, param in model.named_parameters():
        if name not in frozen_checksums:
            continue
        checksum = _checksum(param)
        if checksum != frozen_checksums[name]:
            raise RuntimeError(
                f"Frozen parameter '{name}' changed during training (checksum {frozen_checksums[name]!r} -> "
                f"{checksum!r}); only '{TEMPORAL_ENCODER_PREFIX}*' parameters may reach the optimizer."
            )


def gram_pool_rows_and_weights(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[float]]:
    """The chest and abdominal CT rows of a volume manifest, with per-row weights that draw abdominal CT at
    ``GRAM_POOL_ABDOMEN_SHARE``."""
    ct_rows: list[dict[str, Any]] = []
    is_abdomen: list[bool] = []
    for row in rows:
        source = str(row.get("source") or "").lower()
        ontology = str(row.get("known_ontology") or "").lower()
        if ontology in ("ct_rate_18", "abdomen_atlas", "abdomen_12") or "ct_rate" in source or "abdomen" in source:
            ct_rows.append(row)
            is_abdomen.append("abdomen" in source or "abdomen" in ontology)
    abdomen_rows = sum(is_abdomen)
    chest_rows = max(len(ct_rows) - abdomen_rows, 1)
    abdomen_weight = (GRAM_POOL_ABDOMEN_SHARE / (1.0 - GRAM_POOL_ABDOMEN_SHARE)) * (
        float(chest_rows) / float(max(abdomen_rows, 1))
    )
    return ct_rows, [abdomen_weight if abdomen else 1.0 for abdomen in is_abdomen]


class TemporalAlignmentTrainer:
    """Trains ``temporal_encoder`` with one contrastive objective on volume-text batches and the auxiliary
    objectives the config enables; every other parameter stays frozen and is verified unchanged."""

    def __init__(
        self,
        config: TemporalAlignmentConfig,
        *,
        attn_implementation: str | None = None,
        trust_remote_code: bool = True,
    ) -> None:
        self.config = config
        self.attn_implementation = attn_implementation
        self.trust_remote_code = trust_remote_code

    def train(self) -> list[dict[str, Any]]:
        """Run the stage and write ``checkpoint_final`` and, if averaging, ``checkpoint_ema``; both carry the
        tokenizer and image processor of ``init_checkpoint``. Raises ``RuntimeError`` before either is written when
        a frozen parameter changed."""
        cfg = self.config
        seed_everything(cfg.seed)
        device = single_process_device("Temporal alignment")
        output_dir = Path(cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / RUN_CONFIG_FILENAME).write_text(cfg.to_json_string(), encoding="utf-8")

        model, tokenizer, processor = load_clipstral(
            cfg.init_checkpoint,
            device=device,
            gradient_checkpointing=True,
            fp32_master_weights=True,
            attn_implementation=self.attn_implementation,
            trust_remote_code=self.trust_remote_code,
        )
        trainable, frozen_checksums = apply_temporal_only_freeze(model)
        model.vision_model.eval()
        model.text_model.eval()
        model.temporal_encoder.train()
        logger.info("Frozen %d tensors; training %d temporal encoder tensors.", len(frozen_checksums), len(trainable))

        optimizer = torch.optim.AdamW(
            [
                {
                    "params": trainable,
                    "lr": cfg.learning_rate,
                    "base_lr": cfg.learning_rate,
                    "weight_decay": cfg.weight_decay,
                }
            ],
            betas=(0.9, 0.98),
            eps=1e-6,
        )
        ctx = TemporalAlignmentContext(
            config=cfg,
            model=model,
            tokenizer=tokenizer,
            device=device,
            rng=random.Random(cfg.seed + OBJECTIVE_RNG_SEED_OFFSET),
        )
        objectives = self._build_objectives(ctx)
        logger.info(
            "Temporal alignment: %d steps, seed %d, objectives: %s",
            cfg.max_steps,
            cfg.seed,
            ", ".join(objective.name for objective in objectives),
        )

        ema = StateDictEma(cfg.ema_decay, key_prefix=TEMPORAL_ENCODER_PREFIX) if cfg.ema_decay > 0 else None
        history = ObjectiveLoop(
            objectives=objectives,
            optimizer=optimizer,
            clip_groups=[ClipGroup("temporal_encoder", trainable, cfg.max_grad_norm)],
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
            history_path=output_dir / HISTORY_FILENAME,
        ).run()
        verify_frozen_parameters(model, frozen_checksums)
        logger.info("Verified that all %d frozen tensors are unchanged.", len(frozen_checksums))

        run_state = {"step": cfg.max_steps, "seed": cfg.seed, "stage": "temporal_alignment"}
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

    def _build_objectives(self, ctx: TemporalAlignmentContext) -> list[Objective]:
        """Objectives in the order they run each step; they share ``ctx.rng``, so the order is part of the recipe."""
        cfg = ctx.config
        data_root = Path(cfg.data_root)

        volumes = Radiology3DCTDataset(
            data_root, jsonl_name=cfg.resolve(cfg.train_3d_manifest), num_frames=VOLUME_FRAMES, augment=True
        )
        objectives: list[Objective] = [
            VolumeContrastiveObjective(
                ctx,
                weighted_batches(
                    volumes,
                    balanced_volume_sample_weights(
                        volumes.rows,
                        abdomen_ratio=cfg.abdomen_ratio,
                        mri_ratio=cfg.mri_ratio,
                        bhsd_ratio=cfg.bhsd_ratio,
                    ),
                    batch_size=cfg.per_device_train_batch_size,
                    seed=cfg.seed,
                    num_workers=MAIN_LOADER_WORKERS,
                    name=VolumeContrastiveObjective.name,
                ),
                corlip=CorLIPPULoss(
                    pu_unknown_weight=0.25, normal_compat=0.25, hard_neg_weight=0.30, max_logit_scale=MAX_LOGIT_SCALE
                ),
                siglip=SigLIPHybridLoss(scale=20.0, bias=-11.0, pu_unknown_weight=0.25),
                proto=PathologyPrototypeLoss(pu_neg_weight=0.15),
            )
        ]

        if cfg.centred_residual_weight > 0:
            ct_rows, ct_weights = gram_pool_rows_and_weights(volumes.rows)
            if not ct_rows:
                raise ValueError(
                    f"centred_residual_weight > 0 needs chest or abdominal CT rows, and {cfg.train_3d_manifest} "
                    "has none; set the weight to 0 or add CT volumes to the manifest."
                )
            objectives.append(
                CentredResidualObjective(
                    ctx,
                    weighted_batches(
                        Radiology3DCTDataset(data_root, num_frames=VOLUME_FRAMES, augment=True, rows=ct_rows),
                        ct_weights,
                        batch_size=GRAM_POOL_BATCH_SIZE,
                        seed=cfg.seed + GRAM_POOL_SEED_OFFSET,
                        num_workers=AUX_LOADER_WORKERS,
                        name=CentredResidualObjective.name,
                    ),
                )
            )

        if cfg.bhsd_slice_weight > 0:
            bhsd_rows = [
                row
                for row in volumes.rows
                if str(row.get("known_ontology") or "").lower() == "head_ct_ich"
                or "bhsd" in str(row.get("source") or "").lower()
            ]
            if not bhsd_rows:
                raise ValueError(
                    f"bhsd_slice_weight > 0 needs BHSD head-CT rows, and {cfg.train_3d_manifest} has none; set the "
                    "weight to 0 or add the BHSD volumes to the manifest."
                )
            objectives.append(
                BhsdSliceObjective(
                    ctx,
                    bhsd_rows=bhsd_rows,
                    bhsd_labels=load_bhsd_slice_labels(cfg.resolve(cfg.bhsd_slice_labels)),
                    num_frames=VOLUME_FRAMES,
                )
            )

        if cfg.delta_weight > 0:
            pairs = Delta3DCTDataset(
                data_root, jsonl_name=str(cfg.resolve(cfg.delta_3d_manifest)), num_frames=VOLUME_FRAMES, augment=True
            )
            objectives.append(
                VolumeDeltaObjective(
                    ctx,
                    weighted_batches(
                        pairs,
                        [1.0] * len(pairs),
                        batch_size=cfg.batch_size_delta,
                        seed=cfg.seed + DELTA_SEED_OFFSET,
                        num_workers=AUX_LOADER_WORKERS,
                        name=VolumeDeltaObjective.name,
                    ),
                )
            )
        return objectives
