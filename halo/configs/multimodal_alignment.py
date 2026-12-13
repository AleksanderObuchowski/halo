"""Configuration dataclasses for the two-stage Radstral recipe: dense 2D alignment, then temporal alignment."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from transformers import TrainingArguments

from halo.config_validation import ValidatedConfig, require_finite, require_int
from halo.configs.script_arguments import CommonScriptArguments


@dataclass
class DenseAlignmentScriptArguments(CommonScriptArguments):
    """Script-level arguments for the dense 2D alignment stage."""

    PROJECT_NAME: ClassVar[str] = "multimodal_dense_alignment"


@dataclass
class ObjectiveLoopConfig(ValidatedConfig, TrainingArguments):
    """Fields shared by both stages. The loop reads ``output_dir``, ``seed``, ``max_steps``, ``warmup_steps``,
    ``weight_decay``, ``max_grad_norm``, ``logging_steps`` and ``per_device_train_batch_size`` from
    ``TrainingArguments`` and ignores its other fields."""

    data_root: str = field(
        default="",
        metadata={
            "help": "Directory that relative manifest paths, and relative image or volume paths inside manifests, "
            "resolve against."
        },
    )
    warmup_steps: int = field(
        default=0,
        metadata={"help": "Steps of linear learning-rate warmup. The loop counts steps and takes no ratio."},
    )
    min_lr_ratio: float = field(
        default=0.08,
        metadata={"help": "Floor of the cosine learning-rate schedule as a fraction of each group's base rate."},
    )
    ema_decay: float = field(
        default=0.0,
        metadata={"help": "Decay of the weight average saved as checkpoint_ema; 0 disables averaging."},
    )
    ema_start_fraction: float = field(
        default=0.5,
        metadata={"help": "Fraction of max_steps after which weight averaging starts."},
    )
    grad_norm_logging_steps: int = field(
        default=100,
        metadata={"help": "Record each objective's gradient-norm contribution every this many steps."},
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        if not self.data_root.strip():
            raise ValueError(f"{owner}: data_root must be set.")
        require_int(owner, gt=0, max_steps=self.max_steps, why=" (the loop has no epoch mode)")
        require_int(owner, ge=0, warmup_steps=self.warmup_steps)
        require_int(owner, gt=0, grad_norm_logging_steps=self.grad_norm_logging_steps)
        require_finite(owner, ge=0, le=1, min_lr_ratio=self.min_lr_ratio, ema_start_fraction=self.ema_start_fraction)
        require_finite(owner, ge=0, lt=1, ema_decay=self.ema_decay)

    def resolve(self, path: str) -> Path:
        """Absolute form of a manifest or cache path given relative to ``data_root``."""
        return Path(self.data_root).absolute() / path

    @property
    def ema_start_step(self) -> int:
        return max(1, int(self.ema_start_fraction * self.max_steps))


@dataclass
class DenseAlignmentConfig(ObjectiveLoopConfig):
    """Stage 1: contrastive image-text alignment with dense spatial regularizers on the 2D towers.

    Every auxiliary objective is off at weight 0; a recipe enables the ones it uses.
    """

    train_2d_manifest: str = field(
        default="manifests/train_2d.jsonl",
        metadata={"help": "Image-text manifest."},
    )
    delta_2d_manifest: str = field(
        default="manifests/delta_2d.jsonl",
        metadata={"help": "Image-pair manifest for the change-description objective."},
    )
    grounding_manifest: str = field(
        default="manifests/seg.jsonl",
        metadata={"help": "Manifest of images with per-concept patch masks for the grounding objective."},
    )
    counterfactual_manifest: str = field(
        default="manifests/spatial_cf.jsonl",
        metadata={"help": "Manifest of image pairs whose captions differ in one spatial attribute."},
    )
    train_3d_manifest: str = field(
        default="manifests/train_3d.jsonl",
        metadata={"help": "Volume manifest; one slice per sampled volume is replayed as a 2D image."},
    )
    bhsd_slice_labels: str = field(
        default="manifests/bhsd_slice_labels.json",
        metadata={"help": "Per-slice haemorrhage labels for the head-CT volumes of the 3D manifest."},
    )
    base_anchor_cache: str = field(
        default="anchors/coco_base_anchor_560.npz",
        metadata={"help": "Base-model image and text embeddings of the natural-image replay rows, keyed by row id."},
    )
    dense_teacher: str = field(
        default="microsoft/rad-dino",
        metadata={"help": "Hub id or directory of the frozen patch-feature teacher used on chest radiographs."},
    )
    image_size: int = field(
        default=560,
        metadata={"help": "Square side in pixels every image is resized to."},
    )
    vision_lr: float = field(default=2.5e-5, metadata={"help": "Learning rate of the vision encoder."})
    text_lr: float = field(default=2.0e-5, metadata={"help": "Learning rate of the text encoder."})
    head_lr: float = field(
        default=8.0e-5, metadata={"help": "Learning rate of the two projections and the logit scale."}
    )
    helper_lr: float = field(
        default=2.0e-4,
        metadata={
            "help": "Learning rate of the training-only modules (adapters, captioning decoder, coordinate head)."
        },
    )
    helper_max_grad_norm: float = field(
        default=2.0, metadata={"help": "Gradient-norm clip of the training-only modules."}
    )
    grad_cache_chunk_size: int = field(
        default=32,
        metadata={"help": "Images encoded per forward pass when the contrastive batch is replayed with gradients."},
    )
    batch_size_grounding: int = field(default=16, metadata={"help": "Images per step for the grounding objective."})
    batch_size_counterfactual: int = field(
        default=16, metadata={"help": "Image pairs per step for the spatial counterfactual objective."}
    )
    batch_size_delta: int = field(
        default=24, metadata={"help": "Image pairs per step for the change-description objective."}
    )
    batch_size_slice_replay: int = field(
        default=8, metadata={"help": "Volumes per step whose middle-range slice is replayed as a 2D image."}
    )
    resolution_consistency_samples: int = field(
        default=12,
        metadata={
            "help": "Images of the contrastive batch re-encoded after degradation for the consistency objective."
        },
    )
    corlip_weight: float = field(default=1.0, metadata={"help": "Weight of the soft-target contrastive loss."})
    siglip_weight: float = field(default=0.0, metadata={"help": "Weight of the pairwise sigmoid loss."})
    proto_weight: float = field(default=0.0, metadata={"help": "Weight of the pathology-prototype loss."})
    base_anchor_weight: float = field(
        default=0.0,
        metadata={"help": "Weight of the distillation toward base-model embeddings on natural-image replay rows."},
    )
    anti_sink_weight: float = field(
        default=0.0,
        metadata={"help": "Weight of the penalty on pooled maxima that concentrate on border tokens."},
    )
    sinder_weight: float = field(
        default=0.0, metadata={"help": "Weight of the penalty on outlier patch-token norms in sinder_layers."}
    )
    sinder_layers: list[int] = field(
        default_factory=lambda: [18, 20, 22, 24],
        metadata={"help": "One-based vision layers whose patch-token norms the outlier penalty covers."},
    )
    sinder_max_ratio: float = field(
        default=4.0,
        metadata={"help": "Token-norm to median-norm ratio above which the outlier penalty applies."},
    )
    self_distill_weight: float = field(
        default=0.0,
        metadata={"help": "Weight of distilling merged tokens toward the model's own mid-depth patch features."},
    )
    teacher_distill_weight: float = field(
        default=0.0,
        metadata={"help": "Weight of distilling merged tokens toward dense_teacher patches on chest radiographs."},
    )
    gram_anchor_weight: float = field(
        default=0.0,
        metadata={"help": "Weight of matching final-layer patch similarity matrices to mid-depth and teacher ones."},
    )
    dense_on_slice_replay: bool = field(
        default=False,
        metadata={"help": "Also apply the dense regularizers to replayed CT and MRI slices."},
    )
    captioning_weight: float = field(
        default=0.0, metadata={"help": "Weight of the auxiliary captioning decoder loss on merged tokens."}
    )
    blank_image_every: int = field(
        default=0,
        metadata={"help": "Caption a uniform image as blank every this many steps; 0 disables it."},
    )
    coordinate_head_weight: float = field(
        default=0.0, metadata={"help": "Weight of the head that regresses each interior token's grid position."}
    )
    resolution_consistency_weight: float = field(
        default=0.0,
        metadata={"help": "Weight of matching embeddings of degraded images to those of the clean images."},
    )
    grounding_weight: float = field(
        default=0.0, metadata={"help": "Weight of the mask-supervised patch grounding objective."}
    )
    counterfactual_weight: float = field(
        default=0.0, metadata={"help": "Weight of the 2x2 margin loss on spatial counterfactual pairs."}
    )
    slice_replay_weight: float = field(
        default=0.0, metadata={"help": "Weight of the contrastive objective on slices drawn from 3D volumes."}
    )
    delta_weight: float = field(default=0.0, metadata={"help": "Weight of the change-description objective."})

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_int(
            owner,
            gt=0,
            image_size=self.image_size,
            grad_cache_chunk_size=self.grad_cache_chunk_size,
            batch_size_grounding=self.batch_size_grounding,
            batch_size_counterfactual=self.batch_size_counterfactual,
            batch_size_delta=self.batch_size_delta,
            batch_size_slice_replay=self.batch_size_slice_replay,
            resolution_consistency_samples=self.resolution_consistency_samples,
        )
        require_int(owner, ge=0, blank_image_every=self.blank_image_every)
        require_finite(
            owner,
            gt=0,
            vision_lr=self.vision_lr,
            text_lr=self.text_lr,
            head_lr=self.head_lr,
            helper_lr=self.helper_lr,
            helper_max_grad_norm=self.helper_max_grad_norm,
            sinder_max_ratio=self.sinder_max_ratio,
        )
        require_finite(
            owner, gt=0, corlip_weight=self.corlip_weight, why=" (the other objectives are auxiliary to this loss)"
        )
        require_finite(
            owner,
            ge=0,
            siglip_weight=self.siglip_weight,
            proto_weight=self.proto_weight,
            base_anchor_weight=self.base_anchor_weight,
            anti_sink_weight=self.anti_sink_weight,
            sinder_weight=self.sinder_weight,
            self_distill_weight=self.self_distill_weight,
            teacher_distill_weight=self.teacher_distill_weight,
            gram_anchor_weight=self.gram_anchor_weight,
            captioning_weight=self.captioning_weight,
            coordinate_head_weight=self.coordinate_head_weight,
            resolution_consistency_weight=self.resolution_consistency_weight,
            grounding_weight=self.grounding_weight,
            counterfactual_weight=self.counterfactual_weight,
            slice_replay_weight=self.slice_replay_weight,
            delta_weight=self.delta_weight,
        )
        if self.blank_image_every > 0 and self.captioning_weight == 0:
            raise ValueError(f"{owner}: blank_image_every needs captioning_weight > 0.")
        if self.dense_on_slice_replay and self.slice_replay_weight == 0:
            raise ValueError(f"{owner}: dense_on_slice_replay needs slice_replay_weight > 0.")
        if self.sinder_weight > 0 and not self.sinder_layers:
            raise ValueError(f"{owner}: sinder_weight > 0 needs at least one layer in sinder_layers.")


@dataclass
class TemporalAlignmentScriptArguments(CommonScriptArguments):
    """Script-level arguments for the temporal alignment stage."""

    PROJECT_NAME: ClassVar[str] = "multimodal_temporal_alignment"


@dataclass
class TemporalAlignmentConfig(ObjectiveLoopConfig):
    """Stage 2: volume-text alignment of the temporal encoder on top of the frozen 2D towers.

    The contrastive and prototype losses on the main volume batch always run; every other objective is off at
    weight 0 and a recipe enables the ones it uses.
    """

    init_checkpoint: str = field(
        default="",
        metadata={
            "help": "Directory of the checkpoint this stage starts from; its weights, tokenizer and image processor "
            "are loaded and the last two are saved unchanged."
        },
    )
    train_3d_manifest: str = field(
        default="manifests/train_3d.jsonl",
        metadata={"help": "Volume-text manifest of chest CT, abdominal CT, MRI and BHSD head-CT volumes."},
    )
    delta_3d_manifest: str = field(
        default="manifests/delta_3d.jsonl",
        metadata={"help": "Volume-pair manifest for the change-description objective."},
    )
    bhsd_slice_labels: str = field(
        default="manifests/bhsd_slice_labels.json",
        metadata={"help": "Per-slice haemorrhage labels for the head-CT volumes of the 3D manifest."},
    )
    abdomen_ratio: float = field(
        default=0.22, metadata={"help": "Share of the main volume batch drawn from abdominal CT."}
    )
    mri_ratio: float = field(default=0.18, metadata={"help": "Share of the main volume batch drawn from MRI."})
    bhsd_ratio: float = field(
        default=0.08, metadata={"help": "Share of the main volume batch drawn from BHSD head CT."}
    )
    batch_size_delta: int = field(
        default=6, metadata={"help": "Volume pairs per step for the change-description objective."}
    )
    focal_weight: float = field(
        default=0.0,
        metadata={
            "help": "Weight, inside the main-batch loss, of distilling each volume score toward the soft maximum "
            "of the frozen per-slice scores."
        },
    )
    centred_residual_weight: float = field(
        default=0.0,
        metadata={
            "help": "Weight of matching the similarity structure of mean-removed temporal tokens to that of the "
            "frozen 2D tokens on a batch of CT volumes."
        },
    )
    bhsd_slice_weight: float = field(
        default=0.0, metadata={"help": "Weight of the per-slice haemorrhage supervision on BHSD head-CT volumes."}
    )
    delta_weight: float = field(default=0.0, metadata={"help": "Weight of the change-description objective."})

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        if not self.init_checkpoint.strip():
            raise ValueError(
                f"{owner}: init_checkpoint must be set: this stage trains the temporal encoder on top of the 2D "
                "towers of a dense-alignment checkpoint."
            )
        require_int(
            owner,
            ge=2,
            per_device_train_batch_size=self.per_device_train_batch_size,
            why=" (the contrastive loss needs in-batch negatives)",
        )
        require_int(owner, gt=0, batch_size_delta=self.batch_size_delta)
        require_finite(
            owner, ge=0, le=1, abdomen_ratio=self.abdomen_ratio, mri_ratio=self.mri_ratio, bhsd_ratio=self.bhsd_ratio
        )
        require_finite(
            owner,
            ge=0,
            focal_weight=self.focal_weight,
            centred_residual_weight=self.centred_residual_weight,
            bhsd_slice_weight=self.bhsd_slice_weight,
            delta_weight=self.delta_weight,
        )
