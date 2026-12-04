"""Configuration dataclasses for Halo multimodal contrastive embedding training (Radstral / Clipstral)."""

from dataclasses import dataclass, field
from typing import ClassVar, Literal

from transformers import TrainingArguments

from halo.config_validation import (
    ValidatedConfig,
    present,
    reject_non_default_args,
    require_finite,
    require_int,
)
from halo.configs.script_arguments import CommonScriptArguments


@dataclass
class MultimodalEmbeddingScriptArguments(CommonScriptArguments):
    """Script-level arguments for multimodal contrastive embedding training."""

    PROJECT_NAME: ClassVar[str] = "multimodal_embedding"


@dataclass
class MultimodalEmbeddingConfig(ValidatedConfig, TrainingArguments):
    """Training configuration for 2D+3D multimodal contrastive post-training (CorLIP-PU + RadDelta + Video-RoPE)."""

    loss_mode: Literal["vanilla_infonce", "corlip_pu", "radstral_2d", "radstral_joint"] = field(
        default="radstral_joint",
        metadata={
            "help": "Contrastive training mode: 'vanilla_infonce', 'corlip_pu', 'radstral_2d' (CorLIP-PU + RadDelta), "
            "or 'radstral_joint' (2D CorLIP-PU + RadDelta + 3D CT Video-RoPE)."
        },
    )
    data_2d_dir: str = field(
        default="",
        metadata={"help": "Directory containing 2D radiology JSONL manifests (train.jsonl, train_delta_pairs.jsonl)."},
    )
    data_3d_dir: str | None = field(
        default=None,
        metadata={"help": "Optional directory containing 3D CT JSONL manifests (train.jsonl, train_delta_3d.jsonl)."},
    )
    init_checkpoint: str | None = field(
        default=None,
        metadata={"help": "Optional Stage-1 checkpoint path to warm-start weights while preserving base tokenizer."},
    )
    image_size: int = field(
        default=448,
        metadata={"help": "Maximum image side length (px) applied to worker pre-resizing and image processor."},
    )
    short_text_prob: float = field(
        default=0.4,
        metadata={"help": "Probability of sampling text_short instead of text_long for 2D batches."},
    )
    short_text_prob_3d: float = field(
        default=0.45,
        metadata={"help": "Probability of sampling text_short instead of text_long for 3D CT batches."},
    )
    vision_lr: float = field(
        default=1.5e-5,
        metadata={"help": "Learning rate for vision encoder backbone parameters."},
    )
    text_lr: float = field(
        default=3.0e-5,
        metadata={"help": "Learning rate for text encoder backbone parameters."},
    )
    head_lr: float = field(
        default=6.0e-5,
        metadata={"help": "Learning rate for projections, logit_scale, and 3D temporal encoder parameters."},
    )
    batch_size_delta: int = field(
        default=16,
        metadata={"help": "Per-device batch size for 2D RadDelta visual-difference pairs."},
    )
    delta_weight: float = field(
        default=0.5,
        metadata={"help": "Loss weight for 2D RadDelta pairwise visual-difference and CIR objective."},
    )
    batch_size_3d: int = field(
        default=6,
        metadata={"help": "Per-device batch size for 3D CT volumes (16-slice multi-window HU stacks)."},
    )
    batch_size_delta_3d: int = field(
        default=4,
        metadata={"help": "Per-device batch size for 3D CT RadDelta pairs."},
    )
    ct3d_every: int = field(
        default=2,
        metadata={"help": "Run a 3D CT Video-RoPE step every N optimizer steps when loss_mode='radstral_joint'."},
    )
    ct3d_weight: float = field(
        default=0.5,
        metadata={"help": "Loss weight for 3D CT CorLIP-PU volume-text contrastive alignment."},
    )
    ct3d_delta_weight: float = field(
        default=0.2,
        metadata={"help": "Loss weight for 3D CT RadDelta pairwise visual-difference alignment."},
    )
    ct3d_distill_weight: float = field(
        default=0.25,
        metadata={
            "help": "Loss weight for 2D-slice-mean to 3D Video-RoPE self-distillation anchor (0 disables distillation)."
        },
    )
    ct3d_distill_slices: int = field(
        default=4,
        metadata={"help": "Number of evenly-spaced slices per 3D volume used for the stop-grad 2D anchor."},
    )
    pu_unknown_weight: float = field(
        default=0.25,
        metadata={"help": "Denominator weight for partial-ontology unknown-negative pairs in CorLIP-PU."},
    )
    normal_compat: float = field(
        default=0.25,
        metadata={"help": "Compatibility score between two confirmed-normal studies in CorLIP-PU."},
    )
    soft_target_alpha: float = field(
        default=0.35,
        metadata={"help": "Interpolation weight toward assertion-compatible soft targets in CorLIP-PU."},
    )
    hard_neg_weight: float = field(
        default=0.30,
        metadata={"help": "Loss weight for counterfactual hard-negative margin & pairwise InfoNCE."},
    )
    hard_neg_margin: float = field(
        default=0.15,
        metadata={"help": "Cosine margin enforced between positive text and counterfactual hard negative."},
    )
    delta_margin: float = field(
        default=0.15,
        metadata={"help": "Directional antisymmetry cosine margin in RadDelta."},
    )
    cir_weight: float = field(
        default=0.4,
        metadata={"help": "Weight of Composed Image Retrieval loss inside RadDelta."},
    )
    dir_weight: float = field(
        default=0.5,
        metadata={"help": "Weight of directional antisymmetry margin loss inside RadDelta."},
    )
    cir_beta: float = field(
        default=0.45,
        metadata={"help": "Step size beta in CIR query composition norm(g(I_A) + beta * f(T_{A->B}))."},
    )
    max_delta_scale: float = field(
        default=30.0,
        metadata={"help": "Upper clamp on logit scale inside RadDelta to stabilize difference-vector gradients."},
    )
    wise_ft_alpha: float | None = field(
        default=None,
        metadata={"help": "Optional WiSE-FT interpolation weight against base model exported after training."},
    )
    trackio_project: str | None = field(
        default=None,
        metadata={"help": "Optional Trackio project name (enabled only when report_to includes 'trackio')."},
    )
    trackio_run: str | None = field(
        default=None,
        metadata={"help": "Optional Trackio run name (defaults to output_dir basename)."},
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        reject_non_default_args(
            owner,
            self,
            "learning_rate",
            "optim",
            "resume_from_checkpoint",
        )
        require_int(
            owner,
            ge=1,
            max_steps=self.max_steps,
            image_size=self.image_size,
            batch_size_delta=self.batch_size_delta,
            batch_size_3d=self.batch_size_3d,
            batch_size_delta_3d=self.batch_size_delta_3d,
            ct3d_every=self.ct3d_every,
            ct3d_distill_slices=self.ct3d_distill_slices,
        )
        require_finite(
            owner,
            gt=0,
            vision_lr=self.vision_lr,
            text_lr=self.text_lr,
            head_lr=self.head_lr,
            pu_unknown_weight=self.pu_unknown_weight,
            max_delta_scale=self.max_delta_scale,
            cir_beta=self.cir_beta,
        )
        require_finite(
            owner,
            ge=0,
            le=1,
            short_text_prob=self.short_text_prob,
            short_text_prob_3d=self.short_text_prob_3d,
            soft_target_alpha=self.soft_target_alpha,
            normal_compat=self.normal_compat,
            **present(wise_ft_alpha=self.wise_ft_alpha),
        )
        require_finite(
            owner,
            ge=0,
            delta_weight=self.delta_weight,
            ct3d_weight=self.ct3d_weight,
            ct3d_delta_weight=self.ct3d_delta_weight,
            ct3d_distill_weight=self.ct3d_distill_weight,
            hard_neg_weight=self.hard_neg_weight,
            hard_neg_margin=self.hard_neg_margin,
            delta_margin=self.delta_margin,
            cir_weight=self.cir_weight,
            dir_weight=self.dir_weight,
        )
        if self.loss_mode == "radstral_joint" and not self.data_3d_dir:
            raise ValueError(f"{owner}: loss_mode='radstral_joint' requires data_3d_dir to be set.")
