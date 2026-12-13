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
    grad_cache_chunk_size: int = field(
        default=0,
        metadata={
            "help": "Micro-chunk size for exact two-pass distributed GradCache on 2D batches (0 disables GradCache)."
        },
    )
    proto_loss_weight: float = field(
        default=0.0,
        metadata={"help": "Loss weight for 2D CXR PU-masked multi-label pathology prototype alignment."},
    )
    proto_3d_loss_weight: float = field(
        default=0.0,
        metadata={"help": "Loss weight for 3D CT-RATE PU-masked multi-label pathology prototype alignment."},
    )
    proto_pos_weight_max: float = field(
        default=4.0,
        metadata={"help": "Upper clamp on inverse-frequency positive weights in PathologyPrototypeLoss."},
    )
    proto_pu_neg_weight: float = field(
        default=0.0,
        metadata={
            "help": "Soft PU negative prior weight applied to unmentioned classes on partial-ontology CXR reports "
            "(cxr14_rex) inside PathologyPrototypeLoss to prevent positive-only prototype drift."
        },
    )
    proto_multilingual_prob: float = field(
        default=0.0,
        metadata={
            "help": "Probability of sampling Spanish (ES) or Polish (PL) clinical prompts in PathologyPrototypeLoss."
        },
    )
    multilingual_text_prob: float = field(
        default=0.0,
        metadata={
            "help": "Probability of sampling multilingual (ES/PL) clinical texts when available on training rows."
        },
    )
    paraphrase_text_prob: float = field(
        default=0.0,
        metadata={
            "help": "Probability of sampling concise clinical impression paraphrases (text_paraphrase) when available."
        },
    )
    augment_2d: bool = field(
        default=False,
        metadata={"help": "Enable laterality-preserving radiology-safe spatial & photometric augmentations for 2D."},
    )
    augment_3d: bool = field(
        default=False,
        metadata={"help": "Enable volumetric z-jitter, spatial crop, and intensity augmentations for 3D CT/MRI."},
    )
    num_frames_3d: int = field(
        default=16,
        metadata={"help": "Target axial slice count fed into Clipstral 3D temporal encoder (e.g. 16 or 24)."},
    )
    region_text_prob_3d: float = field(
        default=0.0,
        metadata={"help": "Probability of sampling grounded RadGenome region reports when present on 3D CT rows."},
    )
    use_weighted_sampling: bool = field(
        default=False,
        metadata={"help": "Enable distributed weighted sampling for rare pathologies, multi-modality, and replay."},
    )
    replay_ratio: float = field(
        default=0.04,
        metadata={"help": "Target batch fraction for natural-image replay rows when use_weighted_sampling=True."},
    )
    multimodality_boost: float = field(
        default=1.25,
        metadata={"help": "Relative sampling boost for multi-modality radiology rows (ROCOv2/MedPix/PMC-OA)."},
    )
    rare_class_power: float = field(
        default=0.40,
        metadata={"help": "Inverse-frequency exponent for rare CXR pathology oversampling."},
    )
    train_2d_filename: str = field(
        default="train.jsonl",
        metadata={"help": "JSONL filename inside data_2d_dir used for 2D contrastive training rows."},
    )
    train_3d_filename: str = field(
        default="train.jsonl",
        metadata={"help": "JSONL filename inside data_3d_dir used for 3D volumetric training rows."},
    )
    delta_pairs_filename: str = field(
        default="train_delta_pairs.jsonl",
        metadata={"help": "JSONL filename inside data_2d_dir used for 2D RadDelta/CIR training pairs."},
    )
    delta_3d_pairs_filename: str = field(
        default="train_delta_3d.jsonl",
        metadata={"help": "JSONL filename inside data_3d_dir used for 3D volumetric RadDelta training pairs."},
    )
    rare_class_max_weight: float = field(
        default=3.0,
        metadata={"help": "Maximum per-row weight multiplier for rare CXR pathologies."},
    )
    rankclip_weight: float = field(
        default=0.0,
        metadata={"help": "Weight for RankCLIP listwise in-modal KL alignment (S_II -> sg(S_TT) + clinical Jaccard)."},
    )
    rankclip_temp: float = field(
        default=0.07,
        metadata={"help": "Temperature applied to image-image similarity logits S_II inside RankCLIP."},
    )
    rankclip_target_temp: float = field(
        default=0.35,
        metadata={"help": "Temperature applied to standardized text-text target similarity inside RankCLIP."},
    )
    rankclip_label_blend: float = field(
        default=0.25,
        metadata={"help": "Weight for blending standardized clinical label compatibility into RankCLIP targets."},
    )
    diff_iso_weight: float = field(
        default=0.0,
        metadata={
            "help": "Weight for cross-modal pairwise difference isometry cos(norm(I_b - I_a), norm(T_b - T_a))."
        },
    )
    koleo_weight: float = field(
        default=0.0,
        metadata={"help": "Weight for KoLeo hyperspherical uniformity regularization on image embeddings."},
    )
    modgap_weight: float = field(
        default=0.0,
        metadata={"help": "Weight for centroid modality-gap closure and direct true-pair alignment."},
    )
    text_soft_alpha: float = field(
        default=0.0,
        metadata={
            "help": "Weight for universal text-similarity soft targets inside CorLIP-PU (covers free-text data)."
        },
    )
    siglip_weight: float = field(
        default=0.0,
        metadata={"help": "Weight for PU-aware pairwise SigLIP sigmoid contrastive loss complementary to CorLIP-PU."},
    )
    siglip_scale: float = field(
        default=20.0,
        metadata={"help": "Logit scale used inside SigLIPHybridLoss."},
    )
    siglip_bias: float = field(
        default=-7.0,
        metadata={"help": "Logit bias used inside SigLIPHybridLoss."},
    )
    max_logit_scale: float = field(
        default=100.0,
        metadata={"help": "Upper clamp for exp(logit_scale) in CorLIP-PU and optimizer clamp."},
    )
    teacher_text_emb_path: str | None = field(
        default=None,
        metadata={
            "help": "Optional path to float16 .npy matrix (N_2d, D) of frozen teacher text embeddings for RankCLIP."
        },
    )
    teacher_text_3d_emb_path: str | None = field(
        default=None,
        metadata={
            "help": "Optional path to float16 .npy matrix (N_3d, D) of frozen teacher text embeddings for 3D RankCLIP."
        },
    )
    rankclip_teacher_blend: float = field(
        default=0.0,
        metadata={
            "help": "Blend weight in [0, 1] for frozen teacher S_TT similarity inside RankCLIP (0 = self only)."
        },
    )
    use_extended_cxr_prototypes: bool = field(
        default=False,
        metadata={
            "help": "Include 6 extra non-NIH14 CXR concepts (Support_Devices, Aortic_Enlargement, Calcification, ILD, "
            "Lung_Opacity, Fracture) in PathologyPrototypeLoss with PU-safe masking on ReXGradient rows."
        },
    )
    multilingual_text_prob_3d: float | None = field(
        default=None,
        metadata={
            "help": "Optional 3D-only override for multilingual_text_prob (defaults to multilingual_text_prob)."
        },
    )
    paraphrase_text_prob_3d: float | None = field(
        default=None,
        metadata={"help": "Optional 3D-only override for paraphrase_text_prob (defaults to paraphrase_text_prob)."},
    )
    freeze_backbones_warmup_steps: int = field(
        default=0,
        metadata={
            "help": "Number of initial steps to freeze vision & text backbones (head-only warmup) to stabilize Stage-2 3D."
        },
    )
    # --- Radstral v6: Dense Clinical Annotations & Expanded Prototypes ---
    cxr_prototype_ontology: Literal["nih14", "cxr20", "cxr24"] | None = field(
        default=None,
        metadata={
            "help": "Explicit CXR prototype ontology ('nih14', 'cxr20', or 'cxr24'). Overrides use_extended_cxr_prototypes."
        },
    )
    proto_3d_abdomen_weight: float = field(
        default=0.0,
        metadata={"help": "Loss weight for 3D Abdomen-12 and MRI-Organ prototype alignment."},
    )
    localized_short_prob: float = field(
        default=0.0,
        metadata={"help": "Probability of sampling concise localized EN summaries (short_localized_en) for 2D rows."},
    )
    localized_short_prob_3d: float | None = field(
        default=None,
        metadata={"help": "Optional 3D-only override for localized_short_prob."},
    )
    hard_neg_spatial_prob: float = field(
        default=0.5,
        metadata={
            "help": "Probability of choosing spatial/anatomical counterfactual (hard_neg_spatial) when available."
        },
    )
    rankclip_tuple_blend: float = field(
        default=0.0,
        metadata={"help": "Weight for blending dense clinical finding-tuple Jaccard into RankCLIP targets."},
    )
    # --- Radstral v6: Multi-Modal Native 20x20 Spatial Grounding & Anti-Sink ---
    seg_manifest_path: str | None = field(
        default=None,
        metadata={"help": "Path to unified multi-modal 20x20 spatial grounding manifest JSONL."},
    )
    batch_size_seg: int = field(
        default=0,
        metadata={"help": "Per-device batch size for multi-modal spatial grounding mini-batch (0 disables)."},
    )
    seg_patch_weight: float = field(
        default=0.0,
        metadata={"help": "Loss weight for dense 20x20 patch-to-text grounding (BCE + SoftDice + neg suppression)."},
    )
    seg_cf_amax_weight: float = field(
        default=0.0,
        metadata={"help": "Loss weight for counterfactual amax-attribution margin & RoI alignment on masks."},
    )
    seg_global_weight: float = field(
        default=0.0,
        metadata={"help": "Loss weight for image-level multi-label concept alignment on the seg mini-batch."},
    )
    anti_sink_weight: float = field(
        default=0.0,
        metadata={"help": "Loss weight for anti-sink border token norm & amax-fraction regularizer."},
    )
    # --- Radstral v6: Surgical Regression Fixes (R1-R7) ---
    domain_scoped_geom: bool = field(
        default=False,
        metadata={"help": "Exclude natural-image replay rows (coco_replay) from medical GeometricAlignmentLoss."},
    )
    koleo_txt_weight: float = field(
        default=0.0,
        metadata={"help": "Weight for symmetric KoLeo hyperspherical uniformity regularization on text embeddings."},
    )
    base_anchor_npz_path: str | None = field(
        default=None,
        metadata={"help": "Path to offline Base Clipstral embeddings .npz for coco_replay distillation anchor."},
    )
    base_anchor_weight: float = field(
        default=0.0,
        metadata={"help": "Loss weight for frozen Base Clipstral distillation anchor on coco_replay rows."},
    )
    siglip_bias_3d: float | None = field(
        default=None,
        metadata={"help": "Optional 3D-only SigLIP logit bias calibrated for smaller 3D batch sizes (e.g. -8.5)."},
    )
    siglip_weight_3d: float | None = field(
        default=None,
        metadata={"help": "Optional 3D-only SigLIP loss weight (defaults to 0.0 when None)."},
    )
    modgap_weight_3d: float | None = field(
        default=None,
        metadata={"help": "Optional 3D-only override for modgap_weight inside 3D GeometricAlignmentLoss."},
    )
    rankclip_weight_3d: float | None = field(
        default=None,
        metadata={"help": "Optional 3D-only override for rankclip_weight inside 3D GeometricAlignmentLoss."},
    )
    use_weighted_sampling_3d: bool = field(
        default=False,
        metadata={"help": "Enable balanced weighted sampling for 3D volumes (CT-RATE / TotalSeg MRI / AbdomenAtlas)."},
    )
    mri_3d_ratio: float = field(
        default=0.09,
        metadata={"help": "Target batch fraction for 3D MRI volumes when use_weighted_sampling_3d=True."},
    )
    abdomen_3d_ratio: float = field(
        default=0.09,
        metadata={"help": "Target batch fraction for 3D abdominal CT volumes when use_weighted_sampling_3d=True."},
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
            num_frames_3d=self.num_frames_3d,
        )
        require_int(
            owner,
            ge=0,
            grad_cache_chunk_size=self.grad_cache_chunk_size,
            freeze_backbones_warmup_steps=self.freeze_backbones_warmup_steps,
            batch_size_seg=self.batch_size_seg,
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
            multimodality_boost=self.multimodality_boost,
            rankclip_temp=self.rankclip_temp,
            rankclip_target_temp=self.rankclip_target_temp,
            siglip_scale=self.siglip_scale,
            max_logit_scale=self.max_logit_scale,
        )
        require_finite(
            owner,
            ge=1.0,
            proto_pos_weight_max=self.proto_pos_weight_max,
            rare_class_max_weight=self.rare_class_max_weight,
        )
        require_finite(
            owner,
            ge=0,
            le=0.5,
            replay_ratio=self.replay_ratio,
            mri_3d_ratio=self.mri_3d_ratio,
            abdomen_3d_ratio=self.abdomen_3d_ratio,
        )
        require_finite(
            owner,
            ge=0,
            le=1,
            short_text_prob=self.short_text_prob,
            short_text_prob_3d=self.short_text_prob_3d,
            region_text_prob_3d=self.region_text_prob_3d,
            soft_target_alpha=self.soft_target_alpha,
            text_soft_alpha=self.text_soft_alpha,
            normal_compat=self.normal_compat,
            proto_pu_neg_weight=self.proto_pu_neg_weight,
            proto_multilingual_prob=self.proto_multilingual_prob,
            multilingual_text_prob=self.multilingual_text_prob,
            paraphrase_text_prob=self.paraphrase_text_prob,
            rankclip_teacher_blend=self.rankclip_teacher_blend,
            localized_short_prob=self.localized_short_prob,
            hard_neg_spatial_prob=self.hard_neg_spatial_prob,
            **present(
                wise_ft_alpha=self.wise_ft_alpha,
                multilingual_text_prob_3d=self.multilingual_text_prob_3d,
                paraphrase_text_prob_3d=self.paraphrase_text_prob_3d,
                localized_short_prob_3d=self.localized_short_prob_3d,
            ),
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
            proto_loss_weight=self.proto_loss_weight,
            proto_3d_loss_weight=self.proto_3d_loss_weight,
            proto_3d_abdomen_weight=self.proto_3d_abdomen_weight,
            rare_class_power=self.rare_class_power,
            rankclip_weight=self.rankclip_weight,
            rankclip_label_blend=self.rankclip_label_blend,
            rankclip_tuple_blend=self.rankclip_tuple_blend,
            diff_iso_weight=self.diff_iso_weight,
            koleo_weight=self.koleo_weight,
            koleo_txt_weight=self.koleo_txt_weight,
            modgap_weight=self.modgap_weight,
            siglip_weight=self.siglip_weight,
            seg_patch_weight=self.seg_patch_weight,
            seg_cf_amax_weight=self.seg_cf_amax_weight,
            seg_global_weight=self.seg_global_weight,
            anti_sink_weight=self.anti_sink_weight,
            base_anchor_weight=self.base_anchor_weight,
            **present(
                siglip_weight_3d=self.siglip_weight_3d,
                modgap_weight_3d=self.modgap_weight_3d,
                rankclip_weight_3d=self.rankclip_weight_3d,
            ),
        )
        require_finite(
            owner,
            siglip_bias=self.siglip_bias,
            **present(siglip_bias_3d=self.siglip_bias_3d),
        )
        for fname_key, fname_val in (
            ("train_2d_filename", self.train_2d_filename),
            ("train_3d_filename", self.train_3d_filename),
            ("delta_pairs_filename", self.delta_pairs_filename),
            ("delta_3d_pairs_filename", self.delta_3d_pairs_filename),
        ):
            if not fname_val.strip():
                raise ValueError(f"{owner}: {fname_key} must be non-empty.")
        if self.loss_mode == "radstral_joint" and not self.data_3d_dir:
            raise ValueError(f"{owner}: loss_mode='radstral_joint' requires data_3d_dir to be set.")
        if self.loss_mode != "radstral_joint":
            has_3d_only = (
                self.proto_3d_loss_weight > 0.0
                or self.proto_3d_abdomen_weight > 0.0
                or self.augment_3d
                or self.region_text_prob_3d > 0.0
                or self.num_frames_3d != 16
            )
            if has_3d_only:
                raise ValueError(
                    f"{owner}: 3D options (proto_3d_loss_weight, proto_3d_abdomen_weight, augment_3d, region_text_prob_3d, num_frames_3d) "
                    f"require loss_mode='radstral_joint' (got {self.loss_mode!r})."
                )
