"""Halo multimodal contrastive embedding trainer package (Clipstral / Radstral)."""

from halo.trainers.multimodal_embedding.losses import (
    CorLIPPULoss,
    RadDeltaLoss,
    VanillaInfoNCELoss,
    Video2DTo3DDistillLoss,
)
from halo.trainers.multimodal_embedding.trainer import RadstralContrastiveTrainer

__all__ = [
    "CorLIPPULoss",
    "RadDeltaLoss",
    "RadstralContrastiveTrainer",
    "VanillaInfoNCELoss",
    "Video2DTo3DDistillLoss",
]
