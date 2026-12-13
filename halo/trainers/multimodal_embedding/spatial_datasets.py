"""Spatial grounding data: grid-mask rows with per-concept location metadata, counterfactual image-text
pairs that differ along one spatial axis, and the multi-resolution degradation behind resolution-consistency
views."""

from __future__ import annotations

import io
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torch.utils.data import Dataset

from halo.trainers.multimodal_embedding.datasets import SpatialMask2DDataset, load_jsonl


def degrade_image_multires(
    img: Image.Image,
    rng: random.Random,
    *,
    image_size: int = 560,
    min_dim: int = 240,
    max_dim: int = 448,
) -> Image.Image:
    """Return an ``image_size`` square RGB view of ``img`` degraded the way acquisition sites differ: contrast
    range, a low-resolution round trip, blur, gamma and intensity jitter, black borders and JPEG artifacts.
    Every draw comes from ``rng``."""
    out = img.convert("RGB")
    if out.size != (image_size, image_size):
        out = out.resize((image_size, image_size), Image.Resampling.BICUBIC)

    # Bridges narrow- and wide-contrast sites: a mild percentile stretch one way, a compression the other.
    contrast_roll = rng.random()
    if contrast_roll < 0.20:
        out = ImageOps.autocontrast(out, cutoff=rng.uniform(0.2, 1.5))
    elif contrast_roll < 0.35:
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.70, 0.88))

    down_w = rng.randint(min_dim, max_dim)
    down_h = rng.randint(min_dim, max_dim) if rng.random() < 0.70 else down_w
    down_filter = rng.choice([Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.BOX])
    up_filter = rng.choice([Image.Resampling.BILINEAR, Image.Resampling.BICUBIC])
    out = out.resize((down_w, down_h), down_filter).resize((image_size, image_size), up_filter)

    if rng.random() < 0.25:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))

    if rng.random() < 0.60:
        gamma = rng.uniform(0.82, 1.22)
        arr = np.asarray(out, dtype=np.float32) / 255.0
        arr = np.power(np.clip(arr, 1e-4, 1.0), gamma)
        out = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8))
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.80, 1.25))
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.88, 1.15))

    # Letterbox bands up to 3% of the side, on one axis.
    if rng.random() < 0.12:
        arr = np.asarray(out).copy()
        band_h = rng.randint(4, int(0.03 * image_size))
        band_w = rng.randint(4, int(0.03 * image_size))
        if rng.random() < 0.5:
            arr[:band_h, :] = 0
            arr[-band_h:, :] = 0
        else:
            arr[:, :band_w] = 0
            arr[:, -band_w:] = 0
        out = Image.fromarray(arr)

    if rng.random() < 0.35:
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=rng.randint(58, 92))
        buf.seek(0)
        with Image.open(buf) as jpeg:
            out = jpeg.convert("RGB")

    return out


class SpatialMaskGridDataset(SpatialMask2DDataset):
    """Grid-mask grounding rows that also carry each positive concept's ``pos_spatial_meta``."""

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        image_root: Path | None = None,
        image_size: int = 560,
        grid_size: int = 20,
        augment: bool = True,
    ) -> None:
        """A relative ``image`` path resolves against ``image_root``, or against the manifest's directory when
        ``image_root`` is None."""
        super().__init__(manifest_path, image_size=image_size, grid_size=grid_size, augment=augment)
        if image_root is not None:
            self.base_dir = image_root

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = super().__getitem__(idx)
        item["pos_spatial_meta"] = self.rows[idx].get("pos_spatial_meta") or {}
        return item


class SpatialCounterfactualPairDataset(Dataset):
    """Pairs of images and captions that differ along one spatial axis (laterality, zone or count)."""

    def __init__(self, manifest_path: str | Path, root_dir: Path, image_size: int = 560) -> None:
        """A relative ``img1`` / ``img2`` path resolves against ``root_dir``."""
        self.rows = load_jsonl(Path(manifest_path))
        self.root_dir = root_dir
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        return {
            "img1": self._load_image(row["img1"]),
            "img2": self._load_image(row["img2"]),
            "text1": row["text1"],
            "text2": row["text2"],
            "axis": row["axis"],
            "finding": row.get("finding", ""),
        }

    def _load_image(self, image_path: str) -> Image.Image:
        path = Path(image_path)
        if not path.is_absolute():
            path = self.root_dir / path
        with Image.open(path) as source:
            image = source.convert("RGB")
        if image.size != (self.image_size, self.image_size):
            image = image.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
        return image
