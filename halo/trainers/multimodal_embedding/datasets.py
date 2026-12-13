"""Fork-safe 2D and 3D radiology datasets, augmentations, and weighted distributed samplers."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset, Sampler

_KNOWN_NORMAL_ONTOLOGIES = frozenset({"nih14", "cxr14_rex", "ct_rate_18"})
_MULTIMODALITY_ONTOLOGIES = frozenset({"rocov2", "medpix", "pmc_oa_rad", "pmc_oa"})
_MULTIMODALITY_SOURCES = frozenset({"rocov2", "medpix", "medpix2", "pmc_oa", "pmc_oa_rad", "grazpedwri", "fracatlas"})
_REPLAY_ONTOLOGIES = frozenset({"natural_replay"})
_REPLAY_SOURCES = frozenset({"coco_replay", "coco", "natural_replay"})


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read non-empty JSON lines from ``path``."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def augment_pil_radiology(img: Image.Image, *, mild: bool = False) -> Image.Image:
    """Apply laterality-preserving radiology-safe spatial and photometric augmentations (pure PIL)."""
    width, height = img.size
    if width >= 32 and height >= 32:
        min_scale = 0.94 if mild else 0.90
        if random.random() < 0.8:
            scale = random.uniform(min_scale, 1.0)
            ratio = random.uniform(0.95, 1.05) if mild else random.uniform(0.93, 1.07)
            crop_w = max(16, min(width, int(round(width * scale * math.sqrt(ratio)))))
            crop_h = max(16, min(height, int(round(height * scale / math.sqrt(ratio)))))
            left = random.randint(0, max(0, width - crop_w))
            top = random.randint(0, max(0, height - crop_h))
            img = img.crop((left, top, left + crop_w, top + crop_h))

        max_deg = 3.0 if mild else 5.0
        if random.random() < 0.6:
            angle = random.uniform(-max_deg, max_deg)
            img = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(0, 0, 0))

    if random.random() < 0.7:
        delta = 0.08 if mild else 0.14
        img = ImageEnhance.Brightness(img).enhance(random.uniform(1.0 - delta, 1.0 + delta))
        img = ImageEnhance.Contrast(img).enhance(random.uniform(1.0 - delta, 1.0 + delta))
    return img


def resample_video_frames(frames: np.ndarray, target_frames: int, *, jitter: bool = False) -> np.ndarray:
    """Resample a ``(T, C, H, W)`` volume along the axial z-dimension to ``target_frames`` slices."""
    src_frames = int(frames.shape[0])
    if src_frames == target_frames:
        return frames
    if target_frames <= 0:
        raise ValueError(f"target_frames must be >= 1, got {target_frames}")
    if jitter and src_frames > target_frames:
        phase = float(np.random.random())
        idx = np.floor((np.arange(target_frames, dtype=np.float64) + phase) * (src_frames / float(target_frames)))
        idx = np.clip(idx.astype(np.int64), 0, src_frames - 1)
    else:
        base = np.linspace(0.0, float(src_frames - 1), num=target_frames)
        idx = np.rint(base).astype(np.int64)
    return np.ascontiguousarray(frames[idx])


def augment_video_3d(frames_u8: torch.Tensor) -> torch.Tensor:
    """Apply consistent volumetric spatial crop and intensity jitter across all slices of a 3D scan."""
    t_dim, c_dim, h_dim, w_dim = frames_u8.shape
    x = frames_u8.float()
    if random.random() < 0.7 and h_dim >= 32 and w_dim >= 32:
        scale = random.uniform(0.88, 1.0)
        ch = max(16, int(round(h_dim * scale)))
        cw = max(16, int(round(w_dim * scale)))
        top = random.randint(0, max(0, h_dim - ch))
        left = random.randint(0, max(0, w_dim - cw))
        cropped = x[:, :, top : top + ch, left : left + cw]
        x = F.interpolate(cropped, size=(h_dim, w_dim), mode="bilinear", align_corners=False)
    if random.random() < 0.7:
        contrast = random.uniform(0.90, 1.10)
        brightness = random.uniform(-12.0, 12.0)
        mean_val = x.mean(dim=(0, 2, 3), keepdim=True)
        x = (x - mean_val) * contrast + mean_val + brightness
    return x.clamp(0.0, 255.0).to(dtype=torch.uint8).reshape(t_dim, c_dim, h_dim, w_dim)


def format_3d_delta_texts(added: list[str], removed: list[str]) -> tuple[str, str]:
    """Synthesize symmetric clinical delta descriptions for 3D CT pairs."""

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


def collate_identity(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return batch records unchanged so image preprocessing stays in the main GPU process."""
    return batch


def compute_2d_sample_weights(
    rows: list[dict[str, Any]],
    *,
    replay_ratio: float = 0.04,
    multimodality_boost: float = 1.25,
    rare_class_power: float = 0.40,
    rare_class_max_weight: float = 3.0,
) -> list[float]:
    """Compute per-row sampling weights balancing rare thoracic pathologies, multi-modality, and natural replay."""
    if not rows:
        return []

    label_counts: Counter[str] = Counter()
    for row in rows:
        if row.get("known_ontology") in ("nih14", "cxr14_rex"):
            for lbl in row.get("pos_labels") or []:
                label_counts[lbl] += 1

    median_count = float(np.median(list(label_counts.values()))) if label_counts else 1.0
    label_boost: dict[str, float] = {}
    for lbl, count in label_counts.items():
        raw = (median_count / float(max(count, 1))) ** rare_class_power
        label_boost[lbl] = min(max(raw, 1.0), rare_class_max_weight)

    raw_weights: list[float] = []
    replay_indices: list[int] = []
    non_replay_sum = 0.0

    for idx, row in enumerate(rows):
        ont = row.get("known_ontology")
        src = str(row.get("source") or "").lower()
        if ont in _REPLAY_ONTOLOGIES or src in _REPLAY_SOURCES:
            raw_weights.append(0.0)
            replay_indices.append(idx)
            continue
        if ont in _MULTIMODALITY_ONTOLOGIES or src in _MULTIMODALITY_SOURCES:
            weight = multimodality_boost
        elif ont in ("nih14", "cxr14_rex"):
            pos = row.get("pos_labels") or []
            weight = max(label_boost.get(lbl, 1.0) for lbl in pos) if pos else 0.65
        else:
            weight = 1.0
        raw_weights.append(float(weight))
        non_replay_sum += float(weight)

    if replay_indices:
        if non_replay_sum <= 0.0:
            for idx in replay_indices:
                raw_weights[idx] = 1.0
        elif replay_ratio > 0.0:
            clamped_ratio = min(max(replay_ratio, 0.0), 0.5)
            target_replay_sum = non_replay_sum * (clamped_ratio / (1.0 - clamped_ratio))
            per_replay = target_replay_sum / float(len(replay_indices))
            for idx in replay_indices:
                raw_weights[idx] = per_replay

    return raw_weights


class DistributedWeightedSampler(Sampler[int]):
    """Deterministic per-epoch weighted sampler yielding duplicate-free global batches sharded across DDP ranks."""

    def __init__(
        self,
        weights: list[float],
        *,
        num_replicas: int = 1,
        rank: int = 0,
        seed: int = 42,
        num_samples: int | None = None,
        global_batch_size: int | None = None,
    ) -> None:
        if num_replicas < 1:
            raise ValueError(f"num_replicas must be >= 1, got {num_replicas}")
        if not (0 <= rank < num_replicas):
            raise ValueError(f"rank {rank} out of range for num_replicas={num_replicas}")
        if not weights:
            raise ValueError("weights must be non-empty")
        weight_tensor = torch.as_tensor(weights, dtype=torch.double)
        if (weight_tensor < 0).any() or float(weight_tensor.sum().item()) <= 0.0:
            raise ValueError("weights must be non-negative with positive sum")
        self.weights = weight_tensor
        self.num_positive = int((weight_tensor > 0).sum().item())
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        base_n = len(weights) if num_samples is None else int(num_samples)
        if global_batch_size is not None:
            if global_batch_size < num_replicas or global_batch_size % num_replicas != 0:
                raise ValueError(
                    f"global_batch_size ({global_batch_size}) must be a positive multiple of num_replicas ({num_replicas})"
                )
            self.global_batch_size: int | None = int(global_batch_size)
            num_batches = max(1, math.ceil(base_n / self.global_batch_size))
            self.total_size = num_batches * self.global_batch_size
            self.num_samples_per_rank = self.total_size // num_replicas
        else:
            self.global_batch_size = None
            self.num_samples_per_rank = max(1, math.ceil(base_n / num_replicas))
            self.total_size = self.num_samples_per_rank * num_replicas
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        gen = torch.Generator()
        gen.manual_seed(self.seed + self.epoch)
        if self.global_batch_size is not None:
            chunk_n = self.global_batch_size
        else:
            chunk_n = min(self.total_size, self.num_positive) if self.num_positive > 0 else self.total_size
        indices: list[int] = []
        remaining = self.total_size
        while remaining > 0:
            draw_n = min(chunk_n, remaining)
            use_replacement = draw_n > self.num_positive
            drawn = torch.multinomial(self.weights, draw_n, replacement=use_replacement, generator=gen).tolist()
            indices.extend(drawn)
            remaining -= draw_n
        rank_indices = indices[self.rank : self.total_size : self.num_replicas]
        return iter(rank_indices)

    def __len__(self) -> int:
        return self.num_samples_per_rank


def compute_3d_sample_weights(
    rows: list[dict[str, Any]],
    *,
    mri_ratio: float = 0.09,
    abdomen_ratio: float = 0.09,
) -> list[float]:
    """Compute per-row sampling weights balancing CT-RATE, TotalSeg MRI, and AbdomenAtlas in 3D batches."""
    if not rows:
        return []
    mri_idx: list[int] = []
    abd_idx: list[int] = []
    other_idx: list[int] = []
    for i, row in enumerate(rows):
        mod = str(row.get("modality") or "").lower()
        src = str(row.get("source") or "").lower()
        ont = str(row.get("known_ontology") or "").lower()
        if "mri" in mod or "totalseg" in src or "mri" in ont:
            mri_idx.append(i)
        elif "abdom" in mod or "abdomen" in src or "abdomen" in ont:
            abd_idx.append(i)
        else:
            other_idx.append(i)

    weights = [1.0] * len(rows)
    n_other = len(other_idx)
    if n_other == 0:
        return weights

    r_mri = min(max(mri_ratio, 0.0), 0.45) if mri_idx else 0.0
    r_abd = min(max(abdomen_ratio, 0.0), 0.45) if abd_idx else 0.0
    r_other = max(1.0 - r_mri - r_abd, 0.1)
    scale = float(n_other) / r_other
    if mri_idx and r_mri > 0.0:
        per_mri = (scale * r_mri) / float(len(mri_idx))
        for i in mri_idx:
            weights[i] = per_mri
    if abd_idx and r_abd > 0.0:
        per_abd = (scale * r_abd) / float(len(abd_idx))
        for i in abd_idx:
            weights[i] = per_abd
    return weights


def _pick_2d_or_3d_text(
    row: dict[str, Any],
    *,
    short_text_prob: float,
    multilingual_text_prob: float,
    paraphrase_text_prob: float,
    localized_short_prob: float = 0.0,
    hard_neg_spatial_prob: float = 0.5,
) -> tuple[str, str | None]:
    """Select training text and language/anatomy-matched hard negative with v6 localized & spatial counterfactual support."""
    hn_polarity = row.get("hard_neg_polarity") or row.get("hard_neg_text")
    hn_spatial = row.get("hard_neg_spatial")
    if hn_spatial and str(hn_spatial).strip():
        if hn_polarity and str(hn_polarity).strip():
            hard_neg: str | None = str(hn_spatial) if random.random() < hard_neg_spatial_prob else str(hn_polarity)
        else:
            hard_neg = str(hn_spatial)
    else:
        hard_neg = str(hn_polarity) if hn_polarity else None

    ml_candidates: list[tuple[str, str | None]] = []
    if row.get("text_es"):
        ml_candidates.append((str(row["text_es"]), row.get("hard_neg_text_es")))
    pl_texts = [t for t in (row.get("text_pl"), row.get("short_localized_pl")) if t and str(t).strip()]
    if pl_texts:
        ml_candidates.append((str(random.choice(pl_texts)), row.get("hard_neg_text_pl")))
    if ml_candidates and multilingual_text_prob > 0.0 and random.random() < multilingual_text_prob:
        chosen_text, chosen_hn = random.choice(ml_candidates)
        return chosen_text, chosen_hn

    loc_en = row.get("short_localized_en")
    if loc_en and str(loc_en).strip() and localized_short_prob > 0.0 and random.random() < localized_short_prob:
        return str(loc_en), hard_neg

    paraphrase = row.get("text_paraphrase")
    if paraphrase and paraphrase_text_prob > 0.0 and random.random() < paraphrase_text_prob:
        return str(paraphrase), hard_neg

    use_short = bool(row.get("text_short")) and random.random() < short_text_prob
    text = str(row["text_short"]) if use_short else str(row["text_long"])
    return text, hard_neg


class Radiology2DDataset(Dataset):
    """2D radiology image-text dataset with pure-PIL worker pre-resizing, augmentations, and text sampling."""

    def __init__(
        self,
        data_dir: Path,
        jsonl_name: str = "train.jsonl",
        short_text_prob: float = 0.4,
        image_size: int | None = None,
        augment: bool = False,
        multilingual_text_prob: float = 0.0,
        paraphrase_text_prob: float = 0.0,
        localized_short_prob: float = 0.0,
        hard_neg_spatial_prob: float = 0.5,
        teacher_emb_path: str | Path | None = None,
    ) -> None:
        self.data_dir = data_dir
        self.rows = load_jsonl(data_dir / jsonl_name)
        self.short_text_prob = short_text_prob
        self.image_size = image_size
        self.augment = augment
        self.multilingual_text_prob = multilingual_text_prob
        self.paraphrase_text_prob = paraphrase_text_prob
        self.localized_short_prob = localized_short_prob
        self.hard_neg_spatial_prob = hard_neg_spatial_prob
        self.teacher_emb_path = Path(teacher_emb_path) if teacher_emb_path else None
        self._teacher_mmap: np.ndarray | None = None
        if self.teacher_emb_path is not None:
            # Verify alignment eagerly on main process before workers fork
            arr = np.load(self.teacher_emb_path, mmap_mode="r")
            if arr.shape[0] != len(self.rows):
                raise ValueError(
                    f"Teacher embedding rows ({arr.shape[0]}) != 2D dataset rows ({len(self.rows)}) "
                    f"for {self.teacher_emb_path}"
                )
            del arr

    def _get_teacher_row(self, idx: int) -> torch.Tensor | None:
        if self.teacher_emb_path is None:
            return None
        if self._teacher_mmap is None:
            self._teacher_mmap = np.load(self.teacher_emb_path, mmap_mode="r")
        return torch.from_numpy(np.array(self._teacher_mmap[idx], dtype=np.float32, copy=True))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        img = Image.open(self.data_dir / row["image"]).convert("RGB")
        if self.augment:
            img = augment_pil_radiology(img, mild=False)
        if self.image_size is not None and max(img.size) > self.image_size:
            img.thumbnail((self.image_size, self.image_size), Image.BICUBIC)
        text, hard_neg = _pick_2d_or_3d_text(
            row,
            short_text_prob=self.short_text_prob,
            multilingual_text_prob=self.multilingual_text_prob,
            paraphrase_text_prob=self.paraphrase_text_prob,
            localized_short_prob=self.localized_short_prob,
            hard_neg_spatial_prob=self.hard_neg_spatial_prob,
        )
        pos_labels = row.get("pos_labels") or []
        neg_labels = row.get("neg_labels") or []
        ontology = row.get("known_ontology")
        src = str(row.get("source") or "").lower()
        is_replay = (ontology in _REPLAY_ONTOLOGIES) or (src in _REPLAY_SOURCES)
        return {
            "image": img,
            "text": text,
            "hard_neg_text": hard_neg,
            "teacher_emb": self._get_teacher_row(idx),
            "meta": {
                "row_id": str(row.get("id") or ""),
                "patient_id": row.get("patient_id"),
                "source": row.get("source"),
                "known_ontology": ontology,
                "is_replay": is_replay,
                "pos_labels": pos_labels,
                "neg_labels": neg_labels,
                "extra_pos_labels": row.get("extra_pos_labels") or [],
                "extra_neg_labels": row.get("extra_neg_labels") or [],
                "uncertain_labels": row.get("uncertain_labels") or [],
                "finding_tuples": row.get("finding_tuples") or [],
                "is_normal": len(pos_labels) == 0 and ontology in _KNOWN_NORMAL_ONTOLOGIES,
                "explicit_normal": bool(row.get("explicit_normal", False)),
            },
        }


class Delta2DDataset(Dataset):
    """Pairwise 2D visual-difference dataset for RadDelta and Composed Image Retrieval."""

    def __init__(
        self,
        data_dir: Path,
        jsonl_name: str = "train_delta_pairs.jsonl",
        image_size: int | None = None,
        augment: bool = False,
        multilingual_text_prob: float = 0.0,
    ) -> None:
        self.data_dir = data_dir
        self.rows = load_jsonl(data_dir / jsonl_name)
        self.image_size = image_size
        self.augment = augment
        self.multilingual_text_prob = multilingual_text_prob

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        img_a = Image.open(self.data_dir / row["image_a"]).convert("RGB")
        img_b = Image.open(self.data_dir / row["image_b"]).convert("RGB")
        if self.augment:
            img_a = augment_pil_radiology(img_a, mild=True)
            img_b = augment_pil_radiology(img_b, mild=True)
        if self.image_size is not None:
            if max(img_a.size) > self.image_size:
                img_a.thumbnail((self.image_size, self.image_size), Image.BICUBIC)
            if max(img_b.size) > self.image_size:
                img_b.thumbnail((self.image_size, self.image_size), Image.BICUBIC)
        added = sorted(row.get("added_findings") or [])
        removed = sorted(row.get("removed_findings") or [])
        t_ab = row["delta_text_ab"]
        t_ba = row["delta_text_ba"]
        if row.get("delta_text_ab_rich") and row.get("delta_text_ba_rich") and random.random() < 0.65:
            t_ab = row["delta_text_ab_rich"]
            t_ba = row["delta_text_ba_rich"]
        return {
            "image_a": img_a,
            "image_b": img_b,
            "id_a": str(row["image_a"]),
            "id_b": str(row["image_b"]),
            "delta_text_ab": t_ab,
            "delta_text_ba": t_ba,
            "delta_key": f"+{','.join(added)}|-{','.join(removed)}",
        }


def _normalize_region_reports(raw_regions: Any) -> list[str]:
    if isinstance(raw_regions, dict):
        return [str(v).strip() for v in raw_regions.values() if str(v).strip()]
    if isinstance(raw_regions, list):
        return [str(v).strip() for v in raw_regions if str(v).strip()]
    return []


class Radiology3DCTDataset(Dataset):
    """3D CT/MRI volumetric dataset stored as (T, 3, H, W) uint8 ``frames`` archives with optional RadGenome regions."""

    def __init__(
        self,
        data_dir: Path,
        jsonl_name: str | Path = "train.jsonl",
        short_text_prob: float = 0.45,
        num_frames: int = 16,
        augment: bool = False,
        region_text_prob: float = 0.0,
        multilingual_text_prob: float = 0.0,
        paraphrase_text_prob: float = 0.0,
        localized_short_prob: float = 0.0,
        hard_neg_spatial_prob: float = 0.5,
        teacher_emb_path: str | Path | None = None,
        *,
        rows: list[dict[str, Any]] | None = None,
    ) -> None:
        """``rows`` are used as given and no manifest is read; otherwise the manifest is ``jsonl_name``, read
        as given when absolute and under ``data_dir`` when relative. A row's ``volume_path`` resolves by the
        same rule."""
        self.data_dir = data_dir
        self.rows = load_jsonl(data_dir / jsonl_name) if rows is None else rows
        self.short_text_prob = short_text_prob
        self.num_frames = num_frames
        self.augment = augment
        self.region_text_prob = region_text_prob
        self.multilingual_text_prob = multilingual_text_prob
        self.paraphrase_text_prob = paraphrase_text_prob
        self.localized_short_prob = localized_short_prob
        self.hard_neg_spatial_prob = hard_neg_spatial_prob
        self.teacher_emb_path = Path(teacher_emb_path) if teacher_emb_path else None
        self._teacher_mmap: np.ndarray | None = None
        if self.teacher_emb_path is not None:
            arr = np.load(self.teacher_emb_path, mmap_mode="r")
            if arr.shape[0] != len(self.rows):
                raise ValueError(
                    f"Teacher embedding rows ({arr.shape[0]}) != 3D dataset rows ({len(self.rows)}) "
                    f"for {self.teacher_emb_path}"
                )
            del arr

    def _get_teacher_row(self, idx: int) -> torch.Tensor | None:
        if self.teacher_emb_path is None:
            return None
        if self._teacher_mmap is None:
            self._teacher_mmap = np.load(self.teacher_emb_path, mmap_mode="r")
        return torch.from_numpy(np.array(self._teacher_mmap[idx], dtype=np.float32, copy=True))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        frames = np.load(self.data_dir / row["volume_path"])["frames"]
        frames = resample_video_frames(frames, self.num_frames, jitter=self.augment)
        frames_t = torch.from_numpy(frames)
        if self.augment:
            frames_t = augment_video_3d(frames_t)

        regions = _normalize_region_reports(row.get("region_reports"))
        use_region_text = bool(regions) and self.region_text_prob > 0.0 and random.random() < self.region_text_prob
        if use_region_text:
            k = 2 if len(regions) >= 2 and random.random() < 0.4 else 1
            chosen = random.sample(regions, k)
            text = " ".join(chosen)
            hard_neg: str | None = None
            pos_labels: list[str] = []
            neg_labels: list[str] = []
            ontology: str | None = None
        else:
            text, hard_neg = _pick_2d_or_3d_text(
                row,
                short_text_prob=self.short_text_prob,
                multilingual_text_prob=self.multilingual_text_prob,
                paraphrase_text_prob=self.paraphrase_text_prob,
                localized_short_prob=self.localized_short_prob,
                hard_neg_spatial_prob=self.hard_neg_spatial_prob,
            )
            pos_labels = row.get("pos_labels") or []
            neg_labels = row.get("neg_labels") or []
            ontology = row.get("known_ontology", "ct_rate_18")

        return {
            "frames": frames_t,
            "text": text,
            "hard_neg_text": hard_neg,
            "teacher_emb": self._get_teacher_row(idx),
            "meta": {
                "row_id": str(row.get("id") or ""),
                "patient_id": row.get("patient_id"),
                "source": row.get("source"),
                "modality": row.get("modality"),
                "known_ontology": ontology,
                "is_replay": False,
                "pos_labels": pos_labels,
                "neg_labels": neg_labels,
                "uncertain_labels": row.get("uncertain_labels") or [],
                "abdomen_pos_labels": row.get("abdomen_pos_labels") or [],
                "abdomen_neg_labels": row.get("abdomen_neg_labels") or [],
                "mri_pos_labels": row.get("mri_pos_labels") or [],
                "mri_neg_labels": row.get("mri_neg_labels") or [],
                "finding_tuples": row.get("finding_tuples") or [],
                "is_normal": (not use_region_text) and len(pos_labels) == 0 and ontology in _KNOWN_NORMAL_ONTOLOGIES,
                "is_region_text": use_region_text,
            },
        }


class Delta3DCTDataset(Dataset):
    """Pairwise 3D CT visual-difference dataset for volumetric RadDelta training."""

    def __init__(
        self,
        data_dir: Path,
        jsonl_name: str = "train_delta_3d.jsonl",
        num_frames: int = 16,
        augment: bool = False,
    ) -> None:
        self.data_dir = data_dir
        self.rows = load_jsonl(data_dir / jsonl_name)
        self.num_frames = num_frames
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        vol_a = row.get("volume_a_path") or row["volume_a"]
        vol_b = row.get("volume_b_path") or row["volume_b"]
        fa = resample_video_frames(np.load(self.data_dir / vol_a)["frames"], self.num_frames, jitter=self.augment)
        fb = resample_video_frames(np.load(self.data_dir / vol_b)["frames"], self.num_frames, jitter=self.augment)
        ta = torch.from_numpy(fa)
        tb = torch.from_numpy(fb)
        if self.augment:
            ta = augment_video_3d(ta)
            tb = augment_video_3d(tb)
        added = sorted(row.get("added_labels") or row.get("added_findings") or [])
        removed = sorted(row.get("removed_labels") or row.get("removed_findings") or [])
        if row.get("delta_text_ab_rich") and row.get("delta_text_ba_rich") and random.random() < 0.65:
            t_ab, t_ba = row["delta_text_ab_rich"], row["delta_text_ba_rich"]
        elif "delta_text_ab" in row and "delta_text_ba" in row:
            t_ab, t_ba = row["delta_text_ab"], row["delta_text_ba"]
        else:
            t_ab, t_ba = format_3d_delta_texts(added, removed)
        return {
            "frames_a": ta,
            "frames_b": tb,
            "id_a": str(vol_a),
            "id_b": str(vol_b),
            "delta_text_ab": t_ab,
            "delta_text_ba": t_ba,
            "delta_key": f"+{','.join(added)}|-{','.join(removed)}",
        }


def compute_seg_sample_weights(
    rows: list[dict[str, Any]],
    *,
    cxr_ratio: float = 0.50,
) -> list[float]:
    """Balance CXR spatial masks (~50%) and multi-modal CT/MRI/Endoscopy masks (~50%, equal per source)."""
    if not rows:
        return []
    cxr_idx = [i for i, r in enumerate(rows) if str(r.get("modality") or "").lower() == "cxr"]
    non_cxr_by_src: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        if str(r.get("modality") or "").lower() != "cxr":
            src = str(r.get("source") or r.get("modality") or "other")
            non_cxr_by_src.setdefault(src, []).append(i)

    weights = [1.0] * len(rows)
    if not cxr_idx or not non_cxr_by_src:
        return weights

    # Allocate cxr_ratio to CXR (preserving ChestX-Det emphasis over SIIM if both present)
    # and (1 - cxr_ratio) evenly across multi-modal sources.
    cxr_by_src: dict[str, list[int]] = {}
    for i in cxr_idx:
        src = str(rows[i].get("source") or "cxr")
        cxr_by_src.setdefault(src, []).append(i)
    n_cxr_src = len(cxr_by_src)
    for src, idxs in cxr_by_src.items():
        # Give ChestX-Det (13 classes) 3x total mass vs single-class SIIM if both exist
        share = cxr_ratio * 0.75 if "chestx" in src.lower() and n_cxr_src > 1 else cxr_ratio / n_cxr_src
        if "siim" in src.lower() and n_cxr_src > 1:
            share = cxr_ratio * 0.25
        per = share / float(len(idxs))
        for i in idxs:
            weights[i] = per

    rem = max(1.0 - cxr_ratio, 0.1)
    per_src_share = rem / float(len(non_cxr_by_src))
    for idxs in non_cxr_by_src.values():
        per = per_src_share / float(len(idxs))
        for i in idxs:
            weights[i] = per
    return weights


class SpatialMask2DDataset(Dataset):
    """Multi-modal 2D spatial grounding dataset with synchronized image + 20x20 patch-mask augmentations."""

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        image_size: int = 560,
        grid_size: int = 20,
        augment: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.base_dir = self.manifest_path.parent
        self.rows = load_jsonl(self.manifest_path)
        self.image_size = image_size
        self.grid_size = grid_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def _decode_mask(self, sparse_entries: list[Any]) -> np.ndarray:
        grid_n = self.grid_size * self.grid_size
        flat = np.zeros(grid_n, dtype=np.float32)
        for item in sparse_entries:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                idx_i = int(item[0])
                if 0 <= idx_i < grid_n:
                    flat[idx_i] = float(item[1]) / 255.0
            else:
                idx_i = int(item)
                if 0 <= idx_i < grid_n:
                    flat[idx_i] = 1.0
        return flat.reshape(self.grid_size, self.grid_size)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        img_path = Path(row["image"])
        if not img_path.is_absolute():
            img_path = self.base_dir / img_path
        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        pos_raw: dict[str, list[Any]] = row.get("pos_masks") or {}
        pos_masks: dict[str, np.ndarray] = {c: self._decode_mask(v) for c, v in pos_raw.items()}

        # Synchronized laterality-preserving random resized crop (identical box for RGB image & 20x20 masks)
        if self.augment and w >= 32 and h >= 32 and random.random() < 0.7:
            scale = random.uniform(0.88, 1.0)
            ratio = random.uniform(0.94, 1.06)
            cw_frac = min(1.0, max(0.5, scale * math.sqrt(ratio)))
            ch_frac = min(1.0, max(0.5, scale / math.sqrt(ratio)))
            left_frac = random.uniform(0.0, max(0.0, 1.0 - cw_frac))
            top_frac = random.uniform(0.0, max(0.0, 1.0 - ch_frac))

            x0 = int(round(left_frac * w))
            y0 = int(round(top_frac * h))
            x1 = max(x0 + 16, min(w, int(round((left_frac + cw_frac) * w))))
            y1 = max(y0 + 16, min(h, int(round((top_frac + ch_frac) * h))))
            img = img.crop((x0, y0, x1, y1))

            if pos_masks:
                g = self.grid_size
                gx0 = left_frac * g
                gy0 = top_frac * g
                gx1 = (left_frac + cw_frac) * g
                gy1 = (top_frac + ch_frac) * g
                new_masks: dict[str, np.ndarray] = {}
                for c, m in pos_masks.items():
                    m_pil = Image.fromarray((np.clip(m, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
                    m_crop = m_pil.crop((gx0, gy0, gx1, gy1)).resize((g, g), Image.Resampling.BILINEAR)
                    m_arr = np.array(m_crop, dtype=np.float32) / 255.0
                    if float(m_arr.max()) > 0.05:
                        new_masks[c] = m_arr
                pos_masks = new_masks

        if self.augment and random.random() < 0.7:
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.88, 1.12))
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.88, 1.12))

        if img.size != (self.image_size, self.image_size):
            img = img.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)

        return {
            "image": img,
            "pos_masks": pos_masks,
            "neg_concepts": list(row.get("neg_concepts") or []),
            "modality": str(row.get("modality") or "cxr"),
            "source": str(row.get("source") or "unknown"),
        }
