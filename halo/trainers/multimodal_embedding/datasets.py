"""Fork-safe 2D and 3D radiology datasets for Halo multimodal contrastive embedding training."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

_KNOWN_NORMAL_ONTOLOGIES = frozenset({"nih14", "cxr14_rex", "ct_rate_18"})


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read non-empty JSON lines from ``path``."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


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


class Radiology2DDataset(Dataset):
    """2D radiology image-text dataset with pure-PIL worker pre-resizing and short/long text sampling."""

    def __init__(
        self,
        data_dir: Path,
        jsonl_name: str = "train.jsonl",
        short_text_prob: float = 0.4,
        image_size: int | None = None,
    ) -> None:
        self.data_dir = data_dir
        self.rows = load_jsonl(data_dir / jsonl_name)
        self.short_text_prob = short_text_prob
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        img = Image.open(self.data_dir / row["image"]).convert("RGB")
        if self.image_size is not None and max(img.size) > self.image_size:
            img.thumbnail((self.image_size, self.image_size), Image.BICUBIC)
        use_short = bool(row.get("text_short")) and random.random() < self.short_text_prob
        text = row["text_short"] if use_short else row["text_long"]
        pos_labels = row.get("pos_labels") or []
        ontology = row.get("known_ontology")
        return {
            "image": img,
            "text": text,
            "hard_neg_text": row.get("hard_neg_text"),
            "meta": {
                "patient_id": row.get("patient_id"),
                "known_ontology": ontology,
                "pos_labels": pos_labels,
                "is_normal": len(pos_labels) == 0 and ontology in _KNOWN_NORMAL_ONTOLOGIES,
            },
        }


class Delta2DDataset(Dataset):
    """Pairwise 2D visual-difference dataset for RadDelta and Composed Image Retrieval."""

    def __init__(
        self,
        data_dir: Path,
        jsonl_name: str = "train_delta_pairs.jsonl",
        image_size: int | None = None,
    ) -> None:
        self.data_dir = data_dir
        self.rows = load_jsonl(data_dir / jsonl_name)
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        img_a = Image.open(self.data_dir / row["image_a"]).convert("RGB")
        img_b = Image.open(self.data_dir / row["image_b"]).convert("RGB")
        if self.image_size is not None:
            if max(img_a.size) > self.image_size:
                img_a.thumbnail((self.image_size, self.image_size), Image.BICUBIC)
            if max(img_b.size) > self.image_size:
                img_b.thumbnail((self.image_size, self.image_size), Image.BICUBIC)
        added = sorted(row.get("added_findings") or [])
        removed = sorted(row.get("removed_findings") or [])
        return {
            "image_a": img_a,
            "image_b": img_b,
            "delta_text_ab": row["delta_text_ab"],
            "delta_text_ba": row["delta_text_ba"],
            "delta_key": f"+{','.join(added)}|-{','.join(removed)}",
        }


class Radiology3DCTDataset(Dataset):
    """3D CT multi-window HU volume dataset stored as (T, 3, H, W) uint8 ``frames`` archives."""

    def __init__(self, data_dir: Path, jsonl_name: str = "train.jsonl", short_text_prob: float = 0.45) -> None:
        self.data_dir = data_dir
        self.rows = load_jsonl(data_dir / jsonl_name)
        self.short_text_prob = short_text_prob

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        frames = np.load(self.data_dir / row["volume_path"])["frames"]
        use_short = bool(row.get("text_short")) and random.random() < self.short_text_prob
        text = row["text_short"] if use_short else row["text_long"]
        pos_labels = row.get("pos_labels") or []
        ontology = row.get("known_ontology", "ct_rate_18")
        return {
            "frames": torch.from_numpy(frames),
            "text": text,
            "hard_neg_text": row.get("hard_neg_text"),
            "meta": {
                "patient_id": row.get("patient_id"),
                "known_ontology": ontology,
                "pos_labels": pos_labels,
                "is_normal": len(pos_labels) == 0 and ontology in _KNOWN_NORMAL_ONTOLOGIES,
            },
        }


class Delta3DCTDataset(Dataset):
    """Pairwise 3D CT visual-difference dataset for volumetric RadDelta training."""

    def __init__(self, data_dir: Path, jsonl_name: str = "train_delta_3d.jsonl") -> None:
        self.data_dir = data_dir
        self.rows = load_jsonl(data_dir / jsonl_name)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        vol_a = row.get("volume_a_path") or row["volume_a"]
        vol_b = row.get("volume_b_path") or row["volume_b"]
        fa = np.load(self.data_dir / vol_a)["frames"]
        fb = np.load(self.data_dir / vol_b)["frames"]
        added = sorted(row.get("added_labels") or row.get("added_findings") or [])
        removed = sorted(row.get("removed_labels") or row.get("removed_findings") or [])
        if "delta_text_ab" in row and "delta_text_ba" in row:
            t_ab, t_ba = row["delta_text_ab"], row["delta_text_ba"]
        else:
            t_ab, t_ba = format_3d_delta_texts(added, removed)
        return {
            "frames_a": torch.from_numpy(fa),
            "frames_b": torch.from_numpy(fb),
            "delta_text_ab": t_ab,
            "delta_text_ba": t_ba,
            "delta_key": f"+{','.join(added)}|-{','.join(removed)}",
        }
