#!/usr/bin/env python3
"""Mine visually hard and same-patient longitudinal RadDelta 2D pairs using Clipstral embeddings.

Pairs frontal CXRs that share very high visual similarity (same body habitus, view, exposure, or
the exact same patient across longitudinal visits) while differing by 1-2 confirmed thoracic findings.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel

logger = logging.getLogger(__name__)

NIH14_DISPLAY: dict[str, str] = {
    "Atelectasis": "atelectasis",
    "Cardiomegaly": "cardiomegaly",
    "Consolidation": "pulmonary consolidation",
    "Edema": "pulmonary edema",
    "Effusion": "pleural effusion",
    "Emphysema": "pulmonary emphysema",
    "Fibrosis": "pulmonary fibrosis",
    "Hernia": "hiatal hernia",
    "Infiltration": "pulmonary infiltration",
    "Mass": "a lung mass",
    "Nodule": "a pulmonary nodule",
    "Pleural_Thickening": "pleural thickening",
    "Pneumonia": "pneumonia",
    "Pneumothorax": "pneumothorax",
}

_ADD_TEMPLATES: tuple[str, ...] = (
    "Compared to the reference radiograph, the target scan additionally shows {added}.",
    "New interval finding of {added} compared with the baseline chest X-ray.",
    "The target chest radiograph demonstrates newly present {added}.",
)

_REM_TEMPLATES: tuple[str, ...] = (
    "Compared to the reference radiograph, {removed} is no longer evident.",
    "Interval resolution of {removed} relative to the reference chest X-ray.",
    "The target chest radiograph no longer demonstrates {removed}.",
)

_BOTH_TEMPLATES: tuple[str, ...] = (
    "Compared to the reference chest X-ray, the target radiograph additionally shows {added} while {removed} is no longer evident.",
    "Interval development of {added} with resolution of {removed} on the comparison radiograph.",
    "The target scan demonstrates new {added} and no longer shows {removed}.",
)


def _join_findings(labels: list[str]) -> str:
    names = [NIH14_DISPLAY.get(x, x.replace("_", " ").lower()) for x in labels]
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def format_delta_text(added: list[str], removed: list[str], rng: random.Random) -> str:
    if added and removed:
        return rng.choice(_BOTH_TEMPLATES).format(added=_join_findings(added), removed=_join_findings(removed))
    if added:
        return rng.choice(_ADD_TEMPLATES).format(added=_join_findings(added))
    if removed:
        return rng.choice(_REM_TEMPLATES).format(removed=_join_findings(removed))
    return "Compared to the reference radiograph, thoracic findings are unchanged."


_CLIPSTRAL_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIPSTRAL_STD = (0.26862954, 0.26130258, 0.27577711)


class _ImgDataset(Dataset):
    def __init__(self, data_dir: Path, rows: list[dict[str, Any]], image_size: int = 224) -> None:
        self.data_dir = data_dir
        self.rows = rows
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[int, torch.Tensor]:
        with Image.open(self.data_dir / self.rows[idx]["image"]) as im:
            im = im.convert("RGB").resize((self.image_size, self.image_size), Image.BICUBIC)
            arr = np.array(im, dtype=np.uint8, copy=True)
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        return idx, tensor


def _collate(batch: list[tuple[int, torch.Tensor]]) -> tuple[list[int], torch.Tensor]:
    return [b[0] for b in batch], torch.stack([b[1] for b in batch], dim=0)


_FRONTAL_VIEWS = frozenset(
    {
        "PA",
        "AP",
        "FRONTAL",
        "POSTERO_ANTERIOR",
        "ANTERO_POSTERIOR",
        "AP SUPINE",
        "AP ERECT",
        "AP SEMI-ERECT",
        "PA ERECT",
        "PA/AP",
        "AP/PA",
        "FRONTAL/PA",
        "FRONTAL/AP",
    }
)


def _is_frontal_cxr(row: dict[str, Any]) -> bool:
    ont = row.get("known_ontology")
    if ont not in ("nih14", "cxr14_rex"):
        return False
    raw_view = str(row.get("view") or "").strip().upper()
    if not raw_view:
        return ont == "nih14"
    return raw_view in _FRONTAL_VIEWS


def _valid_label_delta(row_a: dict[str, Any], row_b: dict[str, Any]) -> tuple[list[str], list[str]] | None:
    """Return confirmed (added, removed) findings from A->B respecting ReXGradient partial ontologies."""
    pa = set(row_a.get("pos_labels") or [])
    pb = set(row_b.get("pos_labels") or [])
    if pa == pb:
        return None
    ont_a = row_a.get("known_ontology")
    ont_b = row_b.get("known_ontology")
    na = set(row_a.get("neg_labels") or [])
    nb = set(row_b.get("neg_labels") or [])
    explicit_norm_a = bool(row_a.get("explicit_normal", False))
    explicit_norm_b = bool(row_b.get("explicit_normal", False))

    added = sorted(pb - pa)
    removed = sorted(pa - pb)
    if not (1 <= len(added) + len(removed) <= 2):
        return None

    # For ReXGradient, ensure every "added" finding was confirmed absent in A and every "removed" confirmed absent in B.
    if ont_a == "cxr14_rex" and not explicit_norm_a and any(lbl not in na for lbl in added):
        return None
    if ont_b == "cxr14_rex" and not explicit_norm_b and any(lbl not in nb for lbl in removed):
        return None
    return added, removed


@torch.no_grad()
def encode_images(
    data_dir: Path,
    rows: list[dict[str, Any]],
    encoder_name: str,
    batch_size: int = 512,
    image_size: int = 224,
    num_workers: int = 16,
) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(encoder_name, trust_remote_code=True, dtype=torch.bfloat16).to(device).eval()
    mean = torch.tensor(_CLIPSTRAL_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(_CLIPSTRAL_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    ds = _ImgDataset(data_dir, rows, image_size=image_size)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_collate,
        pin_memory=(device.type == "cuda"),
        persistent_workers=False,
    )
    embs = np.zeros((len(rows), 1024), dtype=np.float32)

    done = 0
    for step, (idxs, pix_u8) in enumerate(dl, start=1):
        pix = (pix_u8.to(device, non_blocking=True).float() / 255.0 - mean) / std
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            feat = model.get_image_features(pix.to(torch.bfloat16))
        feat = F.normalize(feat.float(), p=2, dim=-1).cpu().numpy()
        embs[idxs] = feat
        done += len(idxs)
        if step % 50 == 0 or done == len(rows):
            logger.info("Encoded %d / %d CXR images...", done, len(rows))
    return embs


def main() -> None:
    ap = argparse.ArgumentParser(description="Mine visually hard & longitudinal RadDelta 2D pairs.")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--encoder", type=str, default="mistralai/Mistral-Multimodal-Embed-1B")
    ap.add_argument("--out-name", type=str, default="train_delta_pairs_hard.jsonl")
    ap.add_argument("--target-pairs", type=int, default=120000)
    ap.add_argument("--topk", type=int, default=80)
    ap.add_argument("--min-sim", type=float, default=0.72)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--num-workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rng = random.Random(args.seed)
    all_rows = [
        json.loads(line) for line in (args.data_dir / "train.jsonl").open("r", encoding="utf-8") if line.strip()
    ]
    cxr_rows = [r for r in all_rows if _is_frontal_cxr(r)]
    logger.info("Loaded %d frontal CXR rows from %s", len(cxr_rows), args.data_dir / "train.jsonl")

    # 1. Exact same-patient longitudinal label-change pairs (gold-standard visual delta!).
    by_patient: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(cxr_rows):
        pid = row.get("patient_id")
        if pid:
            by_patient[f"{row.get('source', '')}:{pid}"].append(idx)

    pairs: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    def _add_pair(i: int, j: int, added: list[str], removed: list[str], mining_kind: str, sim_val: float) -> bool:
        ra, rb = cxr_rows[i], cxr_rows[j]
        key = (ra["image"], rb["image"]) if ra["image"] < rb["image"] else (rb["image"], ra["image"])
        if key in seen_pairs:
            return False
        seen_pairs.add(key)
        pa = sorted(ra.get("pos_labels") or [])
        pb = sorted(rb.get("pos_labels") or [])
        ptype = "sick_vs_sick" if (pa and pb) else "normal_vs_sick"
        pairs.append(
            {
                "id": f"raddelta:{mining_kind}:{len(pairs)}",
                "image_a": ra["image"],
                "image_b": rb["image"],
                "pos_a": pa,
                "pos_b": pb,
                "added_findings": added,
                "removed_findings": removed,
                "delta_text_ab": format_delta_text(added, removed, rng),
                "delta_text_ba": format_delta_text(removed, added, rng),
                "pair_type": ptype,
                "mining_kind": mining_kind,
                "visual_sim": round(float(sim_val), 4),
            }
        )
        return True

    longitudinal_candidates: list[tuple[int, int, list[str], list[str]]] = []
    for idxs in by_patient.values():
        if len(idxs) < 2:
            continue
        cap_idxs = idxs[:12]
        for a_pos in range(len(cap_idxs)):
            for b_pos in range(a_pos + 1, len(cap_idxs)):
                i, j = cap_idxs[a_pos], cap_idxs[b_pos]
                delta = _valid_label_delta(cxr_rows[i], cxr_rows[j])
                if delta is not None:
                    longitudinal_candidates.append((i, j, delta[0], delta[1]))
    rng.shuffle(longitudinal_candidates)
    max_longitudinal = min(len(longitudinal_candidates), args.target_pairs // 2)
    for i, j, added, removed in longitudinal_candidates[:max_longitudinal]:
        _add_pair(i, j, added, removed, "same_patient", 1.0)
    logger.info(
        "Mined %d same-patient longitudinal delta pairs (from %d candidates).",
        len(pairs),
        len(longitudinal_candidates),
    )

    # 2. Visual nearest-neighbor hard-pair mining on GPU using Clipstral embeddings.
    embs = encode_images(
        args.data_dir,
        cxr_rows,
        args.encoder,
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    emb_t = torch.from_numpy(embs).to(device)

    # Prioritize abnormal queries & rare classes so every pathology has dense hard pairs.
    label_counts: Counter[str] = Counter()
    for r in cxr_rows:
        for lbl in r.get("pos_labels") or []:
            label_counts[lbl] += 1
    query_order = list(range(len(cxr_rows)))
    query_order.sort(
        key=lambda idx: (
            0 if cxr_rows[idx].get("pos_labels") else 1,
            min((label_counts[lbl] for lbl in (cxr_rows[idx].get("pos_labels") or [])), default=10**9),
            rng.random(),
        )
    )

    chunk_q = 1024
    per_query_cap = 3
    class_pair_counts: Counter[str] = Counter()
    for p in pairs:
        for lbl in p["added_findings"] + p["removed_findings"]:
            class_pair_counts[lbl] += 1

    for start in range(0, len(query_order), chunk_q):
        if len(pairs) >= args.target_pairs:
            break
        q_idxs = query_order[start : start + chunk_q]
        q_emb = emb_t[q_idxs]
        sims = q_emb @ emb_t.t()
        top_vals, top_ids = torch.topk(sims, k=min(args.topk + 1, len(cxr_rows)), dim=-1)
        top_vals_np = top_vals.cpu().numpy()
        top_ids_np = top_ids.cpu().numpy()

        for row_offset, i in enumerate(q_idxs):
            if len(pairs) >= args.target_pairs:
                break
            added_for_q = 0
            for k_pos in range(1, top_ids_np.shape[1]):
                j = int(top_ids_np[row_offset, k_pos])
                sim_val = float(top_vals_np[row_offset, k_pos])
                if sim_val < args.min_sim:
                    break
                if i == j:
                    continue
                delta = _valid_label_delta(cxr_rows[i], cxr_rows[j])
                if delta is None:
                    continue
                added, removed = delta
                if _add_pair(i, j, added, removed, "visual_hard_nn", sim_val):
                    for lbl in added + removed:
                        class_pair_counts[lbl] += 1
                    added_for_q += 1
                    if added_for_q >= per_query_cap:
                        break

    rng.shuffle(pairs)
    out_path = args.data_dir / args.out_name
    with out_path.open("w", encoding="utf-8") as handle:
        for row in pairs:
            handle.write(json.dumps(row) + "\n")

    summary = {
        "total_pairs": len(pairs),
        "by_mining_kind": dict(Counter(p["mining_kind"] for p in pairs)),
        "by_pair_type": dict(Counter(p["pair_type"] for p in pairs)),
        "by_delta_class": dict(sorted(class_pair_counts.items())),
        "mean_visual_sim": float(np.mean([p["visual_sim"] for p in pairs])) if pairs else 0.0,
    }
    (args.data_dir / "hard_delta_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Wrote %d hard-mined RadDelta pairs -> %s", len(pairs), out_path)
    logger.info("%s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
