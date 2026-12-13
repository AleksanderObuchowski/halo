#!/usr/bin/env python3
"""Local 2-GPU vLLM structured clinical extraction for Radstral-1B v6 (ZERO external API calls).

Extracts dense clinical tuples from:
  - 2D ReXGradient reports (103,512 rows in sota_2d/train_v5.jsonl)
  - 3D CT-RATE + AbdomenAtlas + TotalSeg MRI reports (8,874 rows in sota_3d/train_v5.jsonl)

Outputs per record (JSONL, resumable every --chunk-size rows):
  - findings: list of {entity, polarity (present|absent|uncertain), laterality, zone, severity, size_bucket}
  - hard_neg_spatial: anatomically flipped EN report (laterality/zone/size flip)
  - hard_neg_polarity: entity/polarity flipped EN report
  - short_localized_en: concise 1-sentence localized summary (ideal for PadChest-GR / phrase retrieval)
  - short_localized_pl: natural Polish clinical summary (fixes LIDC-IDRI 3D PL & boosts multilingual!)

Usage:
  Pilot (50 records incl. row #295):
    CUDA_VISIBLE_DEVICES=0 ~/.venvs/vllm/bin/python extract_dense_annotations_vllm.py --pilot 50
  Full 2-GPU data-parallel:
    CUDA_VISIBLE_DEVICES=0 ... --split all --shard-idx 0 --num-shards 2 &
    CUDA_VISIBLE_DEVICES=1 ... --split all --shard-idx 1 --num-shards 2 &
"""

import argparse
import contextlib
import json
import logging
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

DATA_2D = Path.home() / "radstral_sota_data/sota_2d/train_v5.jsonl"
DATA_3D = Path.home() / "radstral_sota_data/sota_3d/train_v5.jsonl"
OUT_DIR = Path.home() / "radstral_v6/data/dense_annotations"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "Qwen/Qwen3.6-35B-A3B-FP8"

CXR24_ENTITIES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
    "Support_Devices",
    "Aortic_Enlargement",
    "Calcification",
    "ILD",
    "Lung_Opacity",
    "Fracture",
    # New v6 CXR-24 classes fixing VinDr EN regressions:
    "Mediastinal_Shift",
    "Pleural_Other",
    "Bone_Lesion",
    "Tracheal_Deviation",
    "Pericardial_Effusion",
    "Lymphadenopathy",
    "Bronchiectasis",
    "Normal_Study",
]

ABD12_ENTITIES = [
    "Splenomegaly",
    "Hepatomegaly",
    "Hepatic_Steatosis",
    "Liver_Lesion",
    "Kidney_Lesion",
    "Pancreas_Lesion",
    "Colon_Lesion",
    "Ascites",
    "Gallstones",
    "Aortic_Calcification",
    "Adrenal_Lesion",
    "Lymphadenopathy",
    "Hydronephrosis",
    "Renal_Cyst",
    "Normal_Study",
]


class FindingTuple(BaseModel):
    entity: str = Field(..., description="Canonical ontology entity name.")
    polarity: Literal["present", "absent", "uncertain"]
    laterality: Literal["none", "left", "right", "bilateral", "central"]
    zone: Literal[
        "none",
        "upper_apex",
        "mid",
        "lower_base",
        "hilar",
        "retrocardiac",
        "costophrenic",
        "mediastinal",
        "pleural",
        "diffuse",
        "organ_specific",
    ]
    severity: Literal["none", "minimal", "mild", "moderate", "severe"]
    size_bucket: Literal["none", "lt_4mm", "4_to_8mm", "gt_8mm", "mass_gt_30mm", "enlarged"]


class DenseReportAnnotation(BaseModel):
    findings: list[FindingTuple] = Field(default_factory=list, max_length=10)
    short_localized_en: str = Field(
        ...,
        description="Concise 1-sentence ENGLISH clinical summary preserving exact laterality, zone, severity, and mm sizes (<=35 words).",
    )
    short_localized_pl: str = Field(
        ...,
        description="Natural medical POLISH translation of short_localized_en (<=35 words, preserving side, zone, mm sizes).",
    )
    hard_neg_spatial: str = Field(
        ...,
        description="Natural ENGLISH counterfactual sentence flipping side (left<->right), zone (apex<->base), or nodule size (<4mm<->14mm) of a present finding; empty string if study is normal or has no localized finding.",
    )
    hard_neg_polarity: str = Field(
        ...,
        description="Natural ENGLISH counterfactual radiology sentence flipping 1-2 key present/absent findings (realistic radiology prose, not comma-separated labels).",
    )


_EXAMPLE_2D = (
    'Example input: "Findings: Mildly enlarged heart. No pleural effusion or pneumothorax. Subtle opacity at right upper lobe, pneumonia not excluded."\n'
    'Example output: {"findings":['
    '{"entity":"Cardiomegaly","polarity":"present","laterality":"central","zone":"mediastinal","severity":"mild","size_bucket":"enlarged"},'
    '{"entity":"Effusion","polarity":"absent","laterality":"bilateral","zone":"pleural","severity":"none","size_bucket":"none"},'
    '{"entity":"Pneumothorax","polarity":"absent","laterality":"bilateral","zone":"pleural","severity":"none","size_bucket":"none"},'
    '{"entity":"Lung_Opacity","polarity":"present","laterality":"right","zone":"upper_apex","severity":"mild","size_bucket":"none"},'
    '{"entity":"Pneumonia","polarity":"uncertain","laterality":"right","zone":"upper_apex","severity":"none","size_bucket":"none"}],'
    '"short_localized_en":"Mild cardiomegaly and subtle right upper lobe opacity, possible pneumonia; no pleural effusion or pneumothorax.",'
    '"short_localized_pl":"Łagodna kardiomegalia i dyskretne zacienienie w prawym górnym płacie, podejrzenie zapalenia płuc; bez płynu w opłucnej i odmy.",'
    '"hard_neg_spatial":"Mild cardiomegaly with subtle opacity at the left lower base; no pleural effusion or pneumothorax.",'
    '"hard_neg_polarity":"Normal cardiac silhouette and clear right upper lung field; moderate bilateral pleural effusions and right pneumothorax present."}'
)

_EXAMPLE_3D = (
    'Example input: "3D chest CT: A 10 mm spiculated nodule in the right upper lobe. No pleural effusion. Mild centrilobular emphysema."\n'
    'Example output: {"findings":['
    '{"entity":"Lung_Nodule","polarity":"present","laterality":"right","zone":"upper_apex","severity":"none","size_bucket":"gt_8mm"},'
    '{"entity":"Pleural_Effusion","polarity":"absent","laterality":"bilateral","zone":"pleural","severity":"none","size_bucket":"none"},'
    '{"entity":"Emphysema","polarity":"present","laterality":"bilateral","zone":"diffuse","severity":"mild","size_bucket":"none"}],'
    '"short_localized_en":"10 mm spiculated right upper lobe pulmonary nodule and mild emphysema; no pleural effusion.",'
    '"short_localized_pl":"Spikularny guzek płucny 10 mm w prawym górnym płacie i łagodna rozedma; bez płynu w jamach opłucnej.",'
    '"hard_neg_spatial":"A 3 mm smooth nodule in the left lower lobe with mild emphysema and no pleural effusion.",'
    '"hard_neg_polarity":"No pulmonary nodules or emphysema identified; moderate right-sided pleural effusion present."}'
)

SYSTEM_PROMPT_2D = (
    "You are an expert thoracic radiologist converting chest X-ray reports into compact single-line JSON.\n"
    "Canonical entities: " + ", ".join(CXR24_ENTITIES) + ".\n"
    "Strict rules:\n"
    "1) Extract up to 10 distinct key findings (do not duplicate entities). Use polarity='uncertain' for 'not excluded', 'possible', 'cannot rule out'.\n"
    "2) Set severity='none' and size_bucket='none' UNLESS explicitly stated in the report! NEVER invent sizes or severities.\n"
    "3) Watch closely for Mediastinal_Shift, Tracheal_Deviation, ILD, Calcification, Pleural_Other, Bone_Lesion, Support_Devices, Cardiomegaly, Effusion, Pneumothorax, Atelectasis, Consolidation, Edema, Nodule, Mass.\n"
    "4) short_localized_en MUST be in ENGLISH. short_localized_pl MUST be in natural clinical POLISH.\n"
    "5) hard_neg_spatial and hard_neg_polarity MUST be natural ENGLISH radiology sentences (not tag lists).\n"
    "6) Output ONLY compact single-line JSON with NO extra whitespace or newlines.\n" + _EXAMPLE_2D
)

SYSTEM_PROMPT_3D = (
    "You are an expert body & thoracic CT/MRI radiologist converting 3D radiology reports into compact single-line JSON.\n"
    "Chest CT canonical entities: Lung_Nodule, Lung_Opacity, Consolidation, Atelectasis, Pleural_Effusion, Pericardial_Effusion, Cardiomegaly, Emphysema, Bronchiectasis, Lymphadenopathy, Arterial_Calcification, Coronary_Calcification, Hiatal_Hernia, Fibrotic_Sequela, Mosaic_Attenuation, Peribronchial_Thickening, Interlobular_Septal_Thickening, Medical_Material, Pneumothorax, Mass.\n"
    "Abdominal CT/MRI canonical entities: " + ", ".join(ABD12_ENTITIES) + ".\n"
    "Strict rules:\n"
    "1) Extract up to 10 distinct key findings. For abdominal organs use zone='organ_specific' (NOT lung zones like upper_apex/retrocardiac!).\n"
    "2) Set severity='none' and size_bucket='none' UNLESS explicitly stated! For pulmonary nodules with mm/cm size, strictly classify into lt_4mm (<4mm), 4_to_8mm (4-8mm), gt_8mm (>8mm to 30mm), mass_gt_30mm (>30mm); use 'enlarged' for organomegaly/cardiomegaly/lymphadenopathy.\n"
    "3) short_localized_en MUST be in ENGLISH. short_localized_pl MUST be in natural clinical POLISH (e.g. 'guzek płucny 10 mm', 'powiększona śledziona', 'zmiana w lewej nerce 7 mm').\n"
    "4) hard_neg_spatial MUST flip side, lobe, or nodule size bucket in natural ENGLISH; hard_neg_polarity MUST flip 1-2 key findings in natural ENGLISH.\n"
    "5) Output ONLY compact single-line JSON with NO extra whitespace or newlines.\n" + _EXAMPLE_3D
)


def collect_records(split: str, pilot: int) -> list[dict]:
    records = []
    if split in ("2d", "all"):
        with DATA_2D.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                r = json.loads(line)
                if r.get("source") == "rexgradient":
                    txt = (r.get("text_long") or r.get("text_short") or "").strip()
                    if txt:
                        records.append(
                            {
                                "domain": "2d",
                                "row_idx": idx,
                                "id": r["id"],
                                "modality": r.get("modality", "radiograph"),
                                "text": txt[:1800],
                            }
                        )
    if split in ("3d", "all"):
        with DATA_3D.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                r = json.loads(line)
                txt = (r.get("text_long") or r.get("text_short") or "").strip()
                if txt:
                    records.append(
                        {
                            "domain": "3d",
                            "row_idx": idx,
                            "id": r["id"],
                            "modality": r.get("modality", "3D chest CT"),
                            "text": txt[:2400],
                        }
                    )

    if pilot > 0:
        # Pick row #295 explicitly + balanced mix of 2D ReXGradient and 3D (CT-RATE, AbdomenAtlas, TotalSeg MRI)
        r2d = [x for x in records if x["domain"] == "2d"]
        r3d_ct = [x for x in records if x["domain"] == "3d" and "chest" in x["modality"].lower()]
        r3d_abd = [x for x in records if x["domain"] == "3d" and "abdom" in x["modality"].lower()]
        r3d_mri = [x for x in records if x["domain"] == "3d" and "mri" in x["modality"].lower()]
        row295 = [x for x in r2d if x["row_idx"] == 295]
        other_2d = [x for x in r2d if x["row_idx"] != 295]
        selected = row295 + other_2d[: max(1, pilot - 20 - len(row295))] + r3d_ct[:10] + r3d_abd[:5] + r3d_mri[:5]
        return selected[:pilot]
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--split", choices=["2d", "3d", "all"], default="all")
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--chunk-size", type=int, default=2000)
    ap.add_argument("--max-tokens", type=int, default=1024)
    args = ap.parse_args()

    from transformers import AutoTokenizer  # noqa: PLC0415 - optional preprocessing dependency
    from vllm import LLM, SamplingParams  # noqa: PLC0415 - optional preprocessing dependency
    from vllm.sampling_params import StructuredOutputsParams  # noqa: PLC0415 - optional preprocessing dependency

    all_recs = collect_records(args.split, args.pilot)
    if args.num_shards > 1:
        my_recs = [r for i, r in enumerate(all_recs) if i % args.num_shards == args.shard_idx]
    else:
        my_recs = all_recs

    out_name = (
        f"pilot_{args.pilot}.jsonl"
        if args.pilot > 0
        else f"dense_{args.split}_shard{args.shard_idx}of{args.num_shards}.jsonl"
    )
    out_path = OUT_DIR / out_name

    # Resume support
    done_ids = set()
    if out_path.exists() and args.pilot == 0:
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                with contextlib.suppress(Exception):
                    done_ids.add(json.loads(line)["id"])
    todo = [r for r in my_recs if r["id"] not in done_ids]
    logging.info(
        "%s",
        f"[Extract] model={args.model} | shard={args.shard_idx}/{args.num_shards} | "
        f"total={len(my_recs)} | done={len(done_ids)} | todo={len(todo)} | out={out_path}",
    )
    if not todo:
        logging.info("%s", "[Extract] Nothing left to do!")
        return

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        max_model_len=3072,
        gpu_memory_utilization=0.88,
        max_num_seqs=256,
        trust_remote_code=True,
        enable_prefix_caching=True,
        language_model_only=True,
    )

    schema = DenseReportAnnotation.model_json_schema()
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        structured_outputs=StructuredOutputsParams(json=schema),
    )

    def make_prompt(rec: dict) -> str:
        sys_p = SYSTEM_PROMPT_2D if rec["domain"] == "2d" else SYSTEM_PROMPT_3D
        user_p = f"Modality: {rec['modality']}\nReport:\n{rec['text']}"
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    mode = "w" if args.pilot > 0 else "a"
    t0 = time.time()
    n_valid = 0
    n_err = 0

    with out_path.open(mode, encoding="utf-8") as fout:
        for s in range(0, len(todo), args.chunk_size):
            chunk = todo[s : s + args.chunk_size]
            prompts = [make_prompt(r) for r in chunk]
            outputs = llm.generate(prompts, sampling)
            for rec, out in zip(chunk, outputs, strict=False):
                raw_txt = out.outputs[0].text.strip()
                parsed = None
                try:
                    parsed = DenseReportAnnotation.model_validate_json(raw_txt).model_dump()
                    n_valid += 1
                except Exception:
                    try:
                        parsed = json.loads(raw_txt)
                        n_valid += 1
                    except Exception as e:
                        n_err += 1
                        parsed = {"error": str(e)[:120], "raw": raw_txt[:300]}
                row_out = {
                    "id": rec["id"],
                    "domain": rec["domain"],
                    "row_idx": rec["row_idx"],
                    "modality": rec["modality"],
                    "annotation": parsed,
                }
                fout.write(json.dumps(row_out, ensure_ascii=False) + "\n")
            fout.flush()
            done_now = s + len(chunk)
            elapsed = time.time() - t0
            rate = done_now / max(elapsed, 1e-3)
            eta = (len(todo) - done_now) / max(rate, 1e-3)
            logging.info(
                "%s",
                f"  [shard {args.shard_idx}] {done_now}/{len(todo)} ({done_now / len(todo) * 100:.1f}%) | "
                f"valid={n_valid} err={n_err} | {rate:.1f} rep/s | ETA={eta / 60:.1f}m",
            )

    logging.info(
        "%s",
        f"[Extract DONE] shard={args.shard_idx} | valid={n_valid} err={n_err} | total_time={(time.time() - t0) / 60:.1f}m",
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
