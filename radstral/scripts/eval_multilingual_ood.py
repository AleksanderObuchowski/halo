#!/usr/bin/env python3
"""Multilingual (EN / ES / PL) zero-shot External OOD evaluation for CheXpert, VinDr-CXR, and LIDC-IDRI.

Uses the exact frozen manifests in `data/external_ood_eval/` without modifying them, comparing
English, Spanish, and Polish clinical prompt performance across Radstral and medical baselines.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import torch
from external_ood_encoders import load_biomedclip, load_medimageinsight, load_medsiglip
from external_ood_metrics import classification, read_jsonl, save_json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))
from eval_radstral import CLIPSTRAL_REPO, ClipstralEvaluator  # noqa: E402

logger = logging.getLogger(__name__)

# Clinically accurate translations for CheXpert, VinDr-CXR, and LIDC-IDRI label taxonomies.
LABEL_TRANSLATIONS: dict[str, dict[str, str]] = {
    "es": {
        "No Finding": "sin hallazgos anormales",
        "Enlarged Cardiomediastinum": "ensanchamiento cardiomediastínico",
        "Cardiomegaly": "cardiomegalia",
        "Lung Opacity": "opacidad pulmonar",
        "Lung Lesion": "lesión pulmonar",
        "Edema": "edema pulmonar",
        "Consolidation": "consolidación pulmonar",
        "Pneumonia": "neumonía",
        "Atelectasis": "atelectasia",
        "Pneumothorax": "neumotórax",
        "Pleural Effusion": "derrame pleural",
        "Pleural effusion": "derrame pleural",
        "Pleural Other": "otra alteración pleural",
        "Fracture": "fractura",
        "Support Devices": "dispositivos de soporte",
        "Aortic enlargement": "dilatación aórtica",
        "Calcification": "calcificación",
        "ILD": "enfermedad pulmonar intersticial",
        "Infiltration": "infiltrado pulmonar",
        "Mediastinal shift": "desplazamiento mediastínico",
        "Nodule/Mass": "nódulo o masa pulmonar",
        "Other lesion": "otra lesión torácica",
        "Pleural thickening": "engrosamiento pleural",
        "Pulmonary fibrosis": "fibrosis pulmonar",
        "Lung nodule": "nódulo pulmonar",
        "Lung nodule at least 8 mm": "nódulo pulmonar de al menos 8 mm",
    },
    "pl": {
        "No Finding": "bez nieprawidłowości",
        "Enlarged Cardiomediastinum": "poszerzenie cienia śródpiersia",
        "Cardiomegaly": "kardiomegalia",
        "Lung Opacity": "zacienienie płucne",
        "Lung Lesion": "zmiana w płucu",
        "Edema": "obrzęk płuc",
        "Consolidation": "konsolidacja miąższu płucnego",
        "Pneumonia": "zapalenie płuc",
        "Atelectasis": "niedodma płuca",
        "Pneumothorax": "odma opłucnowa",
        "Pleural Effusion": "płyn w jamie opłucnej",
        "Pleural effusion": "płyn w jamie opłucnej",
        "Pleural Other": "inne zmiany opłucnowe",
        "Fracture": "złamanie",
        "Support Devices": "elementy podtrzymujące i cewniki",
        "Aortic enlargement": "poszerzenie aorty",
        "Calcification": "zwapnienia",
        "ILD": "choroba śródmiąższowa płuc",
        "Infiltration": "naciek zapalny w płucach",
        "Mediastinal shift": "przemieszczenie śródpiersia",
        "Nodule/Mass": "guzek lub guz płuca",
        "Other lesion": "inna zmiana ogniskowa",
        "Pleural thickening": "zgrubienie opłucnej",
        "Pulmonary fibrosis": "włóknienie płuc",
        "Lung nodule": "guzek płucny",
        "Lung nodule at least 8 mm": "guzek płucny o średnicy co najmniej 8 mm",
    },
}

MODALITY_BY_LANG = {
    "en": {"cxr": "Chest X-ray", "ct": "Chest CT"},
    "es": {"cxr": "Radiografía de tórax", "ct": "TC torácica"},
    "pl": {"cxr": "RTG klatki piersiowej", "ct": "Tomografia komputerowa klatki piersiowej"},
}


def build_multilingual_pairs(labels: list[str], modality_key: str, lang: str) -> list[str]:
    mod = MODALITY_BY_LANG[lang][modality_key]
    pairs: list[str] = []
    for label in labels:
        if lang == "en":
            if label == "No Finding":
                pairs += [f"{mod} with no abnormal findings.", f"{mod} with abnormal findings."]
            else:
                pairs += [f"{mod} showing {label.lower()}.", f"{mod} with no evidence of {label.lower()}."]
        elif lang == "es":
            term = LABEL_TRANSLATIONS["es"].get(label, label.lower())
            if label == "No Finding":
                pairs += [f"{mod} sin hallazgos anormales.", f"{mod} con hallazgos anormales."]
            else:
                pairs += [f"{mod} que muestra {term}.", f"{mod} sin evidencia de {term}."]
        elif lang == "pl":
            term = LABEL_TRANSLATIONS["pl"].get(label, label.lower())
            if label == "No Finding":
                pairs += [f"{mod} bez zmian patologicznych.", f"{mod} ze zmianami patologicznymi."]
            else:
                pairs += [f"{mod} wykazujące: {term}.", f"{mod} bez cech: {term}."]
        else:
            raise ValueError(f"Unsupported language: {lang}")
    return pairs


def load_model(args: argparse.Namespace):
    if args.checkpoint or args.baseline == "base":
        return ClipstralEvaluator(args.checkpoint or CLIPSTRAL_REPO, image_size=args.image_size)
    factories = {
        "medimageinsight": load_medimageinsight,
        "medsiglip": load_medsiglip,
        "biomedclip": load_biomedclip,
    }
    return factories[args.baseline]()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    model_grp = parser.add_mutually_exclusive_group(required=True)
    model_grp.add_argument("--checkpoint")
    model_grp.add_argument("--baseline", choices=("base", "medsiglip", "biomedclip", "medimageinsight"))
    parser.add_argument("--ood-dir", type=Path, default=Path("/ai/projects/neuroai/radstral/data/external_ood_eval"))
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=560)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--volume-batch-size", type=int, default=2)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("chexpert", "vindr_cxr", "lidc_idri"),
        default=("chexpert", "vindr_cxr", "lidc_idri"),
    )
    parser.add_argument("--languages", nargs="+", choices=("en", "es", "pl"), default=("en", "es", "pl"))
    args = parser.parse_args()

    torch.set_num_threads(4)
    encoder = load_model(args)
    output: dict = {
        "config": {
            "model": args.checkpoint or args.baseline,
            "clipstral_image_size": args.image_size,
            "languages": list(args.languages),
            "bootstrap_replicates": args.bootstrap,
            "seed": args.seed,
        },
        "datasets": {},
    }

    for name in args.datasets:
        manifest = args.ood_dir / f"{name}.jsonl"
        metadata = json.loads((args.ood_dir / f"{name}.stats.json").read_text())
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        rows = read_jsonl(manifest)
        if name == "lidc_idri":
            mode = "3d" if isinstance(encoder, ClipstralEvaluator) else "2d_mean"
            images = encoder.encode_volumes_3d(
                [args.ood_dir / r["volume_path"] for r in rows], mode=mode, batch_size=args.volume_batch_size
            )
            mod_key = "ct"
        else:
            mode = "2d"
            images = encoder.encode_images([args.ood_dir / r["image"] for r in rows], batch_size=args.batch_size)
            mod_key = "cxr"

        label_sets = metadata["label_sets"]
        labels = list(dict.fromkeys(lbl for subset in label_sets.values() for lbl in subset))
        lang_results = {}
        for lang in args.languages:
            pairs = build_multilingual_pairs(labels, mod_key, lang)
            text_embs = encoder.encode_texts(pairs)
            scores = images @ (text_embs[0::2] - text_embs[1::2]).T
            lang_results[lang] = classification(rows, labels, scores, label_sets, args.bootstrap, args.seed)
            summary_auroc = lang_results[lang]["macro"].get("competition", lang_results[lang]["macro"]["all"])["auroc"]
            logger.info("%s [%s]: macro AUROC = %.4f", name, lang, summary_auroc)

        output["datasets"][name] = {
            "manifest_sha256": digest,
            "encoding": mode,
            "by_language": lang_results,
        }
        save_json(args.out_json, output)

    logger.info("Saved multilingual OOD results -> %s", args.out_json)


if __name__ == "__main__":
    main()
