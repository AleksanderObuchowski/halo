"""Frozen zero-shot external radiograph and LIDC-IDRI evaluation."""

import argparse
import hashlib
import json
import logging
import os
import sys
from pathlib import Path

import torch
from external_ood_encoders import load_biomedclip, load_medimageinsight, load_medsiglip
from external_ood_metrics import classification, read_jsonl, retrieval, save_json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))
from eval_radstral import CLIPSTRAL_REPO, ClipstralEvaluator  # noqa: E402

logger = logging.getLogger(__name__)

DATASETS = ("chexpert", "iu_xray", "vindr_cxr", "padchest_gr", "lidc_idri")


def load_model(args):
    if args.checkpoint or args.baseline == "base":
        return ClipstralEvaluator(args.checkpoint or CLIPSTRAL_REPO, image_size=args.image_size)
    factories = {
        "medimageinsight": load_medimageinsight,
        "medsiglip": load_medsiglip,
        "biomedclip": load_biomedclip,
    }
    return factories[args.baseline]()


def classification_scores(model, image_embs, labels, modality):
    pairs = []
    for label in labels:
        if label == "No Finding":
            pairs += [f"{modality} with no abnormal findings.", f"{modality} with abnormal findings."]
        else:
            pairs += [f"{modality} showing {label.lower()}.", f"{modality} with no evidence of {label.lower()}."]
    text = model.encode_texts(pairs)
    return image_embs @ (text[0::2] - text[1::2]).T


def evaluate(model, name, rows, metadata, args):
    if name == "lidc_idri":
        mode = "3d" if isinstance(model, ClipstralEvaluator) else "2d_mean"
        images = model.encode_volumes_3d(
            [args.ood_dir / row["volume_path"] for row in rows], mode=mode, batch_size=args.volume_batch_size
        )
    else:
        mode = "2d"
        images = model.encode_images([args.ood_dir / row["image"] for row in rows], batch_size=args.batch_size)
    metrics = {}
    if "label_sets" in metadata:
        label_sets = metadata["label_sets"]
        labels = list(dict.fromkeys(label for subset in label_sets.values() for label in subset))
        modality = "Chest CT" if name == "lidc_idri" else "Chest X-ray"
        scores = classification_scores(model, images, labels, modality)
        metrics["classification"] = classification(rows, labels, scores, label_sets, args.bootstrap, args.seed)
    for language, field in (("en", "report"), ("en", "report_en"), ("es", "report_es")):
        selected = [i for i, row in enumerate(rows) if row.get(field)]
        if selected:
            texts = model.encode_texts([rows[i][field] for i in selected])
            metrics[f"retrieval_{language}"] = retrieval(
                images[selected] @ texts.T, [rows[i] for i in selected], (1, 5, 10), args.bootstrap, args.seed
            )
    return dict(encoding=mode, **metrics)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--checkpoint")
    model.add_argument("--baseline", choices=("base", "medsiglip", "biomedclip", "medimageinsight"))
    parser.add_argument("--ood-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument(
        "--image-size", type=int, default=448, help="Clipstral input size. Other models use native size."
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--volume-batch-size", type=int, default=2)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        parser.error("Set CUDA_VISIBLE_DEVICES=1 before evaluating")
    if min(args.bootstrap, args.batch_size, args.volume_batch_size, args.image_size) < 1:
        parser.error("sizes and bootstrap replicates must be positive")
    torch.set_num_threads(4)
    config = {
        "model": args.checkpoint or args.baseline,
        "clipstral_image_size": args.image_size,
        "bootstrap_replicates": args.bootstrap,
        "seed": args.seed,
    }
    output = {"config": config, "datasets": {}}
    if args.out_json.exists():
        output = json.loads(args.out_json.read_text())
        if output["config"] != config:
            raise ValueError("Output already exists with different evaluation settings")
    encoder = None
    for name in args.datasets:
        manifest = args.ood_dir / f"{name}.jsonl"
        metadata = json.loads((args.ood_dir / f"{name}.stats.json").read_text())
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        if output["datasets"].get(name, {}).get("manifest_sha256") == digest:
            continue
        if encoder is None:
            encoder = load_model(args)
        logger.info("Evaluating %s", name)
        rows = read_jsonl(manifest)
        result = evaluate(encoder, name, rows, metadata, args)
        output["datasets"][name] = dict(manifest_sha256=digest, **result)
        save_json(args.out_json, output)
        logger.info("Saved %s to %s", name, args.out_json)


if __name__ == "__main__":
    main()
