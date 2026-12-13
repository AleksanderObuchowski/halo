"""Evaluate frozen image-text models on extended radiology benchmarks."""

import argparse
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path

import numpy as np
import torch
from eval_external_ood import ClipstralEvaluator, classification_scores
from eval_radstral import normalize_video_uint8_to_clipstral
from external_ood_encoders import (
    BIOMEDCLIP,
    MEDIMAGEINSIGHT,
    MEDIMAGEINSIGHT_REVISION,
    MEDSIGLIP,
    load_biomedclip,
    load_medimageinsight,
    load_medsiglip,
)
from external_ood_metrics import classification, read_jsonl, retrieval, save_json
from huggingface_hub import snapshot_download
from torch.nn import functional as F

LOGGER = logging.getLogger(__name__)
DATASETS = ("padchest_gr_es", "totalseg_mri_heldout", "abdomen_atlas_heldout")
MODALITIES = {"totalseg_mri_heldout": "MRI", "abdomen_atlas_heldout": "Abdominal CT"}
BASE_REPO = "mistralai/Mistral-Multimodal-Embed-1B"
BASE_REVISION = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"
MEDSIGLIP_REVISION = "9cea28a1a1195f665105faa6e8544c112fd960a4"
BIOMEDCLIP_REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"
BIOMEDCLIP_TOKENIZER = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
BIOMEDCLIP_TOKENIZER_REVISION = "d673b8835373c6fa116d6d8006b33d48734e305d"
BASELINES = {
    "biomedclip": (BIOMEDCLIP.removeprefix("hf-hub:"), BIOMEDCLIP_REVISION),
    "medsiglip": (MEDSIGLIP, MEDSIGLIP_REVISION),
    "medimageinsight": (MEDIMAGEINSIGHT, MEDIMAGEINSIGHT_REVISION),
}


def load_frozen_baseline(name):
    if name == "medimageinsight":
        return load_medimageinsight()
    repo, revision = BASELINES[name]
    if name == "biomedclip":
        path = snapshot_download(repo, revision=revision, allow_patterns=["open_clip_config.json", "*.bin"])
        tokenizer = snapshot_download(
            BIOMEDCLIP_TOKENIZER,
            revision=BIOMEDCLIP_TOKENIZER_REVISION,
            allow_patterns=["*.json", "vocab.txt"],
        )
        return load_biomedclip(f"local-dir:{path}", tokenizer_source=tokenizer)
    path = snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.model", "*.safetensors"])
    return load_medsiglip(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def report_keys(texts):
    return [" ".join(text.casefold().split()) for text in texts]


def dataset_paths(root, name):
    if name == "padchest_gr_es":
        return root / f"{name}.jsonl", root / f"{name}.stats.json"
    return root / name / "eval.jsonl", root / name / "stats.json"


@torch.inference_mode()
def encode_clipstral_volumes(model, paths, mode, frames, batch_size):
    # ClipstralEvaluator applies image_size to radiographs only. Handle volume resizing here.
    features = []
    for start in range(0, len(paths), batch_size):
        tensors = []
        for path in paths[start : start + batch_size]:
            with np.load(path, allow_pickle=False) as archive:
                stack = archive["frames"]
            if stack.shape != (24, 3, 336, 336) or stack.dtype != np.uint8:
                raise ValueError(f"{path}: expected uint8 (24, 3, 336, 336) frames")
            indices = np.rint(np.linspace(0, len(stack) - 1, frames)).astype(int)
            tensors.append(torch.from_numpy(stack[indices]))
        x = torch.stack(tensors).to(model.device)
        b, t, c, h, w = x.shape
        x = normalize_video_uint8_to_clipstral(x).reshape(b * t, c, h, w)
        if (h, w) != (model.image_size, model.image_size):
            x = F.interpolate(
                x, size=(model.image_size, model.image_size), mode="bilinear", align_corners=False, antialias=True
            )
        x = x.to(torch.bfloat16)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            if mode == "3d":
                encoded = model.model.get_video_features(x.reshape(b, t, c, model.image_size, model.image_size))
            else:
                encoded = model.model.get_image_features(x).float().reshape(b, t, -1).mean(dim=1)
        features.append(F.normalize(encoded.float(), dim=-1).cpu())
        if start % 20 == 0:
            LOGGER.info("%s/%s volumes (%s, %s frames)", min(start + batch_size, len(paths)), len(paths), mode, frames)
    return torch.cat(features)


def score(model, images, rows, metadata, texts, args, name, mode, frame_count):
    metrics = {
        ("retrieval_es" if name == "padchest_gr_es" else "retrieval_en"): retrieval(
            images @ texts.T,
            rows,
            (1, 5, 10),
            args.bootstrap,
            args.seed,
            positive_keys=report_keys([row["report_es" if name == "padchest_gr_es" else "report"] for row in rows]),
        ),
        "encoding": mode,
        "frames": frame_count,
    }
    if "label_sets" in metadata:
        label_sets = metadata["label_sets"]
        labels = list(dict.fromkeys(label for subset in label_sets.values() for label in subset))
        if name == "totalseg_mri_heldout":
            prompts = [
                prompt
                for label in labels
                for prompt in (
                    f"MRI including the {label} in the field of view.",
                    f"MRI with the {label} outside the field of view.",
                )
            ]
            proto = model.encode_texts(prompts)
            scores = images @ (proto[0::2] - proto[1::2]).T
        else:
            scores = classification_scores(model, images, labels, MODALITIES[name])
        metrics["classification"] = classification(rows, labels, scores, label_sets, args.bootstrap, args.seed)
    return metrics


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    encoders = parser.add_mutually_exclusive_group(required=True)
    encoders.add_argument("--checkpoint")
    encoders.add_argument("--baseline", choices=("base", "biomedclip", "medsiglip", "medimageinsight"))
    parser.add_argument(
        "--image-size", type=int, default=560, help="Clipstral input side; other models use native size"
    )
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--ood-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--volume-batch-size", type=int, default=1)
    parser.add_argument("--frames", type=int, choices=(24, 16), nargs="+", default=[24])
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        parser.error("Set CUDA_VISIBLE_DEVICES=1 before evaluating")
    if min(args.image_size, args.batch_size, args.volume_batch_size, args.bootstrap) < 1:
        parser.error("sizes and bootstrap replicates must be positive")
    clipstral = args.checkpoint or args.baseline == "base"
    if not clipstral and args.frames != [24]:
        parser.error("The 16-frame comparison is available for Clipstral checkpoints")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)

    model_ref = args.checkpoint or args.baseline
    tokenizer_snapshot = None
    if clipstral:
        tokenizer_snapshot = snapshot_download(
            BASE_REPO, revision=BASE_REVISION, allow_patterns=["*.json", "*.py", "*.safetensors"]
        )
    if args.baseline == "base":
        args.checkpoint = tokenizer_snapshot
    ckpt_hashes = None
    if args.checkpoint:
        root = Path(args.checkpoint)
        if not root.is_dir():
            root = Path(snapshot_download(args.checkpoint))
            args.checkpoint = str(root)
        ckpt_hashes = {
            file.name: digest(file)
            for file in sorted(root.iterdir())
            if file.is_file() and (file.suffix in (".safetensors", ".py") or file.name == "config.json")
        }
    config = {
        "model": model_ref,
        "checkpoint_files_sha256": ckpt_hashes,
        "clipstral_tokenizer_revision": BASE_REVISION if clipstral else None,
        "baseline_checkpoint": list(BASELINES[args.baseline]) if args.baseline in BASELINES else None,
        "biomedclip_tokenizer_revision": BIOMEDCLIP_TOKENIZER_REVISION if args.baseline == "biomedclip" else None,
        "clipstral_image_size": args.image_size if clipstral else None,
        "frames": args.frames,
        "batch_size": args.batch_size,
        "volume_batch_size": args.volume_batch_size,
        "seed": args.seed,
        "bootstrap_replicates": args.bootstrap,
        "torch_version": torch.__version__,
        "transformers_version": importlib.metadata.version("transformers"),
    }
    output = {"config": config, "datasets": {}}
    if args.out_json.is_file():
        output = json.loads(args.out_json.read_text())
        if output["config"] != config:
            raise ValueError("Existing output was produced with different evaluation settings")
    model = None
    for name in args.datasets:
        manifest, stats = dataset_paths(args.ood_dir, name)
        metadata = json.loads(stats.read_text())
        manifest_hash, stats_hash = digest(manifest), digest(stats)
        if metadata["eval_manifest_sha256"] != manifest_hash:
            raise ValueError(f"Manifest does not match the cohort audit for {name}")
        rows = read_jsonl(manifest)
        field = "report_es" if name == "padchest_gr_es" else "report"
        reports = [row[field] for row in rows]
        if len(rows) < 2 or not all(text.strip() for text in reports):
            raise ValueError(f"Expected a report for every row of {name}")
        paths = []
        for row in rows:
            if name == "padchest_gr_es":
                path = (args.ood_dir / row["image"]).resolve()
                expected = row["image_sha256"]
            else:
                path = args.ood_dir / row["volume_path"]
                expected = row["volume_sha256"]
            if digest(path) != expected:
                raise ValueError(f"Input does not match the manifest SHA256: {path}")
            paths.append(path)
        dataset = output["datasets"].setdefault(
            name, {"manifest_sha256": manifest_hash, "stats_sha256": stats_hash, "modes": {}}
        )
        if (dataset["manifest_sha256"], dataset["stats_sha256"]) != (manifest_hash, stats_hash):
            raise ValueError(f"Existing output references a different cohort for {name}")
        modes = ("2d",) if name == "padchest_gr_es" else ("3d", "2d_mean") if clipstral else ("2d_mean",)
        frame_counts = [None] if name == "padchest_gr_es" else args.frames
        unfinished = [
            (mode, count, tag)
            for mode in modes
            for count in frame_counts
            if (tag := mode if count is None else f"{mode}_{count}") not in dataset["modes"]
        ]
        if not unfinished:
            continue
        if model is None:
            model = (
                ClipstralEvaluator(args.checkpoint, base_repo=tokenizer_snapshot, image_size=args.image_size)
                if clipstral
                else load_frozen_baseline(args.baseline)
            )
        embedded_texts = model.encode_texts(reports)
        for mode, count, tag in unfinished:
            LOGGER.info("Evaluating %s %s", name, tag)
            if mode == "2d":
                images = model.encode_images(paths, batch_size=args.batch_size)
            elif clipstral:
                images = encode_clipstral_volumes(model, paths, mode, count, args.volume_batch_size)
            else:
                images = model.encode_volumes_3d(paths, mode=mode, batch_size=args.volume_batch_size)
            dataset["modes"][tag] = score(model, images, rows, metadata, embedded_texts, args, name, mode, count)
            save_json(args.out_json, output)
            LOGGER.info("Saved %s %s to %s", name, tag, args.out_json)


if __name__ == "__main__":
    main()
