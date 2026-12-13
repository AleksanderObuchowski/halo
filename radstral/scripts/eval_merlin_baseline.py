"""Evaluate Stanford Merlin's frozen contrastive checkpoint on raw CT NIfTIs."""

import argparse
import importlib.metadata
import json
import logging
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch
from eval_ct_clip_baseline import CT_RATE, REVISION, download, verify_cohort, volume_path
from eval_extended_ood import classification_scores, digest, report_keys
from external_ood_metrics import classification, read_jsonl, retrieval, save_json
from huggingface_hub import hf_hub_download
from torch.nn.functional import normalize

LOGGER = logging.getLogger(__name__)
REPO = "stanfordmimi/Merlin"
WEIGHTS_REVISION = "66dd07585de79e4d8d70d67806da88f3ccaa5a0c"
CODE_REVISION = "e1552df771367aa2589ec7dcfd3151dc91f8ce74"
CHECKPOINT = "i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt"
CHECKPOINT_SHA256 = "e274ec09ba6cf86ab4e5b9923a346e1ef35b4150607896264941875975674ff6"
LONGFORMER = "yikuan8/Clinical-Longformer"
LONGFORMER_REVISION = "5e2ebe8f6e98d4751eaf71a8514e0edbe73989a2"


class MerlinEncoder:
    """Expose the upstream 512-dimensional image and text contrastive heads."""

    def __init__(self, source, weights):
        actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        modified = subprocess.check_output(["git", "-C", str(source), "diff", "HEAD", "--", "merlin"]).strip()
        if actual != CODE_REVISION or modified:
            raise ValueError(f"Expected clean official Merlin code revision {CODE_REVISION}")
        sys.path.insert(0, str(source.resolve()))
        from merlin.data.monai_transforms import ImageTransforms  # noqa: PLC0415
        from merlin.models import build  # noqa: PLC0415

        sys.path.pop(0)
        if digest(weights) != CHECKPOINT_SHA256:
            raise ValueError("Merlin weights do not match the official checkpoint SHA256")
        state = torch.load(weights, map_location="cpu", mmap=True, weights_only=True)
        from transformers import AutoConfig, AutoModel, AutoTokenizer  # noqa: PLC0415

        config = AutoConfig.from_pretrained(LONGFORMER, revision=LONGFORMER_REVISION)
        tokenizer = AutoTokenizer.from_pretrained(LONGFORMER, revision=LONGFORMER_REVISION)
        resnet152 = build.torchvision.models.resnet152
        # The full Merlin state replaces both initial backbones. Avoid downloading unused initialization weights.
        with (
            patch.object(build.torchvision.models, "resnet152", side_effect=lambda **_: resnet152(weights=None)),
            patch.object(build.AutoTokenizer, "from_pretrained", return_value=tokenizer),
            patch.object(build.AutoModel, "from_pretrained", side_effect=lambda *_: AutoModel.from_config(config)),
        ):
            self.model = build.MerlinArchitecture()
        self.model.load_state_dict(state, strict=True)
        self.model.cuda().eval()
        self.preprocess = ImageTransforms

    @torch.inference_mode()
    def encode_texts(self, texts, batch_size=8):
        return torch.cat(
            [
                normalize(self.model.encode_text(texts[start : start + batch_size]).float(), dim=-1).cpu()
                for start in range(0, len(texts), batch_size)
            ]
        )

    @torch.inference_mode()
    def encode_image(self, image):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            features, _ = self.model.encode_image(image.unsqueeze(0).cuda())
        return normalize(features.float(), dim=-1).cpu()


def encode_images(encoder, rows, locate, workers, cache):
    def prepare(row):
        return encoder.preprocess({"image": str(locate(row))})["image"].as_tensor()

    def save_embedding(path, image):
        stage = path.with_suffix(".tmp")
        torch.save(image, stage)
        stage.replace(path)

    cache.mkdir(parents=True, exist_ok=True)
    by_id = {}
    pending = []
    for row in rows:
        path = cache / f"{row['id']}.pt"
        if path.is_file():
            tensor = torch.load(path, weights_only=True, map_location="cpu")
            if tensor.shape != (1, 512) or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid cached Merlin embedding: {path}")
            by_id[row["id"]] = tensor
        else:
            pending.append(row)
    queue = iter(pending)
    with ThreadPoolExecutor(workers) as pool:
        futures = [(row, pool.submit(prepare, row)) for row in islice(queue, workers)]
        while futures:
            row, future = futures.pop(0)
            image = future.result()
            next_row = next(queue, None)
            if next_row is not None:
                futures.append((next_row, pool.submit(prepare, next_row)))
            scan = row["id"]
            by_id[scan] = encoder.encode_image(image)
            save_embedding(cache / f"{scan}.pt", by_id[scan])
            LOGGER.info("%d/%d %s", len(by_id), len(rows), scan)
    return torch.cat([by_id[row["id"]] for row in rows])


def ct_rate_reports(rows, directory):
    reports = pd.read_csv(download("dataset/radiology_text_reports/validation_reports.csv", directory)).set_index(
        "VolumeName"
    )
    texts = []
    for row in rows:
        record = reports.loc[Path(volume_path(row)).name]
        text = " ".join(str(record[key]).strip() for key in ("Findings_EN", "Impressions_EN"))
        texts.append(text.translate(str.maketrans("", "", "\"'()")))
    return texts


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("ct_rate", "abdomen_atlas"), default="ct_rate")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--merlin-source", type=Path, required=True, help=f"Official Merlin checkout at {CODE_REVISION}"
    )
    parser.add_argument("--weights", type=Path, help="Local copy of the official checkpoint")
    parser.add_argument(
        "--ct-clip-result",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results/external_ood/ct_clip_v2_heldout_3d.json",
    )
    parser.add_argument("--raw-dir", type=Path, required=True, help="CT-RATE cache or AbdomenAtlas NIfTI directory")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--embedding-cache", type=Path)
    parser.add_argument("--prefetch", type=int, default=3)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        parser.error("Set CUDA_VISIBLE_DEVICES=1 before evaluating")
    if min(args.prefetch, args.bootstrap) < 1:
        parser.error("prefetch and bootstrap must be positive")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rows = read_jsonl(args.manifest)
    manifest_sha = digest(args.manifest)
    cases = [row["id"] for row in rows]
    if args.dataset == "ct_rate":
        reference = json.loads(args.ct_clip_result.read_text())
        if reference["manifest_sha256"] != manifest_sha or reference["cases"] != cases:
            raise ValueError("The CT-RATE manifest must match the frozen CT-CLIP v2 cohort exactly")
        labels = verify_cohort(rows)
        texts = ct_rate_reports(rows, args.raw_dir)
        label_sets = {"all": labels}
        source = CT_RATE
        source_revision = REVISION

        def locate(row):
            return download(volume_path(row), args.raw_dir)
    else:
        metadata = json.loads(args.manifest.with_name("stats.json").read_text())
        if metadata["eval_manifest_sha256"] != manifest_sha:
            raise ValueError("AbdomenAtlas manifest does not match the cohort audit")
        label_sets = metadata["label_sets"]
        labels = label_sets["all"]
        source = metadata["source"]
        source_revision = metadata["revision"]
        texts = [row["report"] for row in rows]

        def locate(row):
            path = args.raw_dir / f"{row['id']}.nii.gz"
            if digest(path) != row["nifti_sha256"]:
                raise ValueError(f"Raw AbdomenAtlas image does not match cohort provenance: {path}")
            return path

    weights = args.weights or Path(hf_hub_download(REPO, CHECKPOINT, revision=WEIGHTS_REVISION))
    encoder = MerlinEncoder(args.merlin_source, weights)
    with tempfile.TemporaryDirectory(prefix="merlin-embeddings-") as temporary:
        cache = (args.embedding_cache or Path(temporary)) / manifest_sha
        images = encode_images(encoder, rows, locate, args.prefetch, cache)
    text = encoder.encode_texts(texts)
    if args.dataset == "ct_rate":
        prompts = [f"{label} is {negation}present." for label in labels for negation in ("", "not ")]
        proto = encoder.encode_texts(prompts)
        scores = images @ (proto[0::2] - proto[1::2]).T
    else:
        scores = classification_scores(encoder, images, labels, "Abdominal CT")

    save_json(
        args.out_json,
        {
            "model": REPO,
            "license": "MIT",
            "checkpoint": CHECKPOINT,
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "weights_revision": WEIGHTS_REVISION,
            "code_revision": CODE_REVISION,
            "clinical_longformer_revision": LONGFORMER_REVISION,
            "pretraining_domain": "Abdominal CT",
            "domain_relationship": "Out-of-domain chest CT" if args.dataset == "ct_rate" else "Abdominal CT",
            "dataset": source,
            "dataset_revision": source_revision,
            "manifest_sha256": manifest_sha,
            "torch_version": torch.__version__,
            "monai_version": importlib.metadata.version("monai"),
            "transformers_version": importlib.metadata.version("transformers"),
            "cases": cases,
            "bootstrap_replicates": args.bootstrap,
            "seed": args.seed,
            "preprocessing": {
                "input": "Raw NIfTI; CT-RATE uses dataset/valid_fixed",
                "orientation": "RAS",
                "spacing_mm": [1.5, 1.5, 3],
                "hu_window": [-1000, 1000],
                "tensor_shape": [1, 224, 224, 160],
                "image_forward": "CUDA BF16 autocast",
                "text_forward": "FP32",
            },
            "classification": classification(rows, labels, scores, label_sets, args.bootstrap, args.seed),
            "retrieval_en": retrieval(
                images @ text.T,
                rows,
                (1, 5, 10),
                args.bootstrap,
                args.seed,
                positive_keys=report_keys(texts),
            ),
        },
    )


if __name__ == "__main__":
    main()
