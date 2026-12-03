"""Evaluate the MedImageInsight dual encoder on Radstral's pilot datasets."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from huggingface_hub import snapshot_download
from PIL import Image
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval_suite import (
    BaseEncoderWrapper,
    eval_ct_rate_3d,
    eval_nih14,
    eval_raddelta_and_cir,
    eval_rocov2,
)

MODEL_REPO = "lion-ai/MedImageInsights"
MODEL_REVISION = "8b332dbcc542ca6b84b955269e547533960ab197"


class MedImageInsightWrapper(BaseEncoderWrapper):
    name = "medimageinsight"

    def __init__(self, device: str = "cuda") -> None:
        self.device = torch.device(device)
        snapshot = Path(snapshot_download(
            MODEL_REPO,
            revision=MODEL_REVISION,
            allow_patterns=["MedImageInsight/*.py", "2024.09.27/*"],
        ))
        sys.path.insert(0, str(snapshot))
        try:
            from MedImageInsight.ImageDataLoader import build_transforms
            from MedImageInsight.UniCLModel import build_unicl_model
        finally:
            sys.path.pop(0)

        model_dir = snapshot / "2024.09.27"
        config = yaml.safe_load((model_dir / "config.yaml").read_text(encoding="utf-8"))
        config["LANG_ENCODER"]["PRETRAINED_TOKENIZER"] = str(
            model_dir / "language_model" / "clip_tokenizer_4.16.2"
        )
        model_config = config["UNICL_MODEL"]
        self.embedding_dim = model_config["DIM_PROJECTION"]
        self.image_size = config["IMAGE_ENCODER"]["IMAGE_SIZE"][0]
        self.context_length = config["LANG_ENCODER"]["CONTEXT_LENGTH"]
        self.preprocess = build_transforms(config, is_train=False)

        # The upstream loader otherwise stages weights on CUDA device 0 whenever visible.
        model_config["LOAD_PRETRAINED"] = False
        config["IMAGE_ENCODER"]["SPEC"]["ENABLE_CHECKPOINT"] = False
        model = build_unicl_model(config)
        model.device = model.image_encoder.device = torch.device("cpu")
        model.from_pretrained(
            str(model_dir / "vision_model" / "medimageinsigt-v1.0.0.pt"),
            model_config["PRETRAINED_LAYERS"],
            verbose=False,
        )
        self.model = model.to(self.device).eval()
        self.tokenizer = self.model.tokenizer

    @torch.inference_mode()
    def encode_images(
        self, imgs: list[Image.Image] | list[Path], batch_size: int = 64
    ) -> torch.Tensor:
        embeddings = []
        for start in range(0, len(imgs), batch_size):
            tensors = []
            for image in imgs[start : start + batch_size]:
                if isinstance(image, Image.Image):
                    tensors.append(self.preprocess(image.convert("RGB")))
                else:
                    with Image.open(image) as pil_image:
                        tensors.append(self.preprocess(pil_image.convert("RGB")))
            pixels = torch.stack(tensors).to(self.device)
            embeddings.append(F.normalize(self.model.encode_image(pixels, norm=False).float(), dim=-1).cpu())
        return torch.cat(embeddings) if embeddings else torch.empty((0, self.embedding_dim), dtype=torch.float32)

    @torch.inference_mode()
    def encode_texts(self, texts: list[str], batch_size: int = 64) -> torch.Tensor:
        embeddings = []
        for start in range(0, len(texts), batch_size):
            tokens = self.tokenizer(
                texts[start : start + batch_size],
                padding="max_length",
                max_length=self.context_length,
                truncation=True,
                return_tensors="pt",
            ).to(self.device)
            embeddings.append(F.normalize(self.model.encode_text(tokens, norm=False).float(), dim=-1).cpu())
        return torch.cat(embeddings) if embeddings else torch.empty((0, self.embedding_dim), dtype=torch.float32)

    def encode_videos_2d_mean(self, videos: list[np.ndarray]) -> torch.Tensor:
        """Mean-pool normalized slice features from uint8 (T, 3, H, W) volumes."""
        embeddings = []
        for video in videos:
            if video.ndim != 4 or video.shape[1] != 3 or video.shape[0] == 0 or video.dtype != np.uint8:
                raise ValueError("Expected a nonempty uint8 volume with shape (T, 3, H, W)")
            images = [Image.fromarray(frame.transpose(1, 2, 0)) for frame in video]
            embeddings.append(F.normalize(self.encode_images(images).mean(dim=0), dim=-1))
        return torch.stack(embeddings) if embeddings else torch.empty((0, self.embedding_dim), dtype=torch.float32)

    def encode_volumes_3d(
        self, npz_paths: list[Path], batch_size: int = 4, mode: str = "2d_mean"
    ) -> torch.Tensor:
        if mode != "2d_mean":
            raise ValueError("MedImageInsight supports CT evaluation in 2d_mean mode")
        embeddings = []
        for start in tqdm(range(0, len(npz_paths), batch_size), desc="3D CT slice-mean (medimageinsight)"):
            videos = []
            for path in npz_paths[start : start + batch_size]:
                with np.load(path) as volume:
                    videos.append(volume["frames"])
            embeddings.append(self.encode_videos_2d_mean(videos))
        return torch.cat(embeddings) if embeddings else torch.empty((0, self.embedding_dim), dtype=torch.float32)


def log_trackio(args: argparse.Namespace, config: dict, results: dict) -> None:
    if args.no_trackio or not args.trackio_project or os.environ.get("HF_HUB_OFFLINE") == "1":
        return

    metric_keys = {
        "nih14": ("zs_macro_auroc", "zs_sick_vs_sick_macro_auroc", "linear_probe_macro_auroc"),
        "raddelta_2d": (
            "delta_dir_acc_overall", "delta_dir_acc_sick_vs_sick",
            "delta_txt_antisym_acc_overall", "delta_txt_antisym_acc_sick_vs_sick",
            "cir_clinical_exact_set_hit5", "cir_added_finding_prec5",
        ),
        "rocov2": ("mean_r1", "mean_r5", "mean_r10"),
    }
    flat = {}
    for suite, keys in metric_keys.items():
        metrics = results.get(suite, {})
        prefix = suite.removesuffix("_2d")
        for key in keys:
            if key in metrics and np.isfinite(metrics[key]):
                flat[f"eval/{prefix}_{key}"] = float(metrics[key])

    if "ct_rate_3d" in results:
        ct = results["ct_rate_3d"]["2d_mean"]
        flat["eval/ct3d_2d_mean_zs_auroc"] = float(ct["zs_macro_auroc"])
        for key in metric_keys["rocov2"]:
            flat[f"eval/ct3d_2d_mean_{key}"] = float(ct["retrieval"][key])
        if "delta_3d" in ct:
            flat["eval/ct3d_2d_mean_delta_dir"] = float(ct["delta_3d"]["dir_acc"])
            flat["eval/ct3d_2d_mean_delta_antisym"] = float(ct["delta_3d"]["txt_antisym_acc"])

    try:
        import trackio

        trackio.init(project=args.trackio_project, name=args.trackio_run, group="eval", config=config)
        try:
            trackio.log(flat, step=0)
        finally:
            trackio.finish()
    except Exception as exc:
        print(f"[Eval] trackio logging skipped ({exc})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data_2d", type=Path, default=Path("data/pilot_2d"))
    parser.add_argument("--data_3d", type=Path, default=Path("data/pilot_3d_ct"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trackio_project", default="radstral-pilot")
    parser.add_argument("--trackio_run", default="eval_baseline_medimageinsight")
    parser.add_argument("--no_trackio", action="store_true")
    args = parser.parse_args()

    started = time.monotonic()
    wrapper = MedImageInsightWrapper(device=args.device)
    config = {
        "model_name": wrapper.name,
        "model_type": wrapper.name,
        "checkpoint": MODEL_REPO,
        "revision": MODEL_REVISION,
        "wise_alpha": None,
        "image_size": wrapper.image_size,
    }
    results = dict(config)
    if (args.data_2d / "eval_nih14.jsonl").exists():
        results["nih14"], nih_cache = eval_nih14(wrapper, args.data_2d)
        if (args.data_2d / "eval_delta_pairs.jsonl").exists():
            results["raddelta_2d"] = eval_raddelta_and_cir(wrapper, args.data_2d, nih_cache, cir_beta=0.45)
    if (args.data_2d / "eval_rocov2.jsonl").exists():
        results["rocov2"] = eval_rocov2(wrapper, args.data_2d)
    if (args.data_3d / "eval.jsonl").exists():
        results["ct_rate_3d"] = {"2d_mean": eval_ct_rate_3d(wrapper, args.data_3d, mode="2d_mean")}

    results["elapsed_sec"] = round(time.monotonic() - started, 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Eval] Wrote {args.output}", flush=True)
    log_trackio(args, config, results)


if __name__ == "__main__":
    main()
