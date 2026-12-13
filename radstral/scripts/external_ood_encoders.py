"""Frozen medical image-text encoders and slice-mean CT embeddings."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from huggingface_hub import snapshot_download
from PIL import Image
from torch.nn.functional import normalize
from transformers import AutoModel, AutoProcessor

MEDSIGLIP = "google/medsiglip-448"
BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
MEDIMAGEINSIGHT = "lion-ai/MedImageInsights"
MEDIMAGEINSIGHT_REVISION = "8b332dbcc542ca6b84b955269e547533960ab197"


class MedicalEncoder:
    """Expose normalized embeddings under each frozen model's native preprocessing."""

    def __init__(self, model, image_features, text_features, *, text_batch_size=128):
        self.model = model.cuda().eval()
        self.image_features = image_features
        self.text_features = text_features
        self.text_batch_size = text_batch_size

    @torch.inference_mode()
    def encode_images(self, inputs, batch_size=32):
        embeddings = []
        for start in range(0, len(inputs), batch_size):
            images = []
            for item in inputs[start : start + batch_size]:
                if isinstance(item, Image.Image):
                    images.append(item.convert("RGB"))
                else:
                    with Image.open(item) as image:
                        images.append(image.convert("RGB"))
            embeddings.append(normalize(self.image_features(images).float(), dim=-1).cpu())
        return torch.cat(embeddings)

    @torch.inference_mode()
    def encode_texts(self, texts, batch_size=None):
        batch_size = batch_size or self.text_batch_size
        embeddings = [
            normalize(self.text_features(texts[start : start + batch_size]).float(), dim=-1).cpu()
            for start in range(0, len(texts), batch_size)
        ]
        return torch.cat(embeddings)

    def encode_volumes_3d(self, paths, *, mode="2d_mean", batch_size=2):
        if mode != "2d_mean":
            raise ValueError(f"{type(self).__name__} supports only slice-mean CT embeddings")
        embeddings = []
        for path in paths:
            with np.load(path, allow_pickle=False) as archive:
                frames = archive["frames"]
            if frames.ndim != 4 or frames.shape[1] != 3 or frames.dtype != np.uint8 or not len(frames):
                raise ValueError(f"Expected nonempty uint8 frames of shape (T, 3, H, W) in {path}")
            slices = [Image.fromarray(frame.transpose(1, 2, 0)) for frame in frames]
            embeddings.append(normalize(self.encode_images(slices).mean(dim=0), dim=-1))
        return torch.stack(embeddings)


def feature_tensor(value):
    return value if isinstance(value, torch.Tensor) else value.pooler_output


def load_medsiglip(source=MEDSIGLIP):
    processor = AutoProcessor.from_pretrained(source)
    model = AutoModel.from_pretrained(source, dtype=torch.bfloat16)

    def image_features(images):
        batch = processor(images=images, return_tensors="pt").to("cuda")
        batch["pixel_values"] = batch["pixel_values"].to(torch.bfloat16)
        return feature_tensor(model.get_image_features(**batch))

    def text_features(texts):
        batch = processor(text=texts, padding="max_length", truncation=True, return_tensors="pt").to("cuda")
        return feature_tensor(model.get_text_features(input_ids=batch["input_ids"]))

    return MedicalEncoder(model, image_features, text_features)


def load_biomedclip(source=BIOMEDCLIP, *, tokenizer_source=None):
    import open_clip  # noqa: PLC0415

    model_kwargs = {}
    if tokenizer_source is not None:
        config_path = Path(source.removeprefix("local-dir:")) / "open_clip_config.json"
        text_config = json.loads(config_path.read_text())["model_cfg"]["text_cfg"]
        model_kwargs["text_cfg"] = dict(text_config, hf_model_name=tokenizer_source, hf_model_pretrained=False)
    model, _, preprocess = open_clip.create_model_and_transforms(source, **model_kwargs)
    if tokenizer_source is None:
        tokenizer = open_clip.get_tokenizer(source)
    else:
        tokenizer = open_clip.tokenizer.HFTokenizer(tokenizer_source, context_length=256)

    def image_features(images):
        return model.encode_image(torch.stack([preprocess(image) for image in images]).cuda())

    def text_features(texts):
        return model.encode_text(tokenizer(texts, context_length=256).cuda())

    return MedicalEncoder(model, image_features, text_features)


def load_medimageinsight():
    snapshot = Path(
        snapshot_download(
            MEDIMAGEINSIGHT, revision=MEDIMAGEINSIGHT_REVISION, allow_patterns=["MedImageInsight/*.py", "2024.09.27/*"]
        )
    )
    sys.path.insert(0, str(snapshot))
    try:
        from MedImageInsight.ImageDataLoader import build_transforms  # noqa: PLC0415
        from MedImageInsight.UniCLModel import build_unicl_model  # noqa: PLC0415
    finally:
        sys.path.pop(0)
    model_dir = snapshot / "2024.09.27"
    config = yaml.safe_load((model_dir / "config.yaml").read_text())
    language = config["LANG_ENCODER"]
    language["PRETRAINED_TOKENIZER"] = str(model_dir / "language_model" / "clip_tokenizer_4.16.2")
    preprocess = build_transforms(config, is_train=False)
    config["UNICL_MODEL"]["LOAD_PRETRAINED"] = False
    config["IMAGE_ENCODER"]["SPEC"]["ENABLE_CHECKPOINT"] = False
    model = build_unicl_model(config)
    model.device = model.image_encoder.device = torch.device("cpu")
    model.from_pretrained(
        str(model_dir / "vision_model" / "medimageinsigt-v1.0.0.pt"),
        config["UNICL_MODEL"]["PRETRAINED_LAYERS"],
        verbose=False,
    )

    def image_features(images):
        return model.encode_image(torch.stack([preprocess(image) for image in images]).cuda(), norm=False)

    def text_features(texts):
        batch = model.tokenizer(
            texts, padding="max_length", max_length=language["CONTEXT_LENGTH"], truncation=True, return_tensors="pt"
        ).to("cuda")
        return model.encode_text(batch, norm=False)

    return MedicalEncoder(model, image_features, text_features, text_batch_size=64)
