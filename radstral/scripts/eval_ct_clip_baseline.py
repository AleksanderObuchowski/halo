"""Evaluate official CT-CLIP v2 on the frozen 120-patient CT-RATE cohort."""

import argparse
import hashlib
import logging
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import islice
from pathlib import Path

import pandas as pd
import torch
from external_ood_metrics import classification, read_jsonl, retrieval, save_json
from huggingface_hub import hf_hub_download
from torch.nn.functional import normalize
from transformers import BertConfig, BertModel, BertTokenizer

logger = logging.getLogger(__name__)

CT_RATE = "ibrahimhamamci/CT-RATE"
REVISION = "7d13bc33e987314ed0fbf285ae324fbcab6c99b3"
BERT = "microsoft/BiomedVLP-CXR-BERT-specialized"
CHECKPOINT_FILE = "models/CT-CLIP-Related/CT-CLIP_v2.pt"


def download(name, directory):
    return Path(
        hf_hub_download(CT_RATE, name, revision=REVISION, repo_type="dataset", token=True, local_dir=directory)
    )


def load_official(source, checkpoint):
    sys.path[:0] = [str(source / name) for name in ("CT_CLIP", "transformer_maskgit", "scripts")]
    from ct_clip import CTCLIP  # noqa: PLC0415
    from data_inference_nii import CTReportDatasetinfer  # noqa: PLC0415
    from transformer_maskgit import CTViT  # noqa: PLC0415

    tokenizer = BertTokenizer.from_pretrained(BERT, do_lower_case=True)
    text = BertModel(BertConfig.from_pretrained(BERT))
    text.resize_token_embeddings(len(tokenizer))
    image = CTViT(
        dim=512,
        codebook_size=8192,
        image_size=480,
        patch_size=20,
        temporal_patch_size=10,
        spatial_depth=4,
        temporal_depth=4,
        dim_head=32,
        heads=8,
    )
    model = CTCLIP(
        image_encoder=image,
        text_encoder=text,
        dim_image=294912,
        dim_text=768,
        dim_latent=512,
        extra_latent_projection=False,
        use_mlm=False,
        downsample_image_embeds=False,
        use_all_token_embeds=False,
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    position_key = "text_transformer.embeddings.position_ids"
    if position_key in state and position_key not in model.state_dict():
        saved_position_ids = state.pop(position_key)
    else:
        saved_position_ids = None
    if saved_position_ids is not None and not torch.equal(saved_position_ids, text.embeddings.position_ids):
        raise ValueError("Checkpoint BERT position IDs differ from runtime position IDs")
    model.load_state_dict(state, strict=True)
    return model.cuda().eval(), tokenizer, CTReportDatasetinfer.nii_img_to_tensor


@torch.inference_mode()
def encode_text(model, tokenizer, texts):
    parts = []
    for offset in range(0, len(texts), 8):
        batch = tokenizer(
            texts[offset : offset + 8], padding="max_length", max_length=512, truncation=True, return_tensors="pt"
        ).to("cuda")
        tokens = model.text_transformer(batch.input_ids, attention_mask=batch.attention_mask)[0]
        parts.append(normalize(model.to_text_latent(tokens[:, 0]), dim=-1).cpu())
    return torch.cat(parts)


@torch.inference_mode()
def encode_image(model, image):
    tokens = model.visual_transformer(image.unsqueeze(0).cuda(), return_encoded_tokens=True)
    return normalize(model.to_visual_latent(tokens.mean(dim=1).flatten(1)), dim=-1).cpu()


def volume_path(row):
    name, patient = row["id"], row["patient_id"]
    match = re.fullmatch(r"(valid_\d+_[a-z]+)_\d+", name)
    if not match or match[1].rsplit("_", 1)[0] != patient:
        raise ValueError(f"Bad CT-RATE heldout identity: {name}, {patient}")
    return f"dataset/valid_fixed/{patient}/{match[1]}/{name}.nii.gz"


def verify_cohort(rows):
    if len(rows) != 120 or len({row["patient_id"] for row in rows}) != 120:
        raise ValueError("Expected the frozen 120-patient cohort")
    labels = sorted(set(rows[0]["pos_labels"] + rows[0]["neg_labels"]))
    if len(labels) != 18:
        raise ValueError(f"Expected 18 CT-RATE labels, got {len(labels)}")
    for row in rows:
        positive, negative = set(row["pos_labels"]), set(row["neg_labels"])
        if positive & negative or positive | negative != set(labels):
            raise ValueError(f"Incomplete or ambiguous labels for {row['id']}")
        row["labels"] = {label: int(label in positive) for label in labels}
    return labels


def encode_volumes(rows, model, preprocess, scratch, prefetch, cache):
    meta = pd.read_csv(download("dataset/metadata/validation_metadata.csv", scratch))
    reports = pd.read_csv(download("dataset/radiology_text_reports/validation_reports.csv", scratch)).set_index(
        "VolumeName"
    )
    # nibabel.get_fdata() already applies the corrected valid_fixed NIfTI scaling.
    meta["RescaleSlope"] = 1.0
    meta["RescaleIntercept"] = 0.0
    files = [volume_path(row) for row in rows]
    texts = []
    for file in files:
        record = reports.loc[Path(file).name]
        text = " ".join(str(record[key]).strip() for key in ("Findings_EN", "Impressions_EN"))
        texts.append(text.translate(str.maketrans("", "", "\"'()")))

    def prepare(file):
        path = download(file, scratch)
        try:
            return preprocess(None, str(path), meta)
        finally:
            path.unlink()

    images = {}
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        for i, row in enumerate(rows):
            embedding = cache / f"{row['id']}.pt"
            if embedding.is_file():
                value = torch.load(embedding, map_location="cpu", weights_only=True)
                if value.shape != (1, 512) or not torch.isfinite(value).all():
                    raise ValueError(f"Invalid CT-CLIP embedding cache entry for {row['id']}")
                images[i] = value

    missing = iter(i for i in range(len(rows)) if i not in images)
    with ThreadPoolExecutor(max_workers=prefetch) as pool:
        futures = {pool.submit(prepare, files[i]): i for i in islice(missing, prefetch)}
        while futures:
            ready, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in ready:
                i = futures.pop(future)
                tensor = future.result()
                next_index = next(missing, None)
                if next_index is not None:
                    futures[pool.submit(prepare, files[next_index])] = next_index
                feature = encode_image(model, tensor)
                images[i] = feature
                if cache is not None:
                    embedding = cache / f"{rows[i]['id']}.pt"
                    stage = embedding.with_suffix(".tmp")
                    torch.save(feature, stage)
                    stage.replace(embedding)
                logger.info("%d/%d %s", len(images), len(rows), rows[i]["id"])
    return torch.cat([images[i] for i in range(len(rows))]), texts


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ct-clip-source", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--scratch-dir", type=Path)
    parser.add_argument("--embedding-cache", type=Path, help="Optional directory for restartable image embeddings.")
    parser.add_argument("--prefetch", type=int, default=3)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        parser.error("Set CUDA_VISIBLE_DEVICES=1 before evaluating")
    if min(args.prefetch, args.bootstrap) < 1:
        parser.error("prefetch and bootstrap must be positive")
    torch.set_num_threads(4)
    rows = read_jsonl(args.manifest)
    labels = verify_cohort(rows)
    manifest_digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    source_revision = subprocess.check_output(
        ["git", "-C", str(args.ct_clip_source), "rev-parse", "HEAD"], text=True
    ).strip()
    cache = None
    if args.embedding_cache is not None:
        with args.checkpoint.open("rb") as stream:
            checkpoint_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        key = hashlib.sha256(
            f"{REVISION}:{source_revision}:{manifest_digest}:{checkpoint_digest}".encode()
        ).hexdigest()
        cache = args.embedding_cache / key
    model, tokenizer, preprocess = load_official(args.ct_clip_source, args.checkpoint)
    prompts = [f"{label} is {negation}present." for label in labels for negation in ("", "not ")]
    prototype = encode_text(model, tokenizer, prompts)
    with tempfile.TemporaryDirectory(prefix="ct-clip-heldout-", dir=args.scratch_dir) as temporary:
        images, texts = encode_volumes(rows, model, preprocess, Path(temporary), args.prefetch, cache)
    reports = encode_text(model, tokenizer, texts)
    temperature = model.temperature.exp().detach().cpu()
    logits = (images @ prototype.T * temperature).reshape(len(rows), len(labels), 2)
    scores = logits.softmax(dim=-1)[..., 0]
    save_json(
        args.out_json,
        {
            "model": "CT-CLIP v2",
            "checkpoint_source": CHECKPOINT_FILE,
            "ct_rate_repo": CT_RATE,
            "ct_rate_revision": REVISION,
            "ct_clip_code_revision": source_revision,
            "manifest_sha256": manifest_digest,
            "volume_split": "dataset/valid_fixed",
            "cases": [row["id"] for row in rows],
            "bootstrap_replicates": args.bootstrap,
            "seed": args.seed,
            "classification": classification(rows, labels, scores, {"all": labels}, args.bootstrap, args.seed),
            "retrieval_en": retrieval(
                images @ reports.T,
                rows,
                (1, 5),
                args.bootstrap,
                args.seed,
                positive_keys=[" ".join(text.casefold().split()) for text in texts],
            ),
        },
    )


if __name__ == "__main__":
    main()
