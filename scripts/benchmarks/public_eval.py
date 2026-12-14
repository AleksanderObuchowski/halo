"""Rebuild the four held-out suites from public test splits and evaluate a pinned model."""

import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image, ImageOps

ROOT = Path(__file__).absolute().parent
BASE = "mistralai/Mistral-Multimodal-Embed-1B"
MODEL = "lion-ai/MedClipstral-1B"
REVISIONS = {BASE: "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff", MODEL: "44d498302d98121d9f232c9c7ce55e588b9ec434"}
FINDINGS = {
    "Consolidation": "airspace consolidation",
    "Edema": "pulmonary edema",
    "Effusion": "pleural effusion",
    "Fibrosis": "pulmonary fibrosis",
    "Infiltration": "pulmonary infiltrates",
    "Mass": "a pulmonary mass",
    "Nodule": "a pulmonary nodule",
    "Pleural_Thickening": "pleural thickening",
}
SOURCES = {
    "nih14": ("timm/nih-chest-xray-14", "c1bf579641b3256b4d49924436984b82bee5834d", 10),
    "rocov2": ("eltorio/ROCOv2-radiology", "80ffeef4eb8d34d27cb5c2815305f1d8aee8a83c", 6),
    "flickr8k": ("jxie/flickr8k", "56f58c967835f7c508d684f36bd7897cca9d7634", 1),
}


def fetch(task):
    name, i = task
    repo, rev, count = SOURCES[name]
    suffix = "-42a2661d12c73e48" if name == "flickr8k" else ""
    file = f"data/test-{i:05d}-of-{count:05d}{suffix}.parquet"
    return hf_hub_download(repo, file, repo_type="dataset", revision=rev, token=False)


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")


def make_pairs(nih, indices):
    lead = "Compared to the reference chest radiograph, the target"
    for i, j in indices:
        a, b = nih[i], nih[j]
        before, after = set(a["pos_labels"]), set(b["pos_labels"])
        if not before < after or a["patient_id"] == b["patient_id"]:
            raise ValueError("Invalid cross-patient comparison")
        (label,) = after - before
        term = FINDINGS.get(label, label.lower())
        yield {
            "image_a": a["image"],
            "image_b": b["image"],
            "added_findings": [label],
            "pair_type": "sick_vs_sick" if before else "normal_vs_sick",
            "delta_text_ab": f"{lead} additionally shows {term}.",
            "delta_text_ba": f"{lead} no longer shows {term}.",
        }


def prepare(root):
    index = json.loads((ROOT / "indices.json").read_text())
    tasks = [(name, shard) for name in SOURCES for shard in sorted({s for s, _ in index[name]})]
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = dict(zip(tasks, pool.map(fetch, tasks), strict=True))
    for name, count in (("nih14", 2000), ("rocov2", 1000), ("flickr8k", 500)):
        coords = index[name]
        if len(set(map(tuple, coords))) != count or len(coords) != count:
            raise ValueError(f"Unexpected sample count for {name}")
        rows = [None] * count
        fields = {"nih14": ["patient_id", "label_names"], "rocov2": ["caption"], "flickr8k": ["caption_0"]}[name]
        for (dataset, shard), path in paths.items():
            if dataset != name:
                continue
            table = pq.read_table(path, columns=["image", *fields])
            for i, (s, j) in enumerate(coords):
                if s != shard:
                    continue
                filename = f"{name}_{i}.jpg"
                with Image.open(BytesIO(table["image"][j].as_py()["bytes"])) as raw:
                    image = ImageOps.exif_transpose(raw).convert("RGB")
                    if name != "flickr8k":
                        image.thumbnail((512, 512), Image.Resampling.BICUBIC)
                    image.save(root / filename, quality=92, optimize=name != "flickr8k")
                if name == "nih14":
                    rows[i] = {
                        "image": filename,
                        "patient_id": table["patient_id"][j].as_py(),
                        "pos_labels": sorted(table["label_names"][j].as_py()),
                    }
                else:
                    rows[i] = {"image": filename, "text_long": table[fields[0]][j].as_py()}
            del table
        write_rows(root / f"eval_{name}.jsonl", rows)
        if name == "nih14":
            if len(index["pairs"]) != 600:
                raise ValueError("Unexpected pair count")
            write_rows(root / "eval_delta_pairs.jsonl", make_pairs(rows, index["pairs"]))


def main():
    cwd = Path.cwd()
    if not (cwd / "halo").is_dir() or not (cwd / "competition/submission.yaml").is_file():
        raise SystemExit("Run from the root of the Halo competition checkout.")
    model = os.environ.get("MODEL") or (MODEL if (cwd / "scripts/benchmarks/eval_radstral.py").is_file() else BASE)
    if model not in REVISIONS:
        raise SystemExit(f"MODEL must be {MODEL} or {BASE}")
    metadata = ["*.py", "*.json"]
    weights = snapshot_download(
        model, revision=REVISIONS[model], allow_patterns=[*metadata, "model.safetensors"], token=False
    )
    processor = (
        weights
        if model == BASE
        else snapshot_download(BASE, revision=REVISIONS[BASE], allow_patterns=metadata, token=False)
    )
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        prepare(root)
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "eval_radstral.py"),
                "--model",
                weights,
                "--base_repo",
                processor,
                "--data_2d",
                folder,
                "--data_general",
                folder,
                "--data_3d",
                str(root / "unused"),
                "--skip_3d",
                "--image_size",
                "560",
                "--seed",
                os.getenv("SEED", "42"),
                "--output",
                os.getenv("OUTPUT", "/tmp/medclipstral.json"),
            ],
            check=True,
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
        )


if __name__ == "__main__":
    main()
