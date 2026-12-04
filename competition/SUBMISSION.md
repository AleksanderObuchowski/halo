# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Mistral-Multimodal-Embed-1B`
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A (post-training track)
- Best-use tracks: none
- Team lead: `@AleksanderObuchowski`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We built a native Halo multimodal contrastive trainer (`halo/trainers/multimodal_embedding/`, `scripts/training/multimodal_embedding.py`, `examples/embedding/mistral/radstral-clipstral-1b-{2d,full}.yaml`, and `scripts/training/merge_radstral_soup.py`) to post-train `mistralai/Mistral-Multimodal-Embed-1B` (Clipstral) into **Radstral-1B**, a unified 2D radiograph and native 3D volumetric Chest CT embedder. Key components: (1) **CorLIP-PU** assertion-compatible soft targets with positive-unlabeled partial-ontology masking and counterfactual hard negatives; (2) **RadDelta** pairwise visual-difference alignment (`norm(g(I_B) - g(I_A)) <-> f(T_AB)`) and Composed Image Retrieval (CIR); (3) native 3D Chest CT encoding via Clipstral's 4-layer 3D RoPE `TemporalTokenEncoder` on 16-slice 3-window HU stacks with stop-grad `Video2DTo3DDistillLoss` and 3D RadDelta; (4) **staged per-objective `.backward()`** with verified multi-GPU DDP gradient equivalence (`test_multimodal_embedding.py`, `atol=1e-5`); and (5) a **3-way WiSE-FT Model Soup** (`0.15 Base + 0.35 Stage 1 + 0.50 Stage 2`; `temporal_encoder = 0.15 Base + 0.85 Stage 2`).

## Result

Design ablations and 3-way soup weights were selected on an earlier dev split (`radstral/results/full/`, `radstral/results/pilot_arm*/`). After freezing `Radstral-1B`, NIH14, RadDelta-2D, ROCOv2, Flickr8k, and CT-RATE 3D were scored on **strictly untouched held-out test splits** (`radstral/scripts/build_heldout_eval.py`: zero patient/ID overlap with train and dev, minimum pHash/dHash Hamming distance 6 against training images, 0 exact `text_long` overlap on ROCOv2). ReXGradient (`n=1,181`) is the dev validation split deduplicated against training report texts.

- **Headline:** NIH14 Zero-Shot Macro AUROC (`AUROC`) — **`0.5789` -> `0.7630`**, `1x RTX 6000 PRO`, `image_size=448`, `seed=42` (3 deterministic repeats `seeds 41/42/43`, `std=0.0000`).
- **Measured points (Base -> Radstral-1B, slowdowns included):**
  - NIH14 Zero-Shot / Sick-vs-Sick / Linear Probe (untouched public): `0.5789 -> 0.7630`, `0.5359 -> 0.7263`, `0.6677 -> 0.7718`
  - RadDelta-2D Dir / SvS / AntiS (untouched public): `0.5317 -> 0.7617`, `0.5300 -> 0.7267`, `0.5617 -> 0.7633`
  - RadDelta-2D CIR@5 / Added-Finding P@5 (untouched public): `0.0817 -> 0.2300`, `0.0807 -> 0.2373`
  - ROCOv2 R@1 / R@5 (untouched public, 0 `text_long` overlap): `0.2050 -> 0.4055`, `0.4185 -> 0.6790`
  - Flickr8k Non-Regression R@1 / R@5 (untouched public, slowdowns): `0.8650 -> 0.8480`, `0.9810 -> 0.9800`
  - CT-RATE 3D Video-RoPE AUROC / R@5 / Delta Dir / 2D Mean (untouched gated, 120 vol): `0.5863 -> 0.7968`, `0.0458 -> 0.2250`, `0.5300 -> 0.5967`, `0.6295 -> 0.7848`
  - ReXGradient Dev Split, Training-Text-Deduplicated ZS / R@1 / R@5 (gated, `n=1,181`): `0.6015 -> 0.8116`, `0.0042 -> 0.0660`, `0.0119 -> 0.2130`

## How to reproduce

Runs on unmodified `base_commit` (`2edfc96f20515d17341b90bbee25ac3186076df2`) and `work` with zero tokens (`1 GPU`, ~`2.6 min`):

```bash
python -c "from huggingface_hub import hf_hub_download; import subprocess, sys; p = hf_hub_download('AleksanderObuchowski/Radstral-Eval-Suite', 'eval_radstral.py', repo_type='dataset'); sys.exit(subprocess.call([sys.executable, p, '--model', 'AleksanderObuchowski/Radstral-1B', '--hf_eval_repo', 'AleksanderObuchowski/Radstral-Eval-Suite', '--seed', '42', '--output', '/tmp/radstral_eval_seed42.json']))"
```

Swap `--model mistralai/Mistral-Multimodal-Embed-1B` and `--seed 41/42/43` for baseline repeats. Full two-stage Halo training + Model Soup command is in `competition/submission.yaml` (`2x RTX 6000 PRO`, ~202 min).

## What it builds on

- `https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B`
- `https://huggingface.co/datasets/timm/nih-chest-xray-14`
- `https://huggingface.co/datasets/eltorio/ROCOv2-radiology`
- `https://huggingface.co/datasets/rajpurkarlab/ReXGradient-160K`
- `https://huggingface.co/datasets/ibrahimhamamci/CT-RATE`
- `https://huggingface.co/datasets/jxie/flickr8k`
- `https://github.com/Deepwise-AILab/ChestX-Det-Dataset`
- `https://figshare.com/articles/dataset/The_dataset_of_FracAtlas/22363012`
- `https://figshare.com/articles/dataset/GRAZPEDWRI-DX/14825193`

## Limits

Flickr8k R@1 trades `-0.0170` (`0.8650 -> 0.8480`). Microsoft's open-weight MIT-licensed MedImageInsight (trained on ~3.79M medical images, ~1.83M proprietary) scores higher on untouched NIH14 ZS (`0.7719`), Linear Probe (`0.8229`), RadDelta Dir (`0.7733`), and ROCOv2 R@1 (`0.4995`); BiomedCLIP scores higher on ROCOv2 (`0.5575`). Radstral-1B leads on NIH14 Sick-vs-Sick (`0.7263`), CIR@5 (`0.2300`), native 3D Chest CT (`0.7968` AUROC, `0.2250` R@5), and Flickr8k retention. On untouched NIH14, 13/14 classes had positives post-dedup (`Hernia` absent); on untouched CT-RATE 3D, `Bronchiectasis` dipped (`0.7723 -> 0.7498`). ReXGradient (`n=1,181`) is a training-text-deduplicated dev split. `Radstral-Train-Public` holds the 47,561 public 2D rows; gated ReXGradient and CT-RATE require HF access via our builder scripts. Upstream ROCOv2/CT-RATE are CC-BY-NC-SA-4.0. Chest CT only; research use only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
