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

We built a native Halo multimodal contrastive trainer (`halo/trainers/multimodal_embedding/`, `scripts/training/multimodal_embedding.py`, `examples/embedding/mistral/radstral-clipstral-1b-{2d,full}.yaml`, and `scripts/training/merge_radstral_soup.py`) to post-train `mistralai/Mistral-Multimodal-Embed-1B` (Clipstral) into **Radstral-1B**, a unified 2D radiograph and native 3D volumetric Chest CT embedder. The method combines: (1) **CorLIP-PU** assertion-compatible soft targets with positive-unlabeled partial-ontology false-negative suppression and counterfactual hard negatives; (2) **RadDelta** pairwise visual-difference alignment (`norm(g(I_B) - g(I_A)) <-> f(T_AB)`) and Composed Image Retrieval (CIR); (3) native 3D Chest CT training through Clipstral's built-in 4-layer 3D RoPE `TemporalTokenEncoder` on 16-slice 3-window HU stacks anchored by stop-grad `Video2DTo3DDistillLoss` and 3D RadDelta; (4) **staged per-objective `.backward()`** freeing autograd graphs sequentially with exact multi-GPU DDP gradient equivalence (`cosine = 1.0`, relative error `8e-8` in 2-rank tests); and (5) a **3-way WiSE-FT Model Soup** (`0.15 Base + 0.35 Stage 1 + 0.50 Stage 2`; `temporal_encoder = 0.15 Base + 0.85 Stage 2`) preserving general-domain alignment while maximizing 2D+3D radiology accuracy.

## Result

- **Evaluation integrity note:** Design ablations and 3-way soup weights were selected on an earlier development split (`radstral/results/full/`, `radstral/results/pilot_arm*/`). After freezing `Radstral-1B`, all reported metrics below were scored on a **brand-new strictly untouched held-out official test suite** (`radstral/scripts/build_heldout_eval.py`) disjoint from both training and development sets (0 shared patients, minimum pHash/dHash Hamming distance = 6, 0 exact caption overlaps on ROCOv2 and ReXGradient).
- **Headline metric:** NIH14 Zero-Shot Macro AUROC (`AUROC`) — **`0.5789` (Base) -> `0.7630` (Radstral-1B, `+18.40 pp`)**.
- **Conditions:** `1x RTX 6000 PRO`, `image_size=448`, `seed=42` (`repeats=3` deterministic repeats across seeds `41, 42, 43` of one frozen checkpoint, `std=0.0000`), zero-token public eval suite `AleksanderObuchowski/Radstral-Eval-Suite` (plus identical local evaluation for gated clinical benchmarks).
- **Measured points on untouched held-out test (Base -> Radstral-1B, slowdowns included):**
  - NIH14 Zero-Shot Macro AUROC (public, 13 scored): `0.5789 -> 0.7630` (`+0.1840`)
  - NIH14 Sick-vs-Sick Macro AUROC (public): `0.5359 -> 0.7263` (`+0.1904`) — leads all baselines incl. MedImageInsight (`0.7233`)
  - NIH14 Linear Probe Macro AUROC (public): `0.6677 -> 0.7718` (`+0.1042`)
  - RadDelta-2D Direction Acc (public): `0.5317 -> 0.7617` (`+0.2300`)
  - RadDelta-2D Sick-vs-Sick Dir Acc (public): `0.5300 -> 0.7267` (`+0.1967`)
  - RadDelta-2D Text Antisymmetry (public): `0.5617 -> 0.7633` (`+0.2017`)
  - RadDelta-2D CIR@5 Exact Hit (public): `0.0817 -> 0.2300` (`+0.1483`, `2.82x` Base, `2.46x-3.21x` all baselines)
  - RadDelta-2D CIR Added-Finding P@5 (public): `0.0807 -> 0.2373` (`+0.1567`, `2.94x` Base)
  - ROCOv2 Multi-Modality R@1 (public, 0 text overlap): `0.2050 -> 0.4055` (`+0.2005`)
  - ROCOv2 Multi-Modality R@5 (public, 0 text overlap): `0.4185 -> 0.6790` (`+0.2605`)
  - Flickr8k Non-Regression R@1 (public, slowdown): `0.8650 -> 0.8480` (`-0.0170`)
  - Flickr8k Non-Regression R@5 (public, slowdown): `0.9810 -> 0.9800` (`-0.0010`)
  - CT-RATE 3D Native Video-RoPE AUROC (gated, 120 untouched patients): `0.5863 -> 0.7968` (`+0.2105`, beats all baselines by `+4.83` to `+7.88 pp`)
  - CT-RATE 3D Native Video-RoPE R@5 (gated, 120 untouched patients): `0.0458 -> 0.2250` (`+0.1792`, `4.91x` Base & MedSigLIP, `3.00x` MedImageInsight)
  - CT-RATE 3D Native RadDelta Dir (gated, 300 pairs): `0.5300 -> 0.5967` (`+0.0667`, beats all baselines)
  - CT-RATE 2D Slice-Mean AUROC (gated, 120 untouched patients): `0.6295 -> 0.7848` (`+0.1554`)
  - ReXGradient Zero-Text-Overlap ZS (gated, `n=1,181`): `0.6015 -> 0.8116` (`+0.2101`)
  - ReXGradient Zero-Text-Overlap R@1 (gated, `n=1,181`): `0.0042 -> 0.0660` (`+0.0618`, `15.7x`)
  - ReXGradient Zero-Text-Overlap R@5 (gated, `n=1,181`): `0.0119 -> 0.2130` (`+0.2011`, `17.9x`)

## How to reproduce

Runs cleanly on **both** unmodified `base_commit` (`2edfc96f20515d17341b90bbee25ac3186076df2`) and `work` with zero tokens:

```bash
python -c "from huggingface_hub import hf_hub_download; import subprocess, sys; p = hf_hub_download('AleksanderObuchowski/Radstral-Eval-Suite', 'eval_radstral.py', repo_type='dataset'); sys.exit(subprocess.call([sys.executable, p, '--model', 'AleksanderObuchowski/Radstral-1B', '--hf_eval_repo', 'AleksanderObuchowski/Radstral-Eval-Suite', '--seed', '42', '--output', '/tmp/radstral_eval_seed42.json']))"
```

Needs **1 GPU** (`RTX 6000 PRO`), takes **2.2 minutes** per run (swap `--model mistralai/Mistral-Multimodal-Embed-1B` and `--seed 41/42/43` for Base vs. Radstral-1B 3-repeat verification). Full two-stage Halo training + Model Soup command is in `competition/submission.yaml` (`2x RTX 6000 PRO`, ~202 minutes total).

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

General-domain Flickr8k R@1 has a `-1.70 pp` trade-off vs. Base Clipstral (`0.8650 -> 0.8480`; R@5 `0.9810 -> 0.9800`). On untouched NIH14 Zero-Shot (`0.7719` vs `0.7630`), Linear Probe (`0.8229` vs `0.7718`), RadDelta Direction (`0.7733` vs `0.7617`), and ROCOv2 R@1 (`0.4995` vs `0.4055`), proprietary MedImageInsight (trained on 3.7M private medical images) scores higher; BiomedCLIP also scores higher on ROCOv2 R@1 (`0.5575` vs `0.4055`). Radstral-1B leads all baselines on NIH14 Sick-vs-Sick (`0.7263`), RadDelta CIR@5 (`2.46x-3.21x`), native 3D Chest CT (`+4.83` to `+7.88 pp` AUROC, `3.0x-4.9x` R@5), and natural-image retention. On the untouched NIH14 sample, 13/14 classes had positives post-dedup (`Hernia` had 0 positives); on untouched CT-RATE 3D, 17/18 classes improved while `Bronchiectasis` dipped `-2.25 pp` (`0.7723 -> 0.7498`). Upstream ROCOv2 and CT-RATE carry CC-BY-NC-SA-4.0 licenses; gated clinical datasets (ReXGradient-160K, CT-RATE) are not redistributed in public HF repos and require HF access to reproduce locally via `radstral/scripts/build_full_2d.py` and `build_full_3d_ct.py`. 3D training covers Chest CT only. Research model only; not cleared for clinical diagnosis.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
