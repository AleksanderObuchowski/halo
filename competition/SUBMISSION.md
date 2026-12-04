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

We built a native Halo multimodal contrastive trainer (`halo/trainers/multimodal_embedding/`, `scripts/training/multimodal_embedding.py`, `examples/embedding/mistral/radstral-clipstral-1b-{2d,full}.yaml`, and `scripts/training/merge_radstral_soup.py`) to post-train `mistralai/Mistral-Multimodal-Embed-1B` (Clipstral) into **Radstral-1B**, a unified 2D radiograph and native 3D volumetric Chest CT embedder. The method combines: (1) **CorLIP-PU** assertion-compatible soft targets with positive-unlabeled partial-ontology false-negative suppression and counterfactual hard negatives; (2) **RadDelta** pairwise visual-difference alignment (`norm(g(I_B) - g(I_A)) <-> f(T_AB)`) and Composed Image Retrieval (CIR); (3) native 3D Chest CT training through Clipstral's built-in 4-layer 3D RoPE `TemporalTokenEncoder` on 16-slice 3-window HU stacks anchored by stop-grad `Video2DTo3DDistillLoss` and 3D RadDelta; (4) **staged per-objective `.backward()`** reducing multi-GPU peak VRAM by ~55% (33.5 GB/GPU) with exact DDP gradient equivalence; and (5) **3-way WiSE-FT Model Soup** (`0.15 Base + 0.35 Stage 1 + 0.50 Stage 2`; `temporal_encoder = 0.15 Base + 0.85 Stage 2`) preserving general-domain capabilities while maximizing 2D+3D radiology accuracy.

## Result

- **Headline metric:** NIH14 Zero-Shot Macro AUROC (`AUROC`) — **`0.5955` (Base) -> `0.7569` (Radstral-1B, `+16.15 pp`)**.
- **Conditions:** `1x RTX 6000 PRO`, `image_size=448`, `seed=42` (`repeats=3` across seeds `41, 42, 43`, `std=0.0000`), zero-token public eval suite `AleksanderObuchowski/Radstral-Eval-Suite` (plus identical 3-seed local evaluation for gated clinical benchmarks).
- **Measured points (Base -> Radstral-1B, 3-seed means, slowdowns included):**
  - NIH14 Zero-Shot Macro AUROC (public): `0.5955 -> 0.7569` (`+0.1615`)
  - NIH14 Sick-vs-Sick Macro AUROC (public): `0.5721 -> 0.7301` (`+0.1580`)
  - NIH14 Linear Probe Macro AUROC (public): `0.6826 -> 0.7944` (`+0.1117`)
  - RadDelta-2D Direction Accuracy (public): `0.5883 -> 0.7917` (`+0.2033`)
  - RadDelta-2D Sick-vs-Sick Dir Acc (public): `0.5967 -> 0.7833` (`+0.1867`)
  - RadDelta-2D Text Antisymmetry (public): `0.5183 -> 0.7933` (`+0.2750`)
  - RadDelta-2D CIR@5 Clinical Exact Hit (public): `0.1050 -> 0.2633` (`+0.1583`)
  - RadDelta-2D CIR Added-Finding P@5 (public): `0.0933 -> 0.2830` (`+0.1897`)
  - ROCOv2 Multi-Modality R@1 (public): `0.1915 -> 0.3955` (`+0.2040`)
  - ROCOv2 Multi-Modality R@5 (public): `0.4090 -> 0.6790` (`+0.2700`)
  - Flickr8k Non-Regression R@1 (public, slowdown): `0.8420 -> 0.8300` (`-0.0120`)
  - Flickr8k Non-Regression R@5 (public, slowdown): `0.9810 -> 0.9710` (`-0.0100`)
  - ReXGradient-160K Zero-Shot Macro AUROC (gated local): `0.6166 -> 0.8448` (`+0.2282`)
  - ReXGradient-160K Report Retrieval R@1 (gated local): `0.0030 -> 0.0510` (`+0.0480`)
  - ReXGradient-160K Report Retrieval R@5 (gated local): `0.0093 -> 0.1693` (`+0.1600`)
  - CT-RATE 3D Native Video-RoPE Macro AUROC (gated local): `0.6198 -> 0.9026` (`+0.2828`)
  - CT-RATE 3D RadDelta Direction Acc (gated local): `0.5233 -> 0.7600` (`+0.2367`)
  - CT-RATE 2D Slice-Mean Macro AUROC (gated local): `0.7087 -> 0.8824` (`+0.1737`)

## How to reproduce

```bash
python scripts/benchmarks/eval_radstral.py --model AleksanderObuchowski/Radstral-1B --hf_eval_repo AleksanderObuchowski/Radstral-Eval-Suite --seed 42 --output results/eval_radstral_seed42.json
```

Needs **1 GPU** (`RTX 6000 PRO`), takes **2.2 minutes** per run (swap `--model mistralai/Mistral-Multimodal-Embed-1B` and `--seed 41/42/43` for 3-seed baseline comparison). Full two-stage Halo training + Model Soup command is in `competition/submission.yaml` (`2x RTX 6000 PRO`, ~202 minutes total).

## What it builds on

- `https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B`
- `https://huggingface.co/datasets/timm/nih-chest-xray-14`
- `https://huggingface.co/datasets/eltorio/ROCOv2-radiology`
- `https://huggingface.co/datasets/rajpurkarlab/ReXGradient-160K`
- `https://huggingface.co/datasets/ibrahimhamamci/CT-RATE`
- `https://huggingface.co/datasets/jxie/flickr8k`

## Limits

General-domain Flickr8k R@1 has a minor `-1.20 pp` trade-off (`0.8420 -> 0.8300`; R@5 `0.9810 -> 0.9710`). On NIH14 Linear Probe, proprietary MedImageInsight remains higher (`0.8372` vs `0.7944`), while Radstral-1B outperforms it on RadDelta, CIR@5 (`2.71x`), and 3D Chest CT. 3D training covers Chest CT (18 abnormalities), not abdominal CT. Gated clinical datasets (ReXGradient-160K, CT-RATE) are not redistributed in public HF repos and require HF access to reproduce locally via `radstral/scripts/build_full_2d.py` and `build_full_3d_ct.py`. Research model only; not cleared for clinical diagnosis.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
