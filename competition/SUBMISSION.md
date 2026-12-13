# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Mistral-Multimodal-Embed-1B`
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A (post-training track)
- Best-use tracks: `nebius` (`Best Use of Nebius Token Factory`)
- Team lead: `@AleksanderObuchowski`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We built a native Halo multimodal contrastive trainer (`halo/trainers/multimodal_embedding/`, including exact two-pass distributed `gradcache.py`, `scripts/training/multimodal_embedding.py`, `examples/embedding/mistral/radstral-clipstral-1b-v4-{2d,full}.yaml`, and `scripts/training/merge_radstral_soup.py`) to post-train `mistralai/Mistral-Multimodal-Embed-1B` (Clipstral) into **Radstral-1B (v4)** — a high-resolution (`560px`), multilingual (`EN / ES / PL`), unified 2D radiograph + native 3D volumetric CT/MRI embedding model.

Key technical contributions:
1. **Exact Two-Pass Distributed GradCache (`gradcache.py`) + Staged Per-Objective `.backward()`:** Scales 2D global contrastive batch size to `B_global = 1024` at `560px` on 2× RTX PRO 6000 (and `B_global_2d = 512` + `B_global_3d = 48 × 16` slices in Stage 2) with bit-exact RNG-restored gradient equivalence verified against uncached DDP (`tests/cpu/trainers/test_multimodal_embedding.py`, `atol = 1e-5`).
2. **CorLIP-PU + Multilingual `PathologyPrototypeLoss` with PU Negative Prior:** Assertion-compatible soft targets with positive-unlabeled partial-ontology masking, counterfactual hard negatives, and explicit EN/ES/PL pathology prototypes (`proto_pu_neg_weight = 0.12`, `proto_multilingual_prob = 0.25`) addressing a v3 positive-skew bias on ReXGradient (`explicit_normal: 0 -> 23,001`; `Atelectasis pos:neg 66.82 -> 0.45`, `Cardiomegaly 45.52 -> 0.29`).
3. **Diverse 5-Model Nebius Token Factory Clinical Data Pipeline (`radstral/scripts/generate_tokenfactory_data.py`, `merge_v4_enriched_data.py`, `audit_v4_dataset.py`):** Generated **94,864 zero-leakage clinical records** (**43,959,518 tokens**: `30.76M` prompt + `13.20M` completion, `99.99%` success) strictly on training splits across **5 frontier models** (`moonshotai/Kimi-K3.1-Pro`, `MiniMaxAI/MiniMax-M3.1-Flash`, `Qwen/Qwen3.8-27B`, `zai-org/GLM-5.4`, `deepseek-ai/DeepSeek-V4.1-Flash-1017`) using anti-mode-collapse persona/structure/temperature sampling (`ES unique_ratio=0.9531 / distinct-3=0.4100`, `PL unique_ratio=0.9890 / distinct-3=0.4753`, `3D CT/MRI unique_ratio >= 0.9992`, verified `0` ID/patient overlap across all `19` dev, held-out, and external OOD manifests in `radstral/results/tokenfactory_audit_report.json`).
4. **Native 3D Video-RoPE Volumetric Encoding + Rich 2D/3D RadDelta & CIR:** Feeds 16-slice 3-window HU stacks through Clipstral's 4-layer 3D RoPE `TemporalTokenEncoder` anchored by stop-grad `Video2DTo3DDistillLoss`, RadGenome region grounding, and Token-Factory-enriched 2D (`24,995` rich / `100k` total) & 3D (`10,000` rich / `25k` total) longitudinal RadDelta pairs.
5. **Dev-Selected Modality-Aware 2-Stage Checkpoint Soup (`merge_radstral_soup.py`):** Combines `0.25 × avg(Stage1 checkpoint-525, checkpoint_final) + 0.75 × avg(Stage2 checkpoint-600, checkpoint_final)` on 2D/text weights and `1.00 × avg(Stage2 checkpoint-600, checkpoint_final)` on `temporal_encoder.*`, selected strictly on dev before evaluating any frozen held-out or external OOD suite.

## Result

All architecture, hyperparameter, and checkpoint-soup decisions were selected strictly on development splits (`radstral/results/sota_dev/`). After freezing **Radstral-1B (v4)**, we scored the exact frozen checkpoint (`560px`) across **4 strictly untouched benchmark suites**: (1) **Held-Out Test** (`3` deterministic seeds `42/43/44`, `std = 0.0000` on all point estimates; zero patient/ID overlap with train & dev, pHash/dHash Hamming distance `<=5` dropped, `0` exact `text_long` overlap on ROCOv2 — audited in `radstral/results/sota_final_heldout/audit_heldout_{2d,3d,general}.json`); (2) **External 2D+3D OOD** (`5` completely unseen cohorts: CheXpert `n=234`, VinDr-CXR `n=2,985`, LIDC-IDRI 3D `n=132`, PadChest-GR `n=558`, IU-Xray `n=379`); (3) **Extended Cross-Modality 3D OOD** (TotalSegmentator 3D MRI `n=116` / `50` organs, AbdomenAtlas 3D CT `n=120`); and (4) **Multilingual Clinical OOD** (`EN / ES / PL` across CheXpert, VinDr-CXR, LIDC-IDRI 3D).

- **Headline:** NIH14 Zero-Shot Macro AUROC (`AUROC`) — **`0.5796` -> `0.8098`** (`+23.02 pp`, 95% CI `[0.7979, 0.8212]`), `1× RTX PRO 6000`, `image_size=560`, `seed=42` (`3` deterministic repeats `seeds 42/43/44`, `std = 0.0000`; beats Microsoft MedImageInsight `0.7719` by `+3.79 pp`, Google MedSigLIP `0.7098` by `+10.00 pp`, and BiomedCLIP `0.6589` by `+15.09 pp`).
- **Measured points (Clipstral Base -> Radstral-1B v4 `560px`, regressions included; held-out and multilingual Base evaluated at matched `560px`, external 2D/3D OOD Base evaluated at native `448px` with `560px` values also noted where run):**
  - **Held-Out NIH14 (`n=2,000`, `560px` matched, 13/13 evaluable classes win):** ZS `0.5796 -> 0.8098`, Sick-vs-Sick `0.5386 -> 0.7807` (#1 vs external baselines), Linear Probe `0.6760 -> 0.8082`
  - **Held-Out RadDelta-2D (`600` pairs, `560px` matched):** Dir `0.5183 -> 0.8267` (`+30.83 pp`), SvS Dir `0.5167 -> 0.8133` (`+29.67 pp`), Text AntiS `0.5433 -> 0.8183`, CIR@5 `0.0900 -> 0.2083` (`2.31×`, `+4.17 pp` vs v3), Added-Finding P@5 `0.0900 -> 0.2023`
  - **Held-Out ROCOv2 (`n=1,000`, `560px` matched, 0 `text_long` overlap):** R@1 `0.2120 -> 0.4460`, R@5 `0.4160 -> 0.7120`, R@10 `0.5315 -> 0.8085`
  - **Held-Out Flickr8k General Non-Regression (`n=500`, `560px` matched):** R@1 **`0.8700 -> 0.8750`** (`+0.50 pp`, zero forgetting / positive transfer), R@5 **`0.9830 -> 0.9920`** (`+0.90 pp`), R@10 `0.9990 -> 0.9970` (`-0.20 pp` minor dip)
  - **Held-Out CT-RATE 3D Native Video-RoPE (`120` patients, `300` 3D pairs, 17/18 classes win):** AUROC **`0.5863 -> 0.8559`** (`+26.96 pp` vs Base, `+7.86 pp` vs CT-CLIP v2 `0.7773`, `+24.59 pp` vs Merlin `0.6100`, `+4.45 pp` vs own 2D slice-mean `0.8114`), R@1 **`0.0042 -> 0.2458`** (`59.0×` Base, `2.57×` CT-CLIP v2 `0.0958`), R@5 **`0.0458 -> 0.4792`** (`+15.00 pp` vs CT-CLIP v2 `0.3292`), 3D Delta Dir `0.5300 -> 0.5900` (vs own 2D slice-mean `0.4833`)
  - **External OOD 2D+3D (strictly unseen cohorts; `external_ood` Base at native `448px` unless noted, `external_ood_ext` Base at `560px`):**
    - **VinDr-CXR (`n=2,985`):** Base `0.6359` (`448px`) / `0.6577` (`560px`) `->` **`0.8943`** (**#1 SOTA**, `+4.66 pp` vs v3 `0.8477`, `+1.33 pp` vs MedSigLIP `0.8810`, `+2.60 pp` vs MedImageInsight `0.8683`; per-class gains consistent with ReXGradient negation & PU fix: Atelectasis `+18.28 pp`, Cardiomegaly `+13.10 pp`, Pleural thickening `+9.62 pp`)
    - **CheXpert-5 (`n=234`):** Base `0.5062` (`448px`) / `0.5442` (`560px`) `->` **`0.8701`** (**#1 vs external baselines**: MedSigLIP `0.8641`, MedImageInsight `0.8064`, BiomedCLIP `0.6960`; v3 `0.8786`)
    - **LIDC-IDRI 3D CT (`n=132`):** Base `0.3833` (`448px`) `->` **`0.6885`** (**#1 vs v3 & external baselines**: v3 `0.6738`, BiomedCLIP `0.6559`, MedSigLIP `0.6435`, MedImageInsight `0.5723`)
    - **TotalSegmentator 3D MRI (`n=116`, 50 organs, cross-modality OOD, Base `560px`):** Base `0.5890 ->` **`0.6335`** (**#1 SOTA**, `+19.98 pp` vs v3 `0.4337`, beats MedSigLIP `0.6140` & MedImageInsight `0.5987`), I2T R@5 **`0.1810 -> 0.4569`** (#1), T2I R@5 `0.3017 -> 0.4569` (behind v3 `0.4914`)
    - **AbdomenAtlas 3D CT (`n=120`, regression on classification, Base `560px`):** 3D AUROC `0.6572 -> 0.5966` (`2d_mean_24: 0.6238`, below Base & MedImageInsight `0.6929`), while 3D T2I R@1/5/10 `0.025/0.100/0.167` beats abdominal-pretrained Merlin `0.008/0.058/0.125`
    - **PadChest-GR (`n=558`) & IU-Xray (`n=379`) Retrieval (Base `448px`):** PadChest-GR I2T R@1 `0.0036 -> 0.0789` (beats MedSigLIP `0.0681`); IU-Xray I2T R@1 `0.0000 -> 0.0422` (ties MedSigLIP `0.0422`)
  - **Multilingual Zero-Shot OOD (`EN / ES / PL` Macro Avg across CheXpert-5, VinDr-CXR, LIDC-IDRI 3D, all Clipstral models at matched `560px`):**
    - **Radstral-1B v4:** **`0.8176 EN / 0.8181 ES / 0.8157 PL`** (**#1 SOTA in ALL 3 languages**, only `0.19 pp` EN→PL gap; closes v3's CheXpert Polish collapse by `+20.26 pp` `0.6690 -> 0.8715`; beats MedSigLIP `0.7962 / 0.7936 / 0.7766`, MedImageInsight `0.7490 / 0.7861 / 0.5713`, BiomedCLIP `0.7130 / 0.3655 / 0.5166`, and Clipstral Base `560px` `0.5284 / 0.5000 / 0.5017`)

Publication figures (in `radstral/figures/`): `fig1_external_ood_leaderboard.png`, `fig2_multilingual_ood_en_es_pl.png`, `fig3_vindr_root_cause_fix.png`, `fig4_tokenfactory_diversity_and_balance.png`.

## How to reproduce

Runs on unmodified `base_commit` (`2edfc96f20515d17341b90bbee25ac3186076df2`) and `work` with zero tokens (`1 GPU`, ~`1.5 min` for Radstral-1B v4 at `560px`; Base ~`2.0 min`):

```bash
python -c "from huggingface_hub import hf_hub_download; import subprocess, sys; p = hf_hub_download('AleksanderObuchowski/Radstral-Eval-Suite', 'eval_radstral.py', repo_type='dataset'); sys.exit(subprocess.call([sys.executable, p, '--model', 'AleksanderObuchowski/Radstral-1B', '--hf_eval_repo', 'AleksanderObuchowski/Radstral-Eval-Suite', '--image_size', '560', '--seed', '42', '--output', '/tmp/radstral_eval_seed42.json']))"
```

Swap `--model mistralai/Mistral-Multimodal-Embed-1B` and `--seed 42/43/44` for matched `560px` baseline repeats. Full two-stage Halo training + modality-aware checkpoint soup command is in `competition/submission.yaml` (`2× RTX PRO 6000`, Stage 1 `333 min` + Stage 2 `298 min` = `631 min` total).

## What it builds on

- `https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B`
- `https://api.tokenfactory.nebius.com/v1/` (Nebius Token Factory: `moonshotai/Kimi-K3.1-Pro`, `MiniMaxAI/MiniMax-M3.1-Flash`, `Qwen/Qwen3.8-27B`, `zai-org/GLM-5.4`, `deepseek-ai/DeepSeek-V4.1-Flash-1017`)
- `https://huggingface.co/datasets/timm/nih-chest-xray-14`
- `https://huggingface.co/datasets/eltorio/ROCOv2-radiology`
- `https://huggingface.co/datasets/rajpurkarlab/ReXGradient-160K`
- `https://huggingface.co/datasets/ibrahimhamamci/CT-RATE`
- `https://huggingface.co/datasets/ibrahimhamamci/RadGenome-ChestCT`
- `https://huggingface.co/datasets/jxie/flickr8k`
- `https://github.com/Deepwise-AILab/ChestX-Det-Dataset`
- `https://figshare.com/articles/dataset/The_dataset_of_FracAtlas/22363012`
- `https://figshare.com/articles/dataset/GRAZPEDWRI-DX/14825193`

## Limits

On **AbdomenAtlas 3D CT** (out-of-domain abdominal lesions; 3D training is chest-dominated), Radstral-1B v4 3D AUROC (`0.5966`; `2d_mean_24`: `0.6238`) is lower than Clipstral Base (`0.6572`), abdominal-pretrained Merlin (`0.6311`), MedSigLIP (`0.6824`), and MedImageInsight (`0.6929`), although Radstral-1B v4 leads Merlin on 3D T2I retrieval (`0.025/0.100/0.167` vs `0.008/0.058/0.125`). Microsoft's MedImageInsight (~3.79M medical images, ~1.83M proprietary) remains higher on held-out NIH14 Linear Probe (`0.8229` vs `0.8082`), ROCOv2 R@1 (`0.4995` vs `0.4460`; BiomedCLIP `0.5575`), PadChest-GR I2T R@1 (`0.1093` vs `0.0789`), and IU-Xray I2T R@1 (`0.0739` vs `0.0422`; v4 ties MedSigLIP at `0.0422`). Compared to our earlier EN-only **Radstral v3**, v4 trades slightly lower scores on CT-RATE 3D AUROC (`0.8559` vs `0.8587`), CT-RATE 3D R@5 (`0.4792` vs `0.5458`), CT-RATE 3D R@10 (`0.6542` vs `0.7125`), 3D Delta Dir (`0.5900` vs `0.6900`), ROCOv2 R@1/R@5 (`0.4460/0.7120` vs `0.4580/0.7250`), RadDelta AntiS (`0.8183` vs `0.8250`), NIH14 SvS (`0.7807` vs `0.7818`), CheXpert-5 EN (`0.8701` vs `0.8786`), IU-Xray (`0.0422` vs `0.0528`), and TotalSeg T2I R@5 (`0.4569` vs `0.4914`) in exchange for large gains on VinDr-CXR (`+4.66 pp`), TotalSeg MRI AUROC (`+19.98 pp`), CIR@5 (`+4.17 pp`), Flickr8k retention, and Multilingual EN/ES/PL (`+11.11 pp` PL macro avg). On CT-RATE 3D, v4's 2D slice-mean Delta Dir is `0.4833` (below chance and Base `0.5233`, underscoring the need for native 3D Video-RoPE `0.5900`). Because v3→v4 jointly changes ReXGradient negation labels, PU prior, and Token Factory data, per-component attributions are correlational rather than single-variable ablations. On held-out Flickr8k (`560px`), R@1 (`+0.50 pp`) and R@5 (`+0.90 pp`) improve over Base while R@10 dips `-0.20 pp` (`0.9990 -> 0.9970`). On untouched NIH14, 13/14 classes have positives post-dedup (`Hernia` absent); on untouched CT-RATE 3D, 17/18 classes improve while `Bronchiectasis` dips (`0.7723 -> 0.7431`). Gated clinical datasets (ReXGradient-160K, CT-RATE, RadGenome-ChestCT) are excluded from `Radstral-Train-Public` per their DUAs and reproduced locally via `radstral/scripts/build_sota_{2d,3d}.py` + `generate_tokenfactory_data.py` + `merge_v4_enriched_data.py`. Upstream ROCOv2 and CT-RATE carry CC-BY-NC-SA-4.0 licenses. Research use only; not cleared for clinical diagnosis.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
