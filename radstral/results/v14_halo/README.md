# MedClipstral v14 reproduction record

The six JSON files are paired evaluations of the released weights on December 14, 2026 (Warsaw time). Each JSON file contains aggregate scores only. The base checkout was `2edfc96f20515d17341b90bbee25ac3186076df2` and the training code was `06419d6a`. The two sides ran concurrently, one RTX PRO 6000 Blackwell per side. We used the same local Python environment for both. The official judging image was not tested.

## Public evaluation

Use the [public evaluation package](https://huggingface.co/datasets/lion-ai/MedClipstral-Eval/tree/d61b3e661344f57106d565920bacfff4c37a5e50) from a clean Halo checkout. The command downloads a pinned runner, the same evaluator on both sides and an ordered index of test rows. It needs no credentials. The original Halo base has no Clipstral evaluator. The pinned evaluator has an obsolete docstring example for a gated archive. Use the public runner below. The local evaluator differs only in the corrected docstring. The pinned file's SHA-256 is `93d1450ae839aaff7fc78be4dea3ba9d717fe9c06389cdd93428d1c78ed83e85`.

The following loop explicitly selects each model. With MODEL unset, the base checkout selects Clipstral and the submission selects MedClipstral. The runner checks for the Halo root and detects the submitted evaluator at `scripts/benchmarks/eval_radstral.py`. Use the same software environment for both runs.

```bash
set -eu
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=4
for model in mistralai/Mistral-Multimodal-Embed-1B lion-ai/MedClipstral-1B; do
  for seed in 42 43 44; do
    MODEL="$model" SEED="$seed" OUTPUT="/tmp/${model##*/}-$seed.json" python -c 'from huggingface_hub import snapshot_download; import pathlib,subprocess,sys; p=pathlib.Path(snapshot_download("lion-ai/MedClipstral-Eval",repo_type="dataset",revision="d61b3e661344f57106d565920bacfff4c37a5e50",token=False)); subprocess.run([sys.executable,str(p/"public_eval.py")],check=True)'
  done
done
```

Allow about 14 GB of free disk space for both models and the shared source cache. The first run including downloads took about 3 min 11 s. A cached rerun took about 77 s. Download times depend on network conditions. The runner reads the following public test splits and creates disposable JPEGs and JSONL files locally. The model runs offline once the inputs are ready.

| Source | Revision | Selection |
|---|---|---|
| timm/nih-chest-xray-14 | c1bf579641b3256b4d49924436984b82bee5834d | 2,000 images and 600 synthetic cross-patient RadDelta comparisons |
| eltorio/ROCOv2-radiology | 80ffeef4eb8d34d27cb5c2815305f1d8aee8a83c | 1,000 image-caption pairs |
| jxie/flickr8k | 56f58c967835f7c508d684f36bd7897cca9d7634 | Test rows 500–999 with the first caption |

The [NIH Clinical Center](https://nihcc.app.box.com/v/ChestXray-NIHCC) supplied the original chest radiographs. See X. Wang et al., *ChestX-ray8*, CVPR 2017, pp. 2097–2106. The [dataset card](https://huggingface.co/datasets/lion-ai/MedClipstral-Eval) provides credits and the index format. The preprocessing follows [the held-out split builder](../../scripts/build_heldout_eval.py). We verified byte equality for all 3,500 reconstructed JPEGs, matching captions, labels and patient groups, and the same 600 ordered pairs, directions and prompts as in the original evaluation.

We pin Clipstral and its processor to `bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff` and MedClipstral to `44d498302d98121d9f232c9c7ce55e588b9ec434`. The base processor is shared. The JSON files here identify models by repository name. The public runner reports the corresponding snapshot hash when loading from the local cache.

We use the arithmetic mean of three evaluations per model, including deterministic metrics. The small variation in linear probe scores across environments does not affect the zero-shot headline. The separate nine-dataset analysis in the [technical writeup](https://huggingface.co/spaces/lion-ai/MedClipstral) uses different preprocessing and scoring. Only the matched-resolution four-suite evaluation is claimed in the manifest.

## Nebius Token Factory usage

We used the five models in the manifest for report enrichment, translations and change descriptions. These are aggregate API counters from five production job summaries. The pilot and work preceding a restarted counter are excluded. The counts measure generation activity, not the number of examples retained for v14.

| Generation job | Successful requests | Input tokens | Output tokens | Total tokens |
|---|---:|---:|---:|---:|
| ct3d_enrich_all | 6,379 | 3,957,516 | 2,581,546 | 6,539,062 |
| delta_2d_25k | 22,410 | 6,614,442 | 1,662,331 | 8,276,773 |
| delta_3d_10k | 10,000 | 2,955,323 | 757,058 | 3,712,381 |
| multilingual_2d_24k | 14,557 | 5,240,240 | 5,018,190 | 10,258,430 |
| rex_enrich_35k | 18,173 | 11,993,422 | 3,179,450 | 15,172,872 |
| Total | 71,519 | 30,760,943 | 13,198,575 | 43,959,518 |

## Data preparation

The [training inventory](https://huggingface.co/datasets/lion-ai/Radstral-1B-Train) describes the source terms, preprocessing, release contents and omitted material. Its revision was `8a9d312e04957282ed3537fb6a67c53556a07d76`. Obtain each restricted dataset from its provider. The Hub inventory alone cannot reproduce the full training set or the exact sampled text for restricted rows.

We include the preprocessing scripts in [radstral/scripts](../../scripts). Use a dedicated preparation environment with the authorized sources and intermediate data under the user's home directory. The versioned scripts preserve the directory layout of the original preprocessing jobs. Run them from `radstral/` with both that directory and the Halo root on `PYTHONPATH` (`export PYTHONPATH="$PWD:$PWD/.."` after changing into `radstral/`). They are offline preparation scripts with their own dependencies and are not part of the scoring command.

Place held-out reference manifests under `radstral/data/` and the FracAtlas region lookup at `radstral/data/fracatlas.jsonl`. Without that lookup, unmatched fracture regions default to unknown. These intermediates are not bundled.

1. Prepare the 2D and 3D pilot, full and SOTA inputs, then enrich text with `generate_tokenfactory_data.py` and `merge_v4_enriched_data.py`. Use `prepare_v5_data_and_teachers.py` for the teacher inputs.
2. Use the v6 annotation and mask builders, v7 image and volume builders, v9 pair and slice-label builders, and v10/v11 segmentation and change-pair builders. Run `v12/audit_and_split_v12_data.py` before assembling the training root.
3. From the project root, run the commands below with an empty destination and the exclusion list from the training inventory. Materialize symlink targets when moving the root to another host.

```bash
python radstral/scripts/build_training_root.py --source-root "$HOME" \
  --exclude-ids "$TRAIN_INVENTORY/code/eval_caption_overlap_ids.json" --out data/radstral
ln -s manifests/seg.jsonl data/radstral/seg.jsonl
```

We rebuilt the root from the authorized intermediates and matched all seven manifest hashes. The 21 examples flagged by the caption audit are absent from this training root. It contains 277,435 image entries, 7,882 volume entries, 84,024 image change pairs, 25,000 volume change pairs, 3,016 segmentation rows and 7,740 spatial counterfactual rows.

## Training

Mount [Clipstral](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) revision `bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff` at `/inputs/base`, [RAD-DINO](https://huggingface.co/microsoft/rad-dino) revision `110cbc18d5133582e320b43d53bf5c44e410c936` at `/inputs/teacher` and an empty writable output volume at `/outputs`. Use one node with four B300 GPUs. The first command below can finish on the original schedule during replay. Only its step-210 weights feed the restart.

### Dense alignment · seed 2026 · retain checkpoint-210 under the 840-step schedule

```bash
torchrun --master_addr=127.0.0.1 --nproc_per_node=4 scripts/training/multimodal_dense_alignment.py examples/embedding/mistral/radstral-v14-dense.yaml --output_dir=/outputs/v14short/dense --model_name_or_path=/inputs/base --dense_teacher=/inputs/teacher
```

Modal interrupted the first worker after step 221. The last 11 steps were discarded. For replay, keep the full schedule and use checkpoint-210. Optimizer and auxiliary state were not restored.

### Restart from weights only · seed 2027 · 630 steps

```bash
torchrun --master_addr=127.0.0.1 --nproc_per_node=4 scripts/training/multimodal_dense_alignment.py examples/embedding/mistral/radstral-v14-dense.yaml --output_dir=/outputs/v14r/dense --model_name_or_path=/outputs/v14short/dense/checkpoint-210 --dense_teacher=/inputs/teacher --seed=2027 --max_steps=630 --warmup_steps=30 --save_steps=105 --vision_lr=2.2e-5 --text_lr=4.4e-5 --ema_start_fraction=0.33333334
```

### Joint 2D and 3D training · seed 2026 · 480 steps from dense EMA

```bash
torchrun --master_addr=127.0.0.1 --nproc_per_node=4 scripts/training/multimodal_embedding.py examples/embedding/mistral/radstral-v14-joint.yaml --output_dir=/outputs/v14r/joint --model_name_or_path=/inputs/base --init_checkpoint=/outputs/v14r/dense/checkpoint_ema --max_steps=480 --warmup_steps=24
```


The [published model](https://huggingface.co/lion-ai/MedClipstral-1B) at revision `44d498302d98121d9f232c9c7ce55e588b9ec434` has weights SHA-256 `74583388df1eb844d7b4d1c2dcba56a33a0d8c7352d6f8548f5b80f932b4b913`.
