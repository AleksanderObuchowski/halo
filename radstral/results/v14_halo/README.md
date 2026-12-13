# MedClipstral v14 reproduction record

The six JSON files are paired evaluations of the released weights on December 14, 2026 (Warsaw time). Each JSON file contains aggregate scores only. The base checkout was `2edfc96f20515d17341b90bbee25ac3186076df2` and the training code was `06419d6a`. The two sides ran concurrently, one RTX PRO 6000 Blackwell per side. We used the same local Python environment for both. The official judging image was not tested.

## Evaluation

Use the command in [the manifest](../../../competition/submission.yaml) with `MODEL`, `SEED` and `OUTPUT` set for each run. Its bootstrap downloads the same evaluation script for both checkouts. The original Halo base has no evaluator for Clipstral. The script's SHA-256 is `93d1450ae839aaff7fc78be4dea3ba9d717fe9c06389cdd93428d1c78ed83e85`. The submitted copy can also be run directly from the project root.

```bash
set -eu
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=4
for model in mistralai/Mistral-Multimodal-Embed-1B lion-ai/MedClipstral-1B; do
  for seed in 42 43 44; do
    python scripts/benchmarks/eval_radstral.py --model "$model" \
      --hf_eval_repo lion-ai/Radstral-1B-Eval --image_size 560 --seed "$seed" \
      --output "/tmp/${model##*/}-$seed.json"
  done
done
```

[Evaluation package](https://huggingface.co/datasets/lion-ai/Radstral-1B-Eval) revision `a9c2fc096a804d868542b19a76ef39d1baccc16c` requires access approval. The clean source exports used authorized Hub access and the local download cache. An anonymous fetch returned HTTP 401. The competition's credential-free rerun is blocked while this gate remains.

We use the arithmetic mean of three evaluations per model, including deterministic metrics. The small variation in linear probe scores across environments does not affect the zero-shot headline. The separate nine-dataset analysis in the [technical writeup](https://huggingface.co/spaces/lion-ai/MedClipstral) uses different preprocessing and scoring. Only the matched-resolution four-suite evaluation is claimed in the manifest.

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
