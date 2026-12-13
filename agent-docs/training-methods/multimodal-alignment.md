# Multimodal Alignment

Two stages post-train Clipstral (`mistralai/Mistral-Multimodal-Embed-1B`), an image, volume and text embedding model, on radiology data. Dense alignment trains the 2D vision and text towers on image-text pairs with spatial objectives. Temporal alignment then trains the temporal encoder on volume-text pairs while every other tensor stays frozen.

| Stage | Trainer | Script | Trains |
|---|---|---|---|
| Dense alignment | `DenseAlignmentTrainer` | `scripts/training/multimodal_dense_alignment.py` | vision tower, text tower, projections, logit scale |
| Temporal alignment | `TemporalAlignmentTrainer` | `scripts/training/multimodal_temporal_alignment.py` | `temporal_encoder.*` |

Dense alignment supports data parallelism with one process per GPU. Each rank computes the contrastive loss over the same gathered batch and replays its own examples. Auxiliary objectives use local batches. Gradients are averaged once before clipping. Temporal alignment still requires one GPU.

### Radstral v14

Run these commands from the repository root with the prepared dataset under `data/radstral`. The joint trainer resolves the mask paths relative to the manifest, so place a link to the segmentation manifest at the data root. The second stage fine-tunes the vision, text and temporal towers together from the dense EMA checkpoint.

```bash
ln -s manifests/seg.jsonl data/radstral/seg.jsonl
torchrun --standalone --nproc_per_node=4 scripts/training/multimodal_dense_alignment.py examples/embedding/mistral/radstral-v14-dense.yaml
torchrun --standalone --nproc_per_node=4 scripts/training/multimodal_embedding.py examples/embedding/mistral/radstral-v14-joint.yaml
```

The global image-text batch is 1024 in the first stage and 512 in the second. The joint stage also processes 64 volumes per step. Intermediate checkpoints contain model weights and processor files only.

## Data root

`data_root` is one directory. Each manifest field is a path relative to it, and so is every image or volume path inside a manifest, which makes the directory movable between hosts.

| Path | Read by | Content |
|---|---|---|
| `manifests/train_2d.jsonl` | dense | image-text rows |
| `manifests/delta_2d.jsonl` | dense | image pairs with a text for the change in each direction |
| `manifests/seg.jsonl` | dense | images with per-concept patch masks |
| `manifests/spatial_cf.jsonl` | dense | image pairs whose captions differ in one spatial attribute |
| `manifests/train_3d.jsonl` | both | volume-text rows (chest CT, abdominal CT, MRI, head CT) |
| `manifests/delta_3d.jsonl` | temporal | volume pairs with a text for the change in each direction |
| `manifests/bhsd_slice_labels.json` | both | per-slice haemorrhage labels of the head-CT volumes |
| `anchors/coco_base_anchor_560.npz` | dense | base-model embeddings of the natural-image rows, keyed by row id |

A manifest an enabled objective needs and cannot find raises at startup. `radstral/scripts/build_training_root.py` builds such a directory from manifests that hold absolute paths.

## The loop

Both stages run `ObjectiveLoop` (`halo/trainers/multimodal_embedding/objective_loop.py`). Each objective draws its own batch and backpropagates its own loss, the gradients add up, and one AdamW step follows. The objectives share one Python RNG, so their order is part of the recipe.

- The learning rate warms up linearly over `warmup_steps`, then follows a cosine down to `min_lr_ratio` of each group's rate.
- Each clip group is clipped to its own norm. A step whose gradient norm is not finite is skipped: no optimizer step, no weight-average update, and `step_skipped` in its metrics. More than 3 such steps in a row raise `FloatingPointError`.
- With `ema_decay > 0` a weight average starts after `ema_start_fraction` of the steps and is saved as `checkpoint_ema` beside `checkpoint_final`.
- `train_history.jsonl` gains one line of metrics as each step ends, so a running stage can be read from another process.
- `run_config.json` holds the parsed configuration, written before the model loads.

The loop writes its checkpoints once, at the end. It has no epoch mode, no intermediate save and no resume: an interrupted run starts again from step 1.

## Dense alignment

The contrastive objective embeds the whole batch without gradients, computes the batch-level losses on the cached embeddings, then replays the batch in chunks of `grad_cache_chunk_size` with gradients. A batch of 128 at 560 px fits on one 96 GB GPU this way. The dense regularizers run inside the second pass on the same forward.

| Objective | Batch | Enabled by |
|---|---|---|
| `contrastive` | main image-text batch | always; `siglip_weight`, `proto_weight` and `base_anchor_weight` add batch-level terms |
| dense regularizers | chunks of the main batch | `anti_sink_weight`, `sinder_weight`, `self_distill_weight`, `teacher_distill_weight`, `gram_anchor_weight`, `captioning_weight`, `coordinate_head_weight` |
| `resolution_consistency` | degraded copies of main-batch images | `resolution_consistency_weight` |
| `grounding` | images with patch masks | `grounding_weight` |
| `counterfactual` | spatial counterfactual pairs | `counterfactual_weight` |
| `slice_replay` | one slice per sampled volume | `slice_replay_weight` |
| `delta` | image pairs | `delta_weight` |

Every auxiliary objective is off at weight 0, and a recipe enables the ones it uses. `teacher_distill_weight` and `gram_anchor_weight` load `dense_teacher`, a frozen patch-feature model applied to chest radiographs. The adapters, the captioning decoder and the coordinate head exist only during training: they form their own optimizer group and clip group and are not saved.

The stage freezes `temporal_encoder`, so two runs from one base model differ only outside it.

## Averaging two runs

Two dense-alignment runs from one base model are averaged with [`merge_models.py`](../reference/scripts-reference.md#post-training-scripts), `--method linear` at equal weights. `--dtype float32` keeps the checkpoints' precision; the tool's default writes bf16. The stage never trains `temporal_encoder`, so the average leaves it as it was.

## Temporal alignment

`init_checkpoint` names the checkpoint to start from. Its weights, tokenizer and image processor are loaded, and the last two are saved unchanged, so the image size of the first stage carries through. The stage sets `requires_grad` on `temporal_encoder.*` alone, records a checksum of every frozen parameter, and raises before any write if one changed during training. The 2D tower runs without gradients, one volume at a time, on 16 slices at 336 px.

| Objective | Batch | Enabled by |
|---|---|---|
| `volume_contrastive` | main volume-text batch, mixed by `abdomen_ratio`, `mri_ratio` and `bhsd_ratio` | always; `focal_weight` adds the slice distillation term |
| `centred_residual` | 10 CT volumes | `centred_residual_weight` |
| `bhsd_slice` | 2 labelled head-CT volumes, every second step | `bhsd_slice_weight` |
| `delta_3d` | volume pairs | `delta_weight` |

## Launch

```bash
# stage 1, one process per seed, each on its own GPU
CUDA_VISIBLE_DEVICES=0 python scripts/training/multimodal_dense_alignment.py \
    examples/embedding/mistral/radstral-dense-alignment.yaml \
    --seed=2026 --output_dir=checkpoints/radstral-dense-alignment-seed2026 --report_to=none
CUDA_VISIBLE_DEVICES=1 python scripts/training/multimodal_dense_alignment.py \
    examples/embedding/mistral/radstral-dense-alignment.yaml \
    --seed=2027 --output_dir=checkpoints/radstral-dense-alignment-seed2027 --report_to=none

python scripts/after_training/merge_models.py --method linear --dtype float32 \
    --models checkpoints/radstral-dense-alignment-seed2026/checkpoint_ema \
             checkpoints/radstral-dense-alignment-seed2027/checkpoint_ema \
    --output_dir checkpoints/radstral-dense-alignment-average

# stage 2
python scripts/training/multimodal_temporal_alignment.py \
    examples/embedding/mistral/radstral-temporal-alignment.yaml --report_to=none
```

On one 96 GB GPU the dense recipe (1,200 steps, batch 128) takes about 13 s per step and 38 GB, and the temporal recipe (500 steps, batch 12) about 3.5 s per step. Every field's type and default is in [DenseAlignmentConfig](../reference/configuration-reference.md#densealignmentconfig) and [TemporalAlignmentConfig](../reference/configuration-reference.md#temporalalignmentconfig).

## Testing a setup

```bash
python scripts/training/multimodal_dense_alignment.py <config> \
    --max_steps=4 --logging_steps=1 --report_to=none
```

The first step takes about 50 s while the loaders start. Covering tests: `pytest tests/cpu/trainers -k multimodal -m cpu`.

## What to watch

| Signal | Reading |
|---|---|
| `loss_corlip`, `batch_acc` | Contrastive loss and in-batch accuracy of the main batch |
| `grad_norm_backbone`, `grad_norm_helpers` | Norm of each clip group before clipping |
| `objective_grad_norms` | Each objective's share of the accumulated gradient, every `grad_norm_logging_steps` |
| `sinder_max_ratio`, `border_amax_frac` | Outlier patch-token norms and the share of pooled maxima on border tokens; both fall when the dense regularizers work |
| `within_std` | Temporal stage: spread of a volume's temporal tokens; a collapse toward 0 means the tokens became constant |
| `step_skipped` | Present on a step whose gradient norm was not finite; any occurrence deserves a look at that step's losses |

## Related pages

- [Embedding](embedding.md) for text embedding models
- [Scripts Reference](../reference/scripts-reference.md) · [Configuration Reference](../reference/configuration-reference.md)
