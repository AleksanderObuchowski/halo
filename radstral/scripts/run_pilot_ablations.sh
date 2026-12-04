#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${RADSTRAL_ROOT:-$(dirname "$SCRIPT_DIR")}"
export TMPDIR=/tmp
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

if [[ -n "${HF_TOKEN_FILE:-}" && -f "$HF_TOKEN_FILE" ]]; then
  export HF_TOKEN="$(tr -d '\r\n' < "$HF_TOKEN_FILE")"
fi

PID_FILE="runs/pilot_runner.pid"
DONE_FLAG="runs/pilot_ablations_done.flag"
rm -f "$DONE_FLAG"
echo $$ > "$PID_FILE"

cleanup() {
  local code=$?
  echo "[$(date '+%F %T')] Pilot runner exiting with code $code"
  rm -f "$PID_FILE"
  exit "$code"
}
trap cleanup EXIT

PYTHON=".venv/bin/python"
TORCHRUN=".venv/bin/torchrun"
PROJECT="radstral-pilot"

run_eval_pair() {
  local ckpt="$1"
  local out_dir="$2"
  local tag="$3"

  echo "[$(date '+%F %T')] Evaluating $tag (raw on GPU 0, WiSE-FT 0.70 on GPU 1)..."
  CUDA_VISIBLE_DEVICES=0 "$PYTHON" -u src/eval_suite.py \
    --model_type clipstral \
    --checkpoint "$ckpt" \
    --image_size 448 \
    --data_2d data/pilot_2d \
    --data_3d data/pilot_3d_ct \
    --ct_mode both \
    --output "${out_dir}/eval_raw.json" \
    --trackio_project "$PROJECT" \
    --trackio_run "eval_${tag}_raw" &
  local pid0=$!

  CUDA_VISIBLE_DEVICES=1 "$PYTHON" -u src/eval_suite.py \
    --model_type clipstral \
    --checkpoint "$ckpt" \
    --wise_alpha 0.70 \
    --image_size 448 \
    --data_2d data/pilot_2d \
    --data_3d data/pilot_3d_ct \
    --ct_mode both \
    --output "${out_dir}/eval_wise07.json" \
    --trackio_project "$PROJECT" \
    --trackio_run "eval_${tag}_wise07" &
  local pid1=$!

  wait "$pid0"
  wait "$pid1"
}

echo "============================================================"
echo "[$(date '+%F %T')] Starting Radstral Pilot Ablations (Arms 2, 3, 4)"
echo "PID=$$ | Project=$PROJECT"
echo "============================================================"

# --- Arm 2: CorLIP-PU (2D) ---
if [[ ! -f "runs/pilot_arm2_corlip/eval_wise07.json" ]]; then
  echo "[$(date '+%F %T')] >>> Arm 2: corlip_pu (200 steps @ 336px, global batch 96)"
  "$TORCHRUN" --nproc_per_node=2 --master_port=29512 src/train_radstral.py \
    --mode corlip_pu \
    --data_2d data/pilot_2d \
    --output_dir runs/pilot_arm2_corlip \
    --steps 200 --warmup_steps 20 --log_every 20 \
    --batch_size_2d 48 --image_size 336 \
    --vision_lr 1.5e-5 --text_lr 3.0e-5 --head_lr 6.0e-5 \
    --num_workers 4 --seed 42 \
    --trackio_project "$PROJECT" --trackio_run "pilot_arm2_corlip"

  run_eval_pair "runs/pilot_arm2_corlip/checkpoint_final" "runs/pilot_arm2_corlip" "arm2_corlip"
else
  echo "[$(date '+%F %T')] Arm 2 already evaluated, skipping."
fi

# --- Arm 3: Radstral 2D (CorLIP-PU + RadDelta) ---
if [[ ! -f "runs/pilot_arm3_radstral2d/eval_wise07.json" ]]; then
  echo "[$(date '+%F %T')] >>> Arm 3: radstral_2d (200 steps @ 336px, 2D=96 + Delta=32)"
  "$TORCHRUN" --nproc_per_node=2 --master_port=29513 src/train_radstral.py \
    --mode radstral_2d \
    --data_2d data/pilot_2d \
    --output_dir runs/pilot_arm3_radstral2d \
    --steps 200 --warmup_steps 20 --log_every 20 \
    --batch_size_2d 48 --batch_size_delta 16 --delta_weight 0.5 \
    --image_size 336 \
    --vision_lr 1.5e-5 --text_lr 3.0e-5 --head_lr 6.0e-5 \
    --num_workers 4 --seed 42 \
    --trackio_project "$PROJECT" --trackio_run "pilot_arm3_radstral2d"

  run_eval_pair "runs/pilot_arm3_radstral2d/checkpoint_final" "runs/pilot_arm3_radstral2d" "arm3_radstral2d"
else
  echo "[$(date '+%F %T')] Arm 3 already evaluated, skipping."
fi

# --- Arm 4: Radstral Joint 2D+3D (CorLIP-PU + RadDelta + 3D CT Video-RoPE) ---
if [[ ! -f "runs/pilot_arm4_joint/eval_wise085.json" ]]; then
  echo "[$(date '+%F %T')] >>> Arm 4: radstral_joint (200 steps @ 336px, 2D=96 + Delta=32 + 3D CT=12/4 every 2 steps)"
  "$TORCHRUN" --nproc_per_node=2 --master_port=29514 src/train_radstral.py \
    --mode radstral_joint \
    --data_2d data/pilot_2d \
    --data_3d data/pilot_3d_ct \
    --output_dir runs/pilot_arm4_joint \
    --steps 200 --warmup_steps 20 --log_every 20 \
    --batch_size_2d 48 --batch_size_delta 16 --delta_weight 0.5 \
    --batch_size_3d 6 --batch_size_delta_3d 2 --ct3d_every 2 --ct3d_weight 0.8 \
    --image_size 336 \
    --vision_lr 1.5e-5 --text_lr 3.0e-5 --head_lr 6.0e-5 \
    --num_workers 4 --seed 42 \
    --trackio_project "$PROJECT" --trackio_run "pilot_arm4_joint"

  run_eval_pair "runs/pilot_arm4_joint/checkpoint_final" "runs/pilot_arm4_joint" "arm4_joint"

  echo "[$(date '+%F %T')] Evaluating arm4_joint WiSE-FT 0.85 on GPU 0..."
  CUDA_VISIBLE_DEVICES=0 "$PYTHON" -u src/eval_suite.py \
    --model_type clipstral \
    --checkpoint "runs/pilot_arm4_joint/checkpoint_final" \
    --wise_alpha 0.85 \
    --image_size 448 \
    --data_2d data/pilot_2d \
    --data_3d data/pilot_3d_ct \
    --ct_mode both \
    --output "runs/pilot_arm4_joint/eval_wise085.json" \
    --trackio_project "$PROJECT" \
    --trackio_run "eval_arm4_joint_wise085"
else
  echo "[$(date '+%F %T')] Arm 4 already evaluated, skipping."
fi

# --- Summary Table ---
"$PYTHON" - <<'PY'
import json
from pathlib import Path

rows = [
    ("Clipstral Base", "runs/eval_baselines/clipstral_base.json"),
    ("BiomedCLIP", "runs/eval_baselines/biomedclip.json"),
    ("MedSigLIP-448", "runs/eval_baselines/medsiglip_448.json"),
    ("Arm1 Vanilla (raw)", "runs/pilot_arm1_vanilla/eval_raw.json"),
    ("Arm1 Vanilla (WiSE .70)", "runs/pilot_arm1_vanilla/eval_wise07.json"),
    ("Arm2 CorLIP-PU (raw)", "runs/pilot_arm2_corlip/eval_raw.json"),
    ("Arm2 CorLIP-PU (WiSE .70)", "runs/pilot_arm2_corlip/eval_wise07.json"),
    ("Arm3 Radstral-2D (raw)", "runs/pilot_arm3_radstral2d/eval_raw.json"),
    ("Arm3 Radstral-2D (WiSE .70)", "runs/pilot_arm3_radstral2d/eval_wise07.json"),
    ("Arm4 Joint 2D+3D (raw)", "runs/pilot_arm4_joint/eval_raw.json"),
    ("Arm4 Joint 2D+3D (WiSE .70)", "runs/pilot_arm4_joint/eval_wise07.json"),
    ("Arm4 Joint 2D+3D (WiSE .85)", "runs/pilot_arm4_joint/eval_wise085.json"),
]

print("\n==================== RADSTRAL PILOT ABLATION SUMMARY ====================")
hdr = f"{'Model':28s} | {'NIH ZS':>6s} | {'NIH SvS':>7s} | {'NIH LP':>6s} | {'dDir':>5s} | {'dSvS':>5s} | {'AntiS':>5s} | {'CIR5':>5s} | {'ROCO1':>5s} | {'CT3D':>6s} | {'CT2D':>6s} | {'CTdD':>5s}"
print(hdr)
print("-" * len(hdr))
for label, p in rows:
    path = Path(p)
    if not path.exists():
        continue
    d = json.loads(path.read_text())
    n = d.get("nih14", {})
    rd = d.get("raddelta_2d", {})
    rc = d.get("rocov2", {})
    ct = d.get("ct_rate_3d", {})
    c3 = ct.get("3d", {})
    c2 = ct.get("2d_mean", {})
    ct3 = f"{c3['zs_macro_auroc']:.4f}" if "zs_macro_auroc" in c3 else "   n/a"
    ct2 = f"{c2['zs_macro_auroc']:.4f}" if "zs_macro_auroc" in c2 else "   n/a"
    ctd = c3.get("delta_3d", c2.get("delta_3d", {})).get("dir_acc")
    ctd_s = f"{ctd:.3f}" if ctd is not None else "  n/a"
    print(
        f"{label:28s} | {n.get('zs_macro_auroc',0):6.4f} | {n.get('zs_sick_vs_sick_macro_auroc',0):7.4f} | "
        f"{n.get('linear_probe_macro_auroc',0):6.4f} | {rd.get('delta_dir_acc_overall',0):5.3f} | "
        f"{rd.get('delta_dir_acc_sick_vs_sick',0):5.3f} | {rd.get('delta_txt_antisym_acc_overall',0):5.3f} | "
        f"{rd.get('cir_clinical_exact_set_hit5',0):5.3f} | {rc.get('mean_r1',0):5.3f} | {ct3:>6s} | {ct2:>6s} | {ctd_s:>5s}"
    )
PY

touch "$DONE_FLAG"
echo "[$(date '+%F %T')] ALL PILOT ABLATIONS COMPLETED SUCCESSFULLY!"
