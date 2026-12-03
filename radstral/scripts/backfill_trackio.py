"""Backfill already-completed baseline and Arm 1 pilot runs into trackio."""

from __future__ import annotations

import json
import math
from pathlib import Path

import trackio


PROJECT = "radstral-pilot"


def flatten_eval(results: dict) -> dict[str, float]:
    flat: dict[str, float] = {}
    if "nih14" in results:
        for k in ("zs_macro_auroc", "zs_sick_vs_sick_macro_auroc", "linear_probe_macro_auroc"):
            flat[f"eval/nih14_{k}"] = float(results["nih14"][k])
    if "raddelta_2d" in results:
        for k in (
            "delta_dir_acc_overall",
            "delta_dir_acc_sick_vs_sick",
            "delta_txt_antisym_acc_overall",
            "delta_txt_antisym_acc_sick_vs_sick",
            "cir_clinical_exact_set_hit5",
            "cir_added_finding_prec5",
        ):
            v = results["raddelta_2d"].get(k)
            if v is not None and math.isfinite(float(v)):
                flat[f"eval/raddelta_{k}"] = float(v)
    if "rocov2" in results:
        for k in ("mean_r1", "mean_r5", "mean_r10"):
            flat[f"eval/rocov2_{k}"] = float(results["rocov2"][k])
    for m, c in results.get("ct_rate_3d", {}).items():
        flat[f"eval/ct3d_{m}_zs_auroc"] = float(c["zs_macro_auroc"])
        for k in ("mean_r1", "mean_r5", "mean_r10"):
            flat[f"eval/ct3d_{m}_{k}"] = float(c["retrieval"][k])
        if "delta_3d" in c:
            flat[f"eval/ct3d_{m}_delta_dir"] = float(c["delta_3d"]["dir_acc"])
            flat[f"eval/ct3d_{m}_delta_antisym"] = float(c["delta_3d"]["txt_antisym_acc"])
    return flat


def log_eval_json(path: Path, run_name: str, group: str = "eval") -> None:
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    trackio.init(
        project=PROJECT,
        name=run_name,
        group=group,
        config={
            "model_name": data.get("model_name"),
            "model_type": data.get("model_type"),
            "checkpoint": data.get("checkpoint"),
            "wise_alpha": data.get("wise_alpha"),
            "image_size": data.get("image_size"),
        },
    )
    trackio.log(flatten_eval(data), step=0)
    trackio.finish()
    print(f"[trackio] backfilled {run_name} from {path}")


def log_train_history(path: Path, run_name: str, group: str) -> None:
    if not path.exists():
        return
    history = json.loads(path.read_text(encoding="utf-8"))
    trackio.init(
        project=PROJECT,
        name=run_name,
        group=group,
        config={"mode": group, "steps": 200, "image_size": 336, "global_batch": 96, "backfilled": True},
    )
    for row in history:
        step = int(row["step"])
        payload = {f"train/{k}": float(v) for k, v in row.items() if k != "step" and isinstance(v, (int, float))}
        trackio.log(payload, step=step)
    trackio.finish()
    print(f"[trackio] backfilled {run_name} ({len(history)} steps) from {path}")


def main() -> None:
    root = Path("/ai/projects/neuroai/radstral/runs")
    log_eval_json(root / "eval_baselines/clipstral_base.json", "eval_baseline_clipstral", group="baseline")
    log_eval_json(root / "eval_baselines/biomedclip.json", "eval_baseline_biomedclip", group="baseline")
    log_eval_json(root / "eval_baselines/medsiglip_448.json", "eval_baseline_medsiglip448", group="baseline")
    log_train_history(root / "pilot_arm1_vanilla/train_history.json", "pilot_arm1_vanilla", group="vanilla_infonce")
    log_eval_json(root / "pilot_arm1_vanilla/eval_raw.json", "eval_arm1_vanilla_raw", group="eval")
    log_eval_json(root / "pilot_arm1_vanilla/eval_wise07.json", "eval_arm1_vanilla_wise07", group="eval")


if __name__ == "__main__":
    main()
