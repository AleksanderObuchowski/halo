#!/usr/bin/env python3
"""Generate publication-quality figures for Radstral-1B v4 competition submission."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)
ROOT = Path("/ai/projects/neuroai/radstral")
RES = ROOT / "halo-private" / "radstral" / "results"
TF_DIR = ROOT / "data" / "tokenfactory_v4"
FIG_DIR = ROOT / "halo-private" / "radstral" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 220,
        "savefig.bbox": "tight",
    }
)


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fig1_external_ood_leaderboard() -> None:
    ext1 = RES / "external_ood"
    ext2 = RES / "external_ood_ext"

    models = [
        ("Clipstral Base", "clipstral_base.json", "clipstral_base.json", 0.5863, "#9ca3af"),
        ("BiomedCLIP", "biomedclip.json", "biomedclip.json", None, "#60a5fa"),
        ("MedImageInsight", "medimageinsight.json", "medimageinsight.json", None, "#818cf8"),
        ("MedSigLIP", "medsiglip.json", "medsiglip.json", None, "#f59e0b"),
        ("Radstral v3", "radstral_v3_soup_balanced_560.json", "radstral_v3_soup_balanced_560.json", 0.8587, "#34d399"),
        (
            "Radstral v4 (Ours)",
            "radstral_v4_soup_balanced_560.json",
            "radstral_v4_soup_balanced_560.json",
            0.8559,
            "#059669",
        ),
    ]

    metrics = [
        "CheXpert-5\n(External OOD)",
        "VinDr-CXR\n(External OOD)",
        "LIDC-IDRI 3D\n(External OOD)",
        "TotalSeg MRI 3D\n(Organ AUROC)",
        "TotalSeg MRI 3D\n(I2T R@5)",
    ]
    data = {m[0]: [] for m in models}
    for name, f1, f2, _ct, _col in models:
        d1 = _load(ext1 / f1)["datasets"]
        d2 = _load(ext2 / f2)["datasets"]["totalseg_mri_heldout"]["modes"]
        mode_key = "3d_24" if "3d_24" in d2 else "2d_mean_24"
        data[name] = [
            d1["chexpert"]["classification"]["macro"]["competition"]["auroc"],
            d1["vindr_cxr"]["classification"]["macro"]["all"]["auroc"],
            d1["lidc_idri"]["classification"]["macro"]["all"]["auroc"],
            d2[mode_key]["classification"]["macro"]["all"]["auroc"],
            d2[mode_key]["retrieval_en"]["recall"]["i2t_r@5"]["recall"],
        ]

    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    x = np.arange(len(metrics))
    w = 0.13
    for i, (name, _, _, _, col) in enumerate(models):
        offset = (i - (len(models) - 1) / 2.0) * w
        vals = data[name]
        bars = ax.bar(
            x + offset,
            vals,
            width=w * 0.92,
            label=name,
            color=col,
            edgecolor="black" if "v4" in name else "none",
            linewidth=1.1 if "v4" in name else 0,
        )
        if "v4" in name:
            for b, v in zip(bars, vals, strict=True):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 0.012,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    fontweight="bold",
                    color="#065f46",
                )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Score (Macro AUROC / R@5)")
    ax.set_title("Radstral-1B v4 vs Foundation Baselines on Strictly Disjoint External 2D & 3D OOD Benchmarks")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=3, loc="upper right", frameon=True)
    fig.savefig(FIG_DIR / "fig1_external_ood_leaderboard.png")
    plt.close(fig)


def fig2_multilingual_ood() -> None:
    ml = RES / "multilingual_ood"
    models = [
        ("Clipstral Base", "clipstral_base.json", "#9ca3af"),
        ("BiomedCLIP", "biomedclip.json", "#60a5fa"),
        ("MedImageInsight", "medimageinsight.json", "#818cf8"),
        ("MedSigLIP", "medsiglip.json", "#f59e0b"),
        ("Radstral v3\n(EN-only)", "radstral_v3.json", "#34d399"),
        ("Radstral v4\n(Token Factory)", "radstral_v4.json", "#059669"),
    ]

    datasets = [
        ("chexpert", "CheXpert-5 (OOD)", "competition"),
        ("vindr_cxr", "VinDr-CXR (OOD)", "all"),
        ("lidc_idri", "LIDC-IDRI 3D (OOD)", "all"),
    ]
    langs = [("en", "English (EN)", "#1d4ed8"), ("es", "Spanish (ES)", "#d97706"), ("pl", "Polish (PL)", "#dc2626")]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True)
    for ax, (dk, title, mkey) in zip(axes, datasets, strict=True):
        x = np.arange(len(models))
        w = 0.25
        for li, (lk, llabel, col) in enumerate(langs):
            vals = []
            for _mname, fn, _ in models:
                d = _load(ml / fn)["datasets"][dk]["by_language"][lk]["macro"]
                vals.append(d[mkey]["auroc"])
            offset = (li - 1) * w
            bars = ax.bar(x + offset, vals, width=w * 0.92, label=llabel, color=col, alpha=0.88)
            v4_val = vals[-1]
            ax.text(
                bars[-1].get_x() + bars[-1].get_width() / 2,
                v4_val + 0.012,
                f"{v4_val:.3f}",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=7.6,
                fontweight="bold",
                color=col,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([m[0] for m in models], rotation=28, ha="right", fontsize=8.5)
        ax.set_title(title)
        ax.set_ylim(0.30, 1.03)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Zero-Shot Macro AUROC")
    axes[1].legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.34), frameon=True)
    fig.suptitle(
        "Multilingual Zero-Shot Clinical OOD Transfer (EN / ES / PL): Closing the -21 pp Polish Collapse via Nebius Token Factory",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(FIG_DIR / "fig2_multilingual_ood_en_es_pl.png")
    plt.close(fig)


def fig3_vindr_root_cause_fix() -> None:
    ext1 = RES / "external_ood"
    v3 = _load(ext1 / "radstral_v3_soup_balanced_560.json")["datasets"]["vindr_cxr"]["classification"]["per_class"]
    v4 = _load(ext1 / "radstral_v4_soup_balanced_560.json")["datasets"]["vindr_cxr"]["classification"]["per_class"]
    ms = _load(ext1 / "medsiglip.json")["datasets"]["vindr_cxr"]["classification"]["per_class"]

    classes = sorted(
        [c for c in v4 if v4[c]["auroc"] is not None], key=lambda c: v4[c]["auroc"] - v3[c]["auroc"], reverse=True
    )
    y = np.arange(len(classes))
    h = 0.26

    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    ax.barh(y - h, [v3[c]["auroc"] for c in classes], height=h, label="Radstral v3 (macro 0.8477)", color="#93c5fd")
    ax.barh(y, [ms[c]["auroc"] for c in classes], height=h, label="MedSigLIP (macro 0.8810)", color="#fbbf24")
    ax.barh(
        y + h,
        [v4[c]["auroc"] for c in classes],
        height=h,
        label="Radstral v4 (macro 0.8943, +4.66 pp)",
        color="#059669",
    )

    for i, c in enumerate(classes):
        diff = v4[c]["auroc"] - v3[c]["auroc"]
        if diff >= 0.03:
            ax.text(
                v4[c]["auroc"] + 0.006,
                i + h,
                f"+{diff * 100:.1f} pp",
                va="center",
                fontsize=8.3,
                fontweight="bold",
                color="#065f46",
            )

    ax.set_yticks(y)
    ax.set_yticklabels(classes)
    ax.invert_yaxis()
    ax.set_xlim(0.68, 1.05)
    ax.set_xlabel("Zero-Shot AUROC on External OOD VinDr-CXR (n=2,985)")
    ax.set_title(
        "VinDr-CXR Per-Class Gains Consistent with ReXGradient Negation & PU Fix (+18.3 pp Atelectasis, +13.1 pp Cardiomegaly)",
        pad=28,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.07), frameon=True)
    fig.savefig(FIG_DIR / "fig3_vindr_root_cause_fix.png")
    plt.close(fig)


def fig4_tokenfactory_audit() -> None:
    audit = _load(TF_DIR / "tokenfactory_audit_report.json")
    merge = audit["merge_stats"]["data_2d"]
    before = merge["rex_pos_neg_ratio_before"]
    after = merge["rex_pos_neg_ratio_after"]
    models = audit["token_factory_totals"]["per_model_requests_ok"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6))

    cls_sorted = sorted(before.keys(), key=lambda k: before[k], reverse=True)
    x = np.arange(len(cls_sorted))
    w = 0.38
    ax1.bar(x - w / 2, [before[k] for k in cls_sorted], width=w, label="v3 (before fix)", color="#ef4444", alpha=0.85)
    ax1.bar(
        x + w / 2,
        [after[k] for k in cls_sorted],
        width=w,
        label="v4 (deterministic + Token Factory)",
        color="#059669",
        alpha=0.9,
    )
    ax1.set_yscale("log")
    ax1.axhline(1.0, color="#374151", linestyle=":", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([c.replace("_", "\n") for c in cls_sorted], rotation=40, ha="right", fontsize=8)
    ax1.set_ylabel("Positive : Negative Ratio (log scale)")
    ax1.set_title("ReXGradient Label Balance Fix (explicit_normal: 0 -> 23,001)")
    ax1.legend(frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    m_items = sorted(models.items(), key=lambda kv: kv[1], reverse=True)
    m_names = [k.split("/")[-1] for k, _ in m_items]
    m_vals = [v for _, v in m_items]
    colors = ["#059669", "#0284c7", "#7c3aed", "#d97706", "#db2777"]
    bars = ax2.barh(np.arange(len(m_names)), m_vals, color=colors[: len(m_names)], alpha=0.9)
    for b, v in zip(bars, m_vals, strict=True):
        ax2.text(v + 350, b.get_y() + b.get_height() / 2, f"{v:,} reqs", va="center", fontsize=8.8, fontweight="bold")
    ax2.set_yticks(np.arange(len(m_names)))
    ax2.set_yticklabels(m_names)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(m_vals) * 1.24)
    ax2.set_xlabel("Completed API Requests (94,864 total records, 43.96M tokens)")
    ax2.set_title("Nebius Token Factory 5-Model Frontier Ensemble")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.subplots_adjust(wspace=0.48)
    fig.savefig(FIG_DIR / "fig4_tokenfactory_diversity_and_balance.png")
    plt.close(fig)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fig1_external_ood_leaderboard()
    fig2_multilingual_ood()
    fig3_vindr_root_cause_fix()
    fig4_tokenfactory_audit()
    logger.info("Generated all 4 publication figures in %s", FIG_DIR)
