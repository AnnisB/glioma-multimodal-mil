"""Generate publication-quality figures from benchmark outputs.

Produces three multi-panel 300-DPI figures in ``figures/``:
  1. ``fig1_ablation_tss.png``: Unimodal vs Multimodal ablation (5-seed mean ± SD)
     and post-hoc Temperature Scaling ECE reduction across models on unseen hospitals.
  2. ``fig2_calibration_selective.png``: Equal-mass Reliability Diagram (pooled
     across 5 seeds for WSI Gated-ABMIL), Risk-Coverage selective abstention curve
     (AUGRC), and Split Conformal Prediction (APS) coverage under hospital shift.
  3. ``fig3_attention_heatmaps.png``: Spatial Gated-ABMIL tile attention heatmaps
     (from level-0 WSI tile coordinates) across representative unseen test slides.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.calibration import expected_calibration_error
from src.evaluation.selective import compute_risk_coverage

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E2E8F0",
        "legend.framealpha": 0.92,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

CLASS_NAMES_FLAT = ["IDH-wt", "IDH-mut non-codel", "IDH-mut codel"]


def _load_ensemble_preds(
    preds_dir: Path, exp_name: str, seeds: List[int], calibrated: bool = True
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    prefix = "prob_cal" if calibrated else "prob_raw"
    dfs = []
    for s in seeds:
        p = preds_dir / f"{exp_name}_seed{s}_test.csv"
        if p.exists():
            dfs.append(pd.read_csv(p).sort_values("patient_id").reset_index(drop=True))
    ref = dfs[0].copy()
    prob_stack = np.stack(
        [d[[f"{prefix}_0", f"{prefix}_1", f"{prefix}_2"]].to_numpy() for d in dfs],
        axis=0,
    )
    return ref, prob_stack.mean(axis=0), ref["label"].to_numpy(dtype=np.int64)


def _equal_mass_reliability(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Compute equal-mass (adaptive quantile) reliability curve coordinates."""
    conf = np.max(probs, axis=1)
    acc = (np.argmax(probs, axis=1) == labels).astype(np.float64)
    order = np.argsort(conf)
    conf_s, acc_s = conf[order], acc[order]
    splits = np.array_split(np.arange(len(conf_s)), n_bins)
    bx = np.array([conf_s[idx].mean() for idx in splits if len(idx) > 0])
    by = np.array([acc_s[idx].mean() for idx in splits if len(idx) > 0])
    return bx, by


def plot_fig1_ablation(
    summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 1: Discrimination ablation + Temperature Scaling ECE reduction."""
    fig, axes = plt.subplots(
        1, 2, figsize=(14.8, 5.4), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )

    # Panel A: Grouped bar chart of 3-class Macro AUROC, Balanced Acc, Binary IDH AUROC
    ax = axes[0]
    labels = summary_df["label"].tolist()
    x = np.arange(len(labels))
    width = 0.26

    metrics = [
        ("cal_macro_auroc", "3-Class WHO Macro AUROC", "#1D4ED8"),
        ("cal_balanced_accuracy", "3-Class Balanced Accuracy", "#0D9488"),
        ("cal_idh_auroc", "Derived Binary IDH AUROC", "#7C3AED"),
    ]
    for idx, (m_col, m_label, color) in enumerate(metrics):
        means = summary_df[f"{m_col}_mean"].to_numpy()
        stds = summary_df[f"{m_col}_std"].to_numpy()
        bars = ax.bar(
            x + (idx - 1) * width,
            means,
            width=width,
            yerr=stds,
            capsize=2.8,
            label=m_label,
            color=color,
            alpha=0.88,
            edgecolor="white",
            linewidth=0.6,
        )
        for bar, val, sd in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + sd + 0.012,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#0F172A",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.8)
    ax.set_ylim(0.40, 1.13)
    ax.set_ylabel("Score on Unseen Test Hospitals (mean ± SD)")
    ax.set_title("A. Unimodal vs. Multimodal Ablation (6 Unseen TSS Hospitals)", pad=14)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        fontsize=8.2,
    )

    # Panel B: Post-hoc Temperature Scaling ECE Reduction across all models
    ax2 = axes[1]
    raw_ece = summary_df["raw_ece_mean"].to_numpy()
    raw_std = summary_df["raw_ece_std"].to_numpy()
    cal_ece = summary_df["cal_ece_mean"].to_numpy()
    cal_std = summary_df["cal_ece_std"].to_numpy()
    w2 = 0.35

    ax2.bar(
        x - w2 / 2,
        raw_ece,
        width=w2,
        yerr=raw_std,
        capsize=2.8,
        label="Uncalibrated (Raw)",
        color="#EF4444",
        alpha=0.82,
        edgecolor="white",
    )
    ax2.bar(
        x + w2 / 2,
        cal_ece,
        width=w2,
        yerr=cal_std,
        capsize=2.8,
        label="Post-hoc Temp. Scaling",
        color="#0D9488",
        alpha=0.90,
        edgecolor="white",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.8)
    ax2.set_ylim(0.0, 0.235)
    ax2.set_ylabel("Expected Calibration Error (ECE)")
    ax2.set_title("B. Calibration Error Under Hospital Shift (mean ± SD)", pad=14)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_fig2_calibration_selective(
    summary_df: pd.DataFrame,
    conformal_df: pd.DataFrame,
    preds_dir: Path,
    seeds: List[int],
    out_path: Path,
) -> None:
    """Figure 2: Reliability diagram, Risk-Coverage curve, and Split Conformal Prediction."""
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9))
    exps = summary_df["experiment"].tolist()

    # Panel A: Smooth equal-mass Reliability Diagram for WSI Only (pooled across 5 seeds)
    ax = axes[0]
    raw_list, cal_list, y_list = [], [], []
    for s in seeds:
        d = pd.read_csv(preds_dir / f"wsi_only_seed{s}_test.csv")
        raw_list.append(d[["prob_raw_0", "prob_raw_1", "prob_raw_2"]].to_numpy())
        cal_list.append(d[["prob_cal_0", "prob_cal_1", "prob_cal_2"]].to_numpy())
        y_list.append(d["label"].to_numpy(dtype=np.int64))
    p_raw_all = np.concatenate(raw_list, axis=0)
    p_cal_all = np.concatenate(cal_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)

    bx_raw, by_raw = _equal_mass_reliability(p_raw_all, y_all, n_bins=8)
    bx_cal, by_cal = _equal_mass_reliability(p_cal_all, y_all, n_bins=8)

    wsi_row = summary_df[summary_df["experiment"] == "wsi_only"].iloc[0]
    ax.plot(
        [0.35, 1.0],
        [0.35, 1.0],
        linestyle="--",
        color="#64748B",
        linewidth=1.3,
        label="Perfect calibration",
    )
    ax.plot(
        bx_raw,
        by_raw,
        marker="o",
        linewidth=2.1,
        color="#EF4444",
        label=f"WSI Raw (ECE={wsi_row['raw_ece_mean']:.3f})",
    )
    ax.plot(
        bx_cal,
        by_cal,
        marker="s",
        linewidth=2.2,
        color="#0D9488",
        label=f"WSI Temp. Scaled (ECE={wsi_row['cal_ece_mean']:.3f}, T={wsi_row['temperature_mean']:.2f})",
    )
    ax.set_xlim(0.38, 1.01)
    ax.set_ylim(0.30, 1.03)
    ax.set_xlabel("Mean Predicted Confidence (Equal-Mass Bins)")
    ax.set_ylabel("Empirical Accuracy on Unseen Hospitals")
    ax.set_title("A. Reliability Diagram (WSI Gated-ABMIL)")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.2)

    # Panel B: Risk-Coverage Curves (Selective Prediction)
    ax2 = axes[1]
    rc_models = [
        ("clinical_only", "Clinical Only (MLP)", "#94A3B8"),
        ("wsi_only", "WSI Only (ABMIL)", "#2563EB"),
        ("mm_wsi_clinical_gated", "WSI + Clinical (Gated)", "#0D9488"),
        ("mm_wsi_clin_rna_gated", "WSI + Clin + RNA (Gated)", "#7C3AED"),
    ]
    for exp_key, exp_lbl, color in rc_models:
        if exp_key not in exps:
            continue
        _, mean_p, y_t = _load_ensemble_preds(preds_dir, exp_key, seeds, calibrated=True)
        rc = compute_risk_coverage(mean_p, y_t, confidence_method="msp")
        valid = rc.coverages >= 0.25
        ax2.plot(
            rc.coverages[valid] * 100.0,
            rc.risks[valid] * 100.0,
            linewidth=2.2,
            color=color,
            label=f"{exp_lbl} (AUGRC={rc.augrc:.3f})",
        )

    ax2.set_xlim(24, 101)
    ax2.set_ylim(-1.5, 52.0)
    ax2.set_xlabel("Coverage (% of patients classified)")
    ax2.set_ylabel("Selective Error Rate (%)")
    ax2.set_title("B. Selective Abstention: Risk-Coverage Curve")
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8.0)

    # Panel C: Split Conformal Prediction (APS) on Unseen Test Hospitals
    ax3 = axes[2]
    conf_aps = conformal_df[conformal_df["method"] == "aps"].copy()
    for exp_key, exp_lbl, color in [
        ("wsi_only", "WSI Only (ABMIL)", "#2563EB"),
        ("mm_wsi_clinical_gated", "WSI + Clinical (Gated)", "#0D9488"),
        ("mm_wsi_clin_rna_gated", "WSI + Clin + RNA (Gated)", "#7C3AED"),
    ]:
        sub = conf_aps[conf_aps["experiment"] == exp_key].sort_values("target_coverage")
        if sub.empty:
            continue
        at90 = sub[np.isclose(sub["alpha"], 0.10)]
        sz90 = f" (|C|@90%={at90['avg_set_size_mean'].values[0]:.2f})" if not at90.empty else ""
        ax3.errorbar(
            sub["target_coverage"] * 100.0,
            sub["empirical_coverage_mean"] * 100.0,
            yerr=sub["empirical_coverage_std"] * 100.0,
            marker="o",
            capsize=3.2,
            linewidth=2.0,
            color=color,
            label=f"{exp_lbl}{sz90}",
        )

    ax3.plot(
        [78, 97],
        [78, 97],
        linestyle="--",
        color="#64748B",
        linewidth=1.3,
        label="Nominal target 1 - α",
    )
    ax3.set_xlabel("Nominal Target Coverage 1 - α (%)")
    ax3.set_ylabel("Empirical Coverage on Unseen Hospitals (%)")
    ax3.set_title("C. Split Conformal Prediction (APS) Under Shift")
    ax3.set_xlim(78, 97)
    ax3.set_ylim(74, 102)
    ax3.grid(True, linestyle="--", alpha=0.3)
    ax3.legend(loc="lower right", fontsize=7.9)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_fig3_attention_heatmaps(
    attn_npz_path: Path,
    out_path: Path,
) -> None:
    """Figure 3: Spatial Gated-ABMIL tile attention heatmaps on unseen test slides."""
    meta_path = attn_npz_path.with_suffix(".json")
    if not attn_npz_path.exists() or not meta_path.exists():
        print("Attention examples not found; skipping Figure 3.")
        return

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    data = np.load(attn_npz_path)

    n_ex = len(meta)
    fig, axes = plt.subplots(1, n_ex, figsize=(17.2, 4.7))
    if n_ex == 1:
        axes = [axes]

    sc = None
    for ax, rec in zip(axes, meta):
        key = rec["key"]
        attn = data[f"{key}_attn"]
        coords_key = f"{key}_coords"

        ranks = np.argsort(np.argsort(attn)) / max(len(attn) - 1, 1)
        true_lbl = CLASS_NAMES_FLAT[int(rec["true_label"])]
        probs = [rec["prob_0"], rec["prob_1"], rec["prob_2"]]
        pred_cls = int(np.argmax(probs))
        pred_lbl = CLASS_NAMES_FLAT[pred_cls]
        conf = probs[pred_cls]

        if coords_key in data:
            coords = data[coords_key]
            order = np.argsort(ranks)
            sc = ax.scatter(
                coords[order, 0],
                -coords[order, 1],
                c=ranks[order],
                cmap="inferno",
                s=4.5,
                alpha=0.92,
                linewidths=0,
                rasterized=True,
            )
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#CBD5E1")
                spine.set_linewidth(0.8)

        tag = "Ambiguous (Abstain)" if rec["role"] == "ambiguous_low_conf" else "Confident"
        ax.set_title(
            f"{tag} | TSS-{rec['tss_code']} (N={rec['n_tiles']})\n"
            f"True: {true_lbl}\n"
            f"Pred: {pred_lbl} (p={conf:.2f})",
            fontsize=9.3,
            pad=8,
        )

    fig.subplots_adjust(left=0.02, right=0.91, bottom=0.05, top=0.76, wspace=0.12)
    if sc is not None:
        cbar_ax = fig.add_axes([0.928, 0.14, 0.014, 0.56])
        cbar = fig.colorbar(sc, cax=cbar_ax)
        cbar.set_label("ABMIL Tile Attention Percentile", fontsize=9.5)

    fig.suptitle(
        "Gated-ABMIL Spatial Attention Maps on Unseen Test-Hospital Whole-Slide Images (UNI2-h Tiles)",
        fontsize=12.5,
        fontweight="bold",
        y=0.95,
    )
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    results_dir = REPO_ROOT / "results"
    figures_dir = REPO_ROOT / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    summary_df = pd.read_csv(results_dir / "benchmark_summary.csv")
    per_seed_df = pd.read_csv(results_dir / "per_seed_metrics.csv")
    conformal_df = pd.read_csv(results_dir / "conformal_summary.csv")
    seeds = sorted(per_seed_df["seed"].unique().tolist())

    plot_fig1_ablation(summary_df, figures_dir / "fig1_ablation_tss.png")
    plot_fig2_calibration_selective(
        summary_df,
        conformal_df,
        results_dir / "predictions",
        seeds,
        figures_dir / "fig2_calibration_selective.png",
    )
    plot_fig3_attention_heatmaps(
        results_dir / "attention_examples.npz",
        figures_dir / "fig3_attention_heatmaps.png",
    )


if __name__ == "__main__":
    main()
