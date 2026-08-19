"""
Phase 5 — Model Comparison Plots

Fig 6: All-models ROC curves overlaid on one plot
Fig 7: Ensemble vs individual models — grouped bar chart (F1, F2, P, R)
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_HERE))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.visualization.style import (
    apply_dark_theme, QUANTUM, CLASSICAL, ENSEMBLE, ACCENT, PALETTE,
    TEXT, TEXT_DIM, BG, PANEL_BG, GRID,
    SINGLE_W, DOUBLE_W, SINGLE_H, DPI,
)
from src.classical.baseline_metrics import identify_crash_periods
from src.classical.threshold import generate_alerts


def _load_all():
    q_path   = os.path.join(PROJECT_ROOT, "outputs", "optimal", "results.csv")
    c_path   = os.path.join(PROJECT_ROOT, "outputs", "classical", "classical_results.csv")
    spx_path = os.path.join(PROJECT_ROOT, "data", "processed", "clean_nifty_index.csv")
    q_df  = pd.read_csv(q_path,   index_col=0, parse_dates=True)
    c_df  = pd.read_csv(c_path,   index_col=0, parse_dates=True)
    spx   = pd.read_csv(spx_path, index_col=0, parse_dates=True).squeeze()
    return q_df, c_df, spx


def _f2(p, r):
    return 5 * p * r / (4 * p + r + 1e-12)


def plot_roc_curves(out_path):
    """
    Fig 6: ROC curves for all models:
      - Quantum (K*=5, tau_q)
      - Classical (tau_C, inverted)
      - Ensemble (linear alpha=0.3)
      - Random baseline (diagonal)
    """
    apply_dark_theme()
    q_df, c_df, spx = _load_all()

    crash_labels = identify_crash_periods(spx).reindex(q_df.index, method="nearest").fillna(0)
    y_true = crash_labels.values.astype(int)

    tau_q = q_df["tau_q"].values
    tau_c = c_df["mixing_time_pmfg"].reindex(q_df.index, method="nearest").values

    # Normalize for ensemble
    def norm(s):
        return (s - s.min()) / (s.max() - s.min() + 1e-12)

    tau_q_n = norm(tau_q)
    tau_c_n = 1.0 - norm(tau_c)   # invert: low tau_C = crash

    ensemble_03 = 0.3 * tau_q_n + 0.7 * tau_c_n

    models = [
        ("Quantum Walker (K*=5)",     tau_q_n,      QUANTUM,    "--"),
        ("Classical PMFG Walker",     tau_c_n,      CLASSICAL,  "-."),
        ("Ensemble (linear α=0.3)",   ensemble_03,  ENSEMBLE,   "-"),
    ]

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(DOUBLE_W * 0.75, SINGLE_H))

    # ── ROC curves ────────────────────────────────────────────────────────
    ax_roc.plot([0, 1], [0, 1], color=TEXT_DIM, lw=1, ls=":", label="Random (AUC=0.50)")

    for name, scores, color, ls in models:
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_auc = auc(fpr, tpr)
        ax_roc.plot(fpr, tpr, color=color, lw=2.0, ls=ls,
                    label=f"{name} (AUC={roc_auc:.3f})")

    ax_roc.set_xlabel("False Positive Rate", color=TEXT)
    ax_roc.set_ylabel("True Positive Rate", color=TEXT)
    ax_roc.set_title("ROC Curves — All Models", color=TEXT, fontsize=12)
    ax_roc.legend(loc="lower right", framealpha=0.85, fontsize=8)
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.08)

    # ── Precision-Recall curves ───────────────────────────────────────────
    for name, scores, color, ls in models:
        if len(np.unique(y_true)) < 2:
            continue
        prec, rec, _ = precision_recall_curve(y_true, scores)
        ap = average_precision_score(y_true, scores)
        ax_pr.plot(rec, prec, color=color, lw=2.0, ls=ls,
                   label=f"{name} (AP={ap:.3f})")

    # Baseline (fraction of positives)
    baseline = y_true.mean()
    ax_pr.axhline(baseline, color=TEXT_DIM, lw=1, ls=":",
                  label=f"Random (AP={baseline:.3f})")

    ax_pr.set_xlabel("Recall", color=TEXT)
    ax_pr.set_ylabel("Precision", color=TEXT)
    ax_pr.set_title("Precision-Recall Curves", color=TEXT, fontsize=12)
    ax_pr.legend(loc="upper right", framealpha=0.85, fontsize=8)
    ax_pr.set_xlim(-0.02, 1.08)
    ax_pr.set_ylim(-0.02, 1.08)

    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")
    return out_path


def plot_ensemble_comparison(out_path):
    """
    Fig 7: Grouped bar chart comparing all ensemble variants.
    Metrics: Precision, Recall, F1, F2.
    Data loaded from outputs/experiments/ensemble/summary.csv.
    """
    apply_dark_theme()

    ens_path = os.path.join(PROJECT_ROOT, "outputs", "experiments", "ensemble", "summary.csv")
    if not os.path.exists(ens_path):
        print(f"  Ensemble summary not found: {ens_path}")
        return None

    df = pd.read_csv(ens_path)

    # Shorten model names for display
    name_map = {
        "quantum_only (score)":    "Quantum Only",
        "classical_only (score)":  "Classical Only",
        "linear_alpha_0.1":        "Linear (a=0.1)",
        "linear_alpha_0.3":        "Linear (a=0.3)",
        "linear_alpha_0.5":        "Linear (a=0.5)",
        "linear_alpha_0.7":        "Linear (a=0.7)",
        "linear_alpha_0.9":        "Linear (a=0.9)",
        "vote_AND":                "Vote AND",
        "vote_OR":                 "Vote OR",
    }
    df["short_name"] = df["model"].map(name_map).fillna(df["model"])

    metrics = ["precision", "recall", "f1", "f2"]
    metric_labels = ["Precision", "Recall", "F1", "F2"]
    metric_colors = [ACCENT, CLASSICAL, QUANTUM, ENSEMBLE]

    n_models  = len(df)
    n_metrics = len(metrics)
    bar_w = 0.18
    x = np.arange(n_models)

    fig, ax = plt.subplots(figsize=(DOUBLE_W, SINGLE_H * 1.1))

    for mi, (metric, label, color) in enumerate(zip(metrics, metric_labels, metric_colors)):
        if metric not in df.columns:
            continue
        offset = (mi - n_metrics / 2 + 0.5) * bar_w
        bars = ax.bar(x + offset, df[metric], width=bar_w,
                      color=color, alpha=0.82, label=label, zorder=3)
        # Value labels on bars
        for bar in bars:
            h = bar.get_height()
            if h > 0.02:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                        f"{h:.2f}", ha="center", va="bottom",
                        fontsize=6.5, color=TEXT_DIM)

    # Highlight best ensemble
    if "f2" in df.columns:
        best_ens_idx = df["f2"].idxmax()
        ax.axvspan(best_ens_idx - 0.45, best_ens_idx + 0.45,
                   color=ENSEMBLE, alpha=0.08, label="Best Ensemble", zorder=0)

    ax.set_xticks(x)
    ax.set_xticklabels(df["short_name"], rotation=30, ha="right",
                       color=TEXT_DIM, fontsize=8)
    ax.set_ylabel("Score", color=TEXT)
    ax.set_ylim(0, 1.12)
    ax.set_title(
        "Ensemble Model Comparison (H5: Ensemble F2 > Individual F2)",
        color=TEXT, fontsize=12,
    )
    ax.legend(framealpha=0.85, loc="upper right")
    ax.yaxis.grid(True, alpha=0.3, zorder=0)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")
    return out_path
