"""
Phase 5 — Ablation Plots

Fig 4: Training steps ablation (F1 & Cohen's d vs K)
Fig 5: Phase 4 ablation summary heatmap
Fig 8: Window size Goldilocks zone
Fig 9: Universe size scaling
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_HERE))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.visualization.style import (
    apply_dark_theme, QUANTUM, CLASSICAL, ENSEMBLE, ACCENT,
    TEXT, TEXT_DIM, BG, PANEL_BG, GRID,
    SINGLE_W, DOUBLE_W, SINGLE_H, DPI,
)


def plot_train_steps_ablation(out_path):
    """
    Fig 4: Dual-axis — F1 (cyan bars) + Cohen's d (orange line) vs K.
    Also overlays mean_theta_drift as a dashed red line on right axis.
    """
    apply_dark_theme()
    path = os.path.join(PROJECT_ROOT, "outputs", "experiments",
                        "ablation_train_steps", "summary.csv")
    df = pd.read_csv(path)
    df["K"] = df["model"].str.extract(r"train_steps_(\d+)").astype(int)
    df = df.sort_values("K").reset_index(drop=True)

    fig, ax1 = plt.subplots(figsize=(SINGLE_W, SINGLE_H))
    ax2 = ax1.twinx()
    ax3 = ax1.twinx()
    ax3.spines["right"].set_position(("axes", 1.13))
    ax3.spines["right"].set_visible(True)
    ax3.spines["right"].set_color(ACCENT)

    x = np.arange(len(df))
    bar_w = 0.5

    # F1 bars (cyan)
    bars = ax1.bar(x, df["f1"], width=bar_w, color=QUANTUM, alpha=0.75,
                   label="F1 Score", zorder=3)
    ax1.set_ylabel("F1 Score", color=QUANTUM)
    ax1.tick_params(axis="y", colors=QUANTUM)
    ax1.set_ylim(0, max(df["f1"].max() * 1.5, 0.7))

    # Cohen's d line (amber)
    if "cohens_d" in df.columns:
        ax2.plot(x, df["cohens_d"], color=CLASSICAL, lw=2.2, marker="o",
                 ms=6, label="Cohen's d", zorder=4)
        ax2.set_ylabel("Cohen's d (effect size)", color=CLASSICAL)
        ax2.tick_params(axis="y", colors=CLASSICAL)
        ax2.spines["right"].set_color(CLASSICAL)

    # Theta drift dashed line (coral)
    if "mean_theta_drift" in df.columns:
        ax3.plot(x, df["mean_theta_drift"], color=ACCENT, lw=1.6,
                 ls="--", marker="s", ms=5, alpha=0.85, label=r"Mean $\|\Delta\Theta\|_F$", zorder=4)
        ax3.set_ylabel(r"Mean $\|\Delta\Theta\|_F$ (drift)", color=ACCENT)
        ax3.tick_params(axis="y", colors=ACCENT)

    # Annotate optimal K*
    best_idx = df["f1"].idxmax()
    ax1.annotate(
        f"K*={df.loc[best_idx, 'K']}",
        xy=(best_idx, df.loc[best_idx, "f1"]),
        xytext=(best_idx + 0.3, df.loc[best_idx, "f1"] + 0.05),
        color=TEXT, fontsize=9,
        arrowprops=dict(arrowstyle="->", color=TEXT, lw=1.2),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([str(k) for k in df["K"]], color=TEXT_DIM)
    ax1.set_xlabel("Training Steps per Window (K)", color=TEXT)
    ax1.set_title(
        "Training Budget Ablation: Performance vs Compute per Window",
        color=TEXT, fontsize=12,
    )

    # Combined legend
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels() if "cohens_d" in df.columns else ([], [])
    handles3, labels3 = ax3.get_legend_handles_labels() if "mean_theta_drift" in df.columns else ([], [])
    ax1.legend(handles1 + handles2 + handles3, labels1 + labels2 + labels3,
               loc="upper right", framealpha=0.85)

    ax1.yaxis.grid(True, alpha=0.3, zorder=0)
    ax1.set_axisbelow(True)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")
    return out_path


def plot_ablation_heatmap(out_path):
    """
    Fig 5: Heatmap of F1 and AUC across all Phase 4 ablation experiments.
    Rows = ablation type, Columns = variant value.
    """
    apply_dark_theme()

    ablation_data = {
        "Walk Depth (t)": {
            "path": "ablation_walk_depth/summary.csv",
            "key_re": r"walk_steps_(\d+)",
            "xlabel": "Walk Steps t",
        },
        "Window Size (T)": {
            "path": "ablation_window_size/summary.csv",
            "key_re": r"T_window_(\d+)",
            "xlabel": "T_window (days)",
        },
        "Universe Size (N)": {
            "path": "ablation_universe_size/summary.csv",
            "key_re": r"n_assets_(\d+)",
            "xlabel": "N Assets",
        },
        "Threshold Method": {
            "path": "ablation_threshold/summary.csv",
            "key_re": r"threshold_method_(.+)",
            "xlabel": "Method",
        },
    }

    exp_dir = os.path.join(PROJECT_ROOT, "outputs", "experiments")
    rows_f1, rows_auc, row_labels = [], [], []

    for ablation_name, info in ablation_data.items():
        full_path = os.path.join(exp_dir, info["path"])
        if not os.path.exists(full_path):
            continue
        df = pd.read_csv(full_path)
        df["variant"] = df["model"].str.extract(info["key_re"])[0]
        df = df.sort_values("variant")
        rows_f1.append(df["f1"].tolist())
        rows_auc.append(df["auc_roc"].tolist())
        row_labels.append(ablation_name)

    if not rows_f1:
        print("  No ablation data found, skipping heatmap.")
        return None

    # Pad rows to equal length
    max_cols = max(len(r) for r in rows_f1)
    rows_f1  = [r + [np.nan] * (max_cols - len(r)) for r in rows_f1]
    rows_auc = [r + [np.nan] * (max_cols - len(r)) for r in rows_auc]

    fig, (ax_f1, ax_auc) = plt.subplots(1, 2, figsize=(DOUBLE_W, max(3.5, len(row_labels) * 1.1)))

    cmap_f1  = mcolors.LinearSegmentedColormap.from_list("q_f1",  [BG, QUANTUM])
    cmap_auc = mcolors.LinearSegmentedColormap.from_list("q_auc", [BG, ENSEMBLE])

    def _draw_heatmap(ax, data, title, cmap, vmin=0, vmax=1):
        arr = np.array(data, dtype=float)
        im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels, color=TEXT, fontsize=9)
        ax.set_xticks([])
        ax.set_title(title, color=TEXT, fontsize=11)
        # Annotate cells
        for ri in range(arr.shape[0]):
            for ci in range(arr.shape[1]):
                val = arr[ri, ci]
                if not np.isnan(val):
                    ax.text(ci, ri, f"{val:.3f}", ha="center", va="center",
                            color=TEXT if val < 0.5 else BG, fontsize=8)

    _draw_heatmap(ax_f1,  rows_f1,  "F1 Score",  cmap_f1)
    _draw_heatmap(ax_auc, rows_auc, "AUC-ROC",   cmap_auc)

    fig.suptitle("Phase 4 Ablation Summary — F1 and AUC-ROC by Condition",
                 color=TEXT, fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")
    return out_path


def plot_window_size(out_path):
    """
    Fig 8: Window size vs F1 and AUC — Goldilocks zone visualization.
    Shows Q = T/N ratio as a secondary annotation.
    """
    apply_dark_theme()
    path = os.path.join(PROJECT_ROOT, "outputs", "experiments",
                        "ablation_window_size", "summary.csv")
    df = pd.read_csv(path)
    df["T"] = df["model"].str.extract(r"T_window_(\d+)").astype(int)
    df["Q"] = df["T"] / 47  # N=47 assets
    df = df.sort_values("T").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(SINGLE_W, SINGLE_H))

    x = np.arange(len(df))
    bar_w = 0.35

    ax.bar(x - bar_w/2, df["f1"],      width=bar_w, color=QUANTUM,   alpha=0.80, label="F1 Score")
    ax.bar(x + bar_w/2, df["auc_roc"], width=bar_w, color=CLASSICAL,  alpha=0.80, label="AUC-ROC")

    # Annotate Q values
    for i, (_, row) in enumerate(df.iterrows()):
        ax.text(i, max(row["f1"], row["auc_roc"]) + 0.03,
                f"Q={row['Q']:.1f}", ha="center", color=TEXT_DIM, fontsize=8)

    # Highlight optimal
    best_idx = df["f1"].idxmax()
    ax.axvspan(best_idx - 0.5, best_idx + 0.5, color=ENSEMBLE, alpha=0.08, label="Optimal zone")

    ax.set_xticks(x)
    ax.set_xticklabels([f"T={t}\n({t//21}mo)" for t in df["T"]], color=TEXT_DIM)
    ax.set_xlabel("Rolling Window Size", color=TEXT)
    ax.set_ylabel("Score", color=TEXT)
    ax.set_ylim(0, 1.0)
    ax.set_title("Window Size Sensitivity — Goldilocks Zone at T=252 (Q=5.36)",
                 color=TEXT, fontsize=12)
    ax.legend(framealpha=0.85)
    ax.yaxis.grid(True, alpha=0.3)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")
    return out_path


def plot_universe_size(out_path):
    """
    Fig 9: Universe size N vs F1 and AUC.
    Annotates the qubit count ceiling(log2(N))*2 for each N.
    """
    apply_dark_theme()
    path = os.path.join(PROJECT_ROOT, "outputs", "experiments",
                        "ablation_universe_size", "summary.csv")
    df = pd.read_csv(path)
    df["N"] = df["model"].str.extract(r"n_assets_(\d+)").astype(int)
    df["qubits"] = (df["N"] - 1).apply(lambda n: max(1, int(n).bit_length()) * 2)
    df = df.sort_values("N").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(SINGLE_W, SINGLE_H))

    x = np.arange(len(df))
    bar_w = 0.35

    ax.bar(x - bar_w/2, df["f1"],      width=bar_w, color=QUANTUM,   alpha=0.80, label="F1 Score")
    ax.bar(x + bar_w/2, df["auc_roc"], width=bar_w, color=CLASSICAL,  alpha=0.80, label="AUC-ROC")

    # Annotate qubit counts
    for i, (_, row) in enumerate(df.iterrows()):
        ax.text(i, max(row["f1"], row["auc_roc"]) + 0.03,
                f"{int(row['qubits'])} qubits", ha="center", color=TEXT_DIM, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"N={n}" for n in df["N"]], color=TEXT_DIM)
    ax.set_xlabel("Universe Size (N assets)", color=TEXT)
    ax.set_ylabel("Score", color=TEXT)
    ax.set_ylim(0, 1.0)
    ax.set_title(r"Universe Size Sensitivity — Qubit Overhead Scales as $O(\log N)$",
                 color=TEXT, fontsize=12)
    ax.legend(framealpha=0.85)
    ax.yaxis.grid(True, alpha=0.3)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")
    return out_path
