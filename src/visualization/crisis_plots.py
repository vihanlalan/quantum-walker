"""
Phase 5 — Crisis Plots

Fig 2: Full tau_q timeseries with crash shading (2011-2025)
Fig 3: 7-panel per-crisis zoom-in plots
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_HERE))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.visualization.style import (
    apply_dark_theme, shade_crashes, add_crisis_labels,
    QUANTUM, CLASSICAL, CRASH_BAND, CRASH_LINE, TEXT, TEXT_DIM,
    BG, PANEL_BG, GRID, ENSEMBLE, ACCENT, CRISES,
    SINGLE_W, DOUBLE_W, SINGLE_H, DOUBLE_H, DPI,
)
from src.classical.baseline_metrics import identify_crash_periods


def _load_data():
    q_path = os.path.join(PROJECT_ROOT, "outputs", "optimal", "results.csv")
    c_path = os.path.join(PROJECT_ROOT, "outputs", "classical", "classical_results.csv")
    spx_path = os.path.join(PROJECT_ROOT, "data", "processed", "clean_nifty_index.csv")

    q_df  = pd.read_csv(q_path,  index_col=0, parse_dates=True)
    c_df  = pd.read_csv(c_path,  index_col=0, parse_dates=True)
    spx   = pd.read_csv(spx_path, index_col=0, parse_dates=True).squeeze()
    return q_df, c_df, spx


def plot_tau_q_timeseries(out_path):
    """
    Fig 2: Full 2011-2025 quantum tau_q timeseries with crash bands and
    classical mixing time on a secondary axis.
    """
    apply_dark_theme()
    q_df, c_df, spx = _load_data()

    crash_labels = identify_crash_periods(spx).reindex(q_df.index, method="nearest").fillna(0)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(DOUBLE_W, DOUBLE_H * 0.75),
                                    sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    fig.subplots_adjust(hspace=0.08)

    # ── Top panel: tau_q ──────────────────────────────────────────────────
    shade_crashes(ax1, crash_labels, alpha=0.20, label="Crash Period")

    ax1.plot(q_df.index, q_df["tau_q"], color=QUANTUM, lw=1.6,
             label=r"Quantum $\tau_q$ (K*=5)", zorder=3)

    # 85th percentile alert threshold (expanding window)
    expanding_thresh = q_df["tau_q"].expanding().quantile(0.85)
    ax1.plot(q_df.index, expanding_thresh, color=ACCENT, lw=1.0, ls="--",
             alpha=0.8, label="Alert threshold (pct-85)", zorder=2)

    # Mark actual alerts
    alerts = (q_df["tau_q"] >= expanding_thresh).astype(int)
    alert_dates = q_df.index[alerts == 1]
    ax1.scatter(alert_dates, q_df.loc[alert_dates, "tau_q"],
                color=ACCENT, s=20, zorder=4, alpha=0.7, label="Alert fired")

    ax1.set_ylabel(r"Quantum Mixing Time $\tau_q$ (Shannon Entropy)", color=TEXT)
    ax1.set_title(
        "Parameterized Szegedy Quantum Walk — Market Crash Detection (Nifty 50, 2011-2025)",
        color=TEXT, fontsize=13, pad=12,
    )
    ax1.legend(loc="upper left", framealpha=0.85)
    ax1.yaxis.grid(True, alpha=0.4)

    # ── Bottom panel: Nifty index ─────────────────────────────────────────
    spx_aligned = spx.reindex(q_df.index, method="nearest")
    ax2.plot(spx_aligned.index, spx_aligned.values, color=TEXT_DIM, lw=1.2,
             label="Nifty 50 Index")
    shade_crashes(ax2, crash_labels, alpha=0.25)

    ax2.set_ylabel("Nifty 50", color=TEXT)
    ax2.set_xlabel("Date", color=TEXT)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.legend(loc="upper left", framealpha=0.85)
    ax2.yaxis.grid(True, alpha=0.4)

    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")
    return out_path


def plot_per_crisis_zoomin(out_path):
    """
    Fig 3: 7-panel grid, one per named crisis event.
    Each panel shows tau_q (cyan), classical tau_C (amber), and the
    Nifty 50 index (dim), in a +-90 day window around the crisis.
    """
    apply_dark_theme()
    q_df, c_df, spx = _load_data()

    crash_labels = identify_crash_periods(spx).reindex(q_df.index, method="nearest").fillna(0)
    tau_c_aligned = c_df["mixing_time_pmfg"].reindex(q_df.index, method="nearest")

    n_crises = len(CRISES)
    ncols = 3
    nrows = (n_crises + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(DOUBLE_W, nrows * 3.8))
    axes = axes.flatten()

    # Normalize signals for overlay
    tau_q_norm = (q_df["tau_q"] - q_df["tau_q"].min()) / (q_df["tau_q"].max() - q_df["tau_q"].min())
    tau_c_norm = 1.0 - (tau_c_aligned - tau_c_aligned.min()) / (tau_c_aligned.max() - tau_c_aligned.min())

    for i, crisis in enumerate(CRISES):
        ax = axes[i]
        c_start = pd.Timestamp(crisis["start"]) - pd.Timedelta(days=90)
        c_end   = pd.Timestamp(crisis["end"])   + pd.Timedelta(days=60)

        mask = (q_df.index >= c_start) & (q_df.index <= c_end)
        if not mask.any():
            ax.set_visible(False)
            continue

        dates = q_df.index[mask]
        q_win = tau_q_norm[mask]
        c_win = tau_c_norm[mask]

        # Crash band
        cl_win = crash_labels[mask]
        shade_crashes(ax, cl_win, alpha=0.25, label="Crash Period")

        # Signals
        ax.plot(dates, q_win, color=QUANTUM,    lw=1.8, label=r"$\tau_q$ (quantum)", zorder=3)
        ax.plot(dates, c_win, color=CLASSICAL,  lw=1.4, ls="--", label=r"$\tau_C$ (classical)", zorder=2, alpha=0.85)

        # Alert threshold line (85th pctile expanding, cropped to window)
        thresh_win = q_df["tau_q"].expanding().quantile(0.85)[mask]
        thresh_norm = (thresh_win - q_df["tau_q"].min()) / (q_df["tau_q"].max() - q_df["tau_q"].min())
        ax.plot(dates, thresh_norm, color=ACCENT, lw=0.9, ls=":", alpha=0.8, label="Alert threshold")

        # Mark crisis boundary
        ax.axvline(pd.Timestamp(crisis["start"]), color=CRASH_LINE, lw=1.2, ls="-", alpha=0.7)
        ax.axvline(pd.Timestamp(crisis["end"]),   color=CRASH_LINE, lw=0.8, ls="--", alpha=0.5)

        ax.set_title(crisis["name"], color=TEXT, fontsize=10, pad=6)
        ax.set_ylim(-0.05, 1.15)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
        ax.tick_params(axis="x", labelsize=7)
        ax.yaxis.set_visible(False)
        ax.grid(True, alpha=0.3)

        if i == 0:
            ax.legend(loc="upper left", fontsize=7, framealpha=0.85)

    # Hide unused panels
    for j in range(n_crises, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(
        r"Per-Crisis $\tau_q$ vs $\tau_C$ — Normalised Signals (90-day lookback)",
        color=TEXT, fontsize=12, y=1.01,
    )
    fig.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")
    return out_path
