"""
Visualization Logic for Classical Random Walker
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
import matplotlib.patches as mpatches

# Import locally from the classical module
from src.classical.baseline_metrics import identify_crash_periods
from src.data_processing.data_pipeline import CRISIS_EVENTS, CFG

def plot_results(results, nifty_idx, N, bench, output_path):
    """Five-panel publication figure with dark theme."""
    BG, PANEL, GRID     = "#0a0e14", "#111720", "#1e2a36"
    SPX_C, TAU_C, GAP_C = "#60a5fa", "#f87171", "#34d399"
    REF_C, EVT_C, SHADE = "#a78bfa", "#fbbf24", "#f87171"
    TEXT, SUB, MA_C     = "#e2e8f0", "#94a3b8", "#f1f5f9"
    TIME_C              = "#fb923c"

    if isinstance(nifty_idx, pd.DataFrame):
        nifty_idx = nifty_idx.squeeze()
    idx_a = nifty_idx.reindex(results.index, method="nearest")
    crash_labels = identify_crash_periods(idx_a)

    fig = plt.figure(figsize=(22, 20), facecolor=BG)
    fig.suptitle(
        "Classical Random Walker — Market Crash Detection\n"
        "Marchenko-Pastur + PMFG · "
        f"Nifty 50 ({N} stocks, 2010–2025)",
        fontsize=13, fontweight="bold", color=TEXT, y=0.99,
        fontfamily="monospace",
    )

    gs = gridspec.GridSpec(5, 1, hspace=0.08,
                           top=0.96, bottom=0.05, left=0.07, right=0.76)
    axes = [fig.add_subplot(gs[i]) for i in range(5)]

    for ax in axes:
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=SUB, labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor(GRID)
        ax.grid(axis="y", color=GRID, lw=0.5, ls="--", alpha=0.7)
        ax.set_xlim(results.index[0], results.index[-1])
        
        in_crash = False
        for dt, val in crash_labels.items():
            if val == 1 and not in_crash:
                cs = dt; in_crash = True
            elif val == 0 and in_crash:
                ax.axvspan(cs, dt, alpha=0.10, color=SHADE, zorder=0)
                in_crash = False
        if in_crash:
            ax.axvspan(cs, crash_labels.index[-1], alpha=0.10,
                       color=SHADE, zorder=0)

    for dt_str in CRISIS_EVENTS:
        dt = pd.Timestamp(dt_str)
        if results.index[0] <= dt <= results.index[-1]:
            for ax in axes:
                ax.axvline(dt, color=EVT_C, lw=0.6, ls=":", alpha=0.7)

    # Panel 0 — Nifty 50 index
    ax = axes[0]
    ax.plot(idx_a.index, idx_a.values, color=SPX_C, lw=1.4, alpha=0.9)
    ax.fill_between(idx_a.index, idx_a.values, idx_a.min(),
                    alpha=0.10, color=SPX_C)
    ax.set_ylabel("Index Level", color=TEXT, fontsize=9)
    ax.set_title("Nifty 50 Index", color=SUB, fontsize=8.5, loc="left", pad=3)

    # Panel 1 — PMFG mixing time
    ax = axes[1]
    tau = results["mixing_time_pmfg"].clip(
        upper=results["mixing_time_pmfg"].quantile(0.995))
    ax.plot(tau.index, tau.values, color=TAU_C, lw=1.3, alpha=0.9,
            label="τ_PMFG (classical)")
    ma = tau.rolling(5).mean()
    ax.plot(ma.index, ma.values, color=MA_C, lw=0.7, alpha=0.5, ls="--",
            label="5-window MA")
    ax.set_ylabel("Mixing Time τ", color=TEXT, fontsize=9)
    ax.set_title("PMFG Mixing Time τ  [↓ = crash signal]",
                 color=SUB, fontsize=8.5, loc="left", pad=3)
    ax.legend(loc="upper right", facecolor=PANEL, edgecolor=GRID,
              labelcolor=TEXT, fontsize=7.5)

    # Panel 2 — Spectral gap
    ax = axes[2]
    gap = results["spectral_gap_pmfg"]
    ax.plot(gap.index, gap.values, color=GAP_C, lw=1.3, alpha=0.9,
            label="Δ_PMFG")
    ax.set_ylabel("Spectral Gap Δ", color=TEXT, fontsize=9)
    ax.set_title("PMFG Spectral Gap Δ = 1-|λ₂(P)|  [↑ = crash]",
                 color=SUB, fontsize=8.5, loc="left", pad=3)
    ax.legend(loc="upper right", facecolor=PANEL, edgecolor=GRID,
              labelcolor=TEXT, fontsize=7.5)

    # Panel 3 — τ_C reference
    ax = axes[3]
    tc = results["tau_C"].clip(upper=results["tau_C"].quantile(0.995))
    ax.plot(tc.index, tc.values, color=REF_C, lw=1.3, alpha=0.9,
            label="τ_C (correlation)")
    ax.set_ylabel("τ_C (ref)", color=TEXT, fontsize=9)
    ax.set_title("Correlation Mixing Time τ_C  [↑ = crash]",
                 color=SUB, fontsize=8.5, loc="left", pad=3)
    ax.legend(loc="upper right", facecolor=PANEL, edgecolor=GRID,
              labelcolor=TEXT, fontsize=7.5)

    # Panel 4 — PMFG computation time
    ax = axes[4]
    tp = results["pmfg_time_s"]
    ax.bar(tp.index, tp.values, width=15, color=TIME_C, alpha=0.7)
    ax.set_ylabel("PMFG Time (s)", color=TEXT, fontsize=9)
    ax.set_title(f"PMFG Time/Window  [avg={tp.mean():.1f}s, "
                 f"total={tp.sum():.0f}s]",
                 color=SUB, fontsize=8.5, loc="left", pad=3)

    for i, ax in enumerate(axes):
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right",
                 color=SUB, fontsize=7.5)
        if i < 4:
            ax.set_xticklabels([])

    sidebar = (
        "  ┌─────────────────────────────┐\n"
        "  │   CLASSICAL WALKER          │\n"
        "  ├─────────────────────────────┤\n"
        f"  │   Assets (N):       {N:<8d} │\n"
        f"  │   Window (T):       {CFG['T_WINDOW']:<8d} │\n"
        f"  │   Step:             {CFG['STEP']:<8d} │\n"
        f"  │   Windows:          {len(results):<8d} │\n"
        "  ├─────────────────────────────┤\n"
        "  │   BENCHMARKS                │\n"
        "  ├─────────────────────────────┤\n"
        f"  │   Precision:  {bench.get('precision',0):.3f}         │\n"
        f"  │   Recall:     {bench.get('recall',0):.3f}         │\n"
        f"  │   F1 Score:   {bench.get('f1',0):.3f}         │\n"
        f"  │   AUC-ROC:    {bench.get('auc_roc',0):.3f}         │\n"
        f"  │   Lead Time:  {bench.get('lead_time_days',0):.0f}d           │\n"
        "  ├─────────────────────────────┤\n"
        "  │   TIMING                    │\n"
        "  ├─────────────────────────────┤\n"
        f"  │   Avg PMFG:   {tp.mean():.1f}s          │\n"
        f"  │   Total PMFG: {tp.sum():.0f}s         │\n"
        "  └─────────────────────────────┘"
    )
    fig.text(0.78, 0.50, sidebar, fontsize=7.5, color=TEXT,
             fontfamily="monospace", va="center", ha="left",
             bbox=dict(boxstyle="round,pad=0.5", fc=PANEL, ec=GRID, alpha=0.95))

    crisis_patch = mpatches.Patch(color=SHADE, alpha=0.35,
                                  label="Crash Periods (>15% drawdown)")
    fig.legend(handles=[crisis_patch], loc="lower center",
               bbox_to_anchor=(0.42, 0.002), facecolor=PANEL, edgecolor=GRID,
               labelcolor=TEXT, fontsize=8)

    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=BG, edgecolor="none")
    plt.close()
    print(f"[Plot] Saved → {output_path}")