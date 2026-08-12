"""
Phase 1 vs Phase 2 — Benchmark Comparison

Generates a publication-quality dark-themed comparison figure that puts
the classical random walker and quantum Szegedy walker head-to-head:

  Panel 0 — Nifty 50 index with crash shading
  Panel 1 — τ_classical vs τ_q on the same axis
  Panel 2 — Side-by-side benchmark bar charts (Precision, Recall, F1, AUC)
  Panel 3 — Rolling τ advantage (quantum - classical, normalised)

Outputs:
  outputs/comparison.png         — main publication figure
  outputs/comparison_table.csv   — numeric benchmark table
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

OUTPUT_DIR    = os.path.join(PROJECT_ROOT, "outputs")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

# ============================================================================
#  LOAD DATA
# ============================================================================

def load_results():
    q_res  = pd.read_csv(os.path.join(OUTPUT_DIR, "quantum_results.csv"),
                         index_col=0, parse_dates=True)
    q_ben  = pd.read_csv(os.path.join(OUTPUT_DIR, "quantum_benchmarks.csv"))

    c_res_path = os.path.join(OUTPUT_DIR, "classical_results.csv")
    c_ben_path = os.path.join(OUTPUT_DIR, "classical_benchmarks.csv")

    if not os.path.exists(c_res_path) or not os.path.exists(c_ben_path):
        print("ERROR: Classical results not found.")
        print("       Run: python -m src.classical.main")
        sys.exit(1)

    c_res = pd.read_csv(c_res_path, index_col=0, parse_dates=True)
    c_ben = pd.read_csv(c_ben_path)

    nifty = pd.read_csv(os.path.join(PROCESSED_DIR, "clean_nifty_index.csv"),
                        index_col=0, parse_dates=True).squeeze()

    return q_res, q_ben, c_res, c_ben, nifty


def load_crash_labels(nifty_idx, common_index):
    """Reconstruct crash shading from Nifty drawdowns."""
    nifty_a = nifty_idx.reindex(common_index, method="nearest")
    rolling_max = nifty_a.rolling(252, min_periods=1).max()
    drawdown = (nifty_a - rolling_max) / rolling_max
    return (drawdown < -0.15).astype(int)


# ============================================================================
#  BENCHMARK TABLE
# ============================================================================

def print_comparison_table(q_ben, c_ben):
    metrics = ["precision", "recall", "f1", "auc_roc", "lead_time_days"]
    labels  = ["Precision", "Recall", "F1", "AUC-ROC", "Lead (days)"]

    sep = "-" * 72
    print(f"\n{sep}")
    print(f"  {'Metric':<18}  {'Classical':>14}  {'Quantum':>14}  {'Delta':>10}")
    print(sep)

    q_row = q_ben.iloc[0] if isinstance(q_ben, pd.DataFrame) else q_ben
    c_row = c_ben.iloc[0] if isinstance(c_ben, pd.DataFrame) else c_ben

    for m, lbl in zip(metrics, labels):
        qv = float(q_row.get(m, 0))
        cv = float(c_row.get(m, 0))
        delta = qv - cv
        sign  = "+" if delta >= 0 else ""
        print(f"  {lbl:<18}  {cv:>14.3f}  {qv:>14.3f}  {sign}{delta:>9.3f}")
    print(sep)

    # Save
    rows = []
    for m, lbl in zip(metrics, labels):
        qv = float(q_row.get(m, 0))
        cv = float(c_row.get(m, 0))
        rows.append({"Metric": lbl, "Classical": cv, "Quantum": qv,
                     "Delta": qv - cv, "Delta_pct": (qv - cv) / (cv + 1e-9) * 100})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUTPUT_DIR, "comparison_table.csv"), index=False)
    print(f"\n[Saved] Comparison table -> outputs/comparison_table.csv")
    return table


# ============================================================================
#  PLOT
# ============================================================================

def plot_comparison(q_res, q_ben, c_res, c_ben, nifty, table):
    # ── Theme ────────────────────────────────────────────────────────────
    BG     = "#0a0e14"
    PANEL  = "#111720"
    GRID   = "#1e2a36"
    SHADE  = "#f87171"
    EVT_C  = "#fbbf24"
    TEXT   = "#e2e8f0"
    SUB    = "#94a3b8"
    NIFTY_C= "#60a5fa"
    CLAS_C = "#34d399"   # Green: classical
    QUANT_C= "#a78bfa"   # Purple: quantum
    DELTA_C= "#fb923c"   # Orange: delta

    # ── Align time series ────────────────────────────────────────────────
    common = q_res.index.intersection(c_res.index)
    q_tau  = q_res.loc[common, "tau_q"]
    # Classical uses tau_C (mixing_time_pmfg is the raw spectral value)
    c_tau  = c_res.loc[common, "tau_C"] if "tau_C" in c_res.columns \
             else c_res.loc[common, "mixing_time_pmfg"]

    # Normalise each to [0,1] for overlay
    def norm01(s):
        lo, hi = s.min(), s.max()
        return (s - lo) / (hi - lo + 1e-9)

    q_n = norm01(q_tau)
    c_n = norm01(c_tau)
    delta_n = q_n - c_n

    # Crash shading
    crash = load_crash_labels(nifty, common)

    # ── Figure ───────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(22, 20), facecolor=BG)
    fig.suptitle(
        "Classical vs Quantum Szegedy Walker — Head-to-Head Comparison\n"
        "Nifty 50 · 2010–2025 · Topological Phase Transition Framework",
        fontsize=14, fontweight="bold", color=TEXT, y=0.995,
        fontfamily="monospace",
    )

    gs = gridspec.GridSpec(4, 2, hspace=0.10, wspace=0.28,
                           top=0.97, bottom=0.05, left=0.06, right=0.97,
                           height_ratios=[1.2, 1.5, 1.5, 1.0])

    ax_nifty  = fig.add_subplot(gs[0, :])   # full-width Nifty
    ax_tau    = fig.add_subplot(gs[1, :])   # full-width τ overlay
    ax_bar    = fig.add_subplot(gs[2, 0])   # benchmark bars
    ax_bar2   = fig.add_subplot(gs[2, 1])   # lead time / alerts
    ax_delta  = fig.add_subplot(gs[3, :])   # rolling delta

    all_axes = [ax_nifty, ax_tau, ax_bar, ax_bar2, ax_delta]

    def style_ax(ax, xlim=None):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=SUB, labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor(GRID)
        ax.grid(axis="y", color=GRID, lw=0.5, ls="--", alpha=0.7)
        if xlim:
            ax.set_xlim(*xlim)

    xlim = (common[0], common[-1])
    for ax in [ax_nifty, ax_tau, ax_delta]:
        style_ax(ax, xlim)

    style_ax(ax_bar)
    style_ax(ax_bar2)

    def shade_crashes(ax):
        in_crash, cs = False, None
        for dt, val in crash.items():
            if val == 1 and not in_crash:
                cs = dt; in_crash = True
            elif val == 0 and in_crash:
                ax.axvspan(cs, dt, alpha=0.12, color=SHADE, zorder=0)
                in_crash = False
        if in_crash and cs:
            ax.axvspan(cs, crash.index[-1], alpha=0.12, color=SHADE, zorder=0)

    # ── Panel 0: Nifty 50 ─────────────────────────────────────────────
    nifty_a = nifty.reindex(common, method="nearest")
    ax_nifty.plot(nifty_a.index, nifty_a.values, color=NIFTY_C, lw=1.5)
    ax_nifty.fill_between(nifty_a.index, nifty_a.values,
                          nifty_a.min(), alpha=0.08, color=NIFTY_C)
    shade_crashes(ax_nifty)
    ax_nifty.set_ylabel("Nifty 50", color=TEXT, fontsize=9)
    ax_nifty.set_title("Nifty 50 Index  [red shading = crash periods >15% drawdown]",
                        color=SUB, fontsize=8.5, loc="left", pad=3)
    ax_nifty.set_xticklabels([])

    # ── Panel 1: τ overlay ────────────────────────────────────────────
    ax_tau.plot(c_n.index, c_n.values, color=CLAS_C, lw=1.3, alpha=0.85,
                label="Classical τ (normalised)")
    ax_tau.plot(q_n.index, q_n.values, color=QUANT_C, lw=1.3, alpha=0.85,
                label="Quantum τ_q (normalised)")
    shade_crashes(ax_tau)
    ax_tau.set_ylabel("Mixing Time (norm.)", color=TEXT, fontsize=9)
    ax_tau.set_title("Classical vs Quantum Mixing Time  [both normalised 0-1 for overlay]",
                      color=SUB, fontsize=8.5, loc="left", pad=3)
    ax_tau.legend(loc="upper left", facecolor=PANEL, edgecolor=GRID,
                  labelcolor=TEXT, fontsize=8)
    ax_tau.set_xticklabels([])

    # ── Panel 2a: Benchmark bars ──────────────────────────────────────
    metrics_plot = ["Precision", "Recall", "F1", "AUC-ROC"]
    q_vals = [table.loc[table.Metric == m, "Quantum"].values[0]  for m in metrics_plot]
    c_vals = [table.loc[table.Metric == m, "Classical"].values[0] for m in metrics_plot]

    x = np.arange(len(metrics_plot))
    w = 0.35
    bars_c = ax_bar.bar(x - w/2, c_vals, w, color=CLAS_C,  alpha=0.85, label="Classical")
    bars_q = ax_bar.bar(x + w/2, q_vals, w, color=QUANT_C, alpha=0.85, label="Quantum")

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(metrics_plot, color=TEXT, fontsize=9)
    ax_bar.set_ylabel("Score", color=TEXT, fontsize=9)
    ax_bar.set_ylim(0, 1.15)
    ax_bar.set_title("Benchmark Metrics — Classical vs Quantum",
                      color=SUB, fontsize=8.5, loc="left", pad=3)
    ax_bar.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8)

    # Annotate bars
    for bar in list(bars_c) + list(bars_q):
        h = bar.get_height()
        ax_bar.text(bar.get_x() + bar.get_width()/2, h + 0.02,
                    f"{h:.2f}", ha="center", va="bottom",
                    color=TEXT, fontsize=7.5, fontweight="bold")

    # ── Panel 2b: Lead time & alerts ─────────────────────────────────
    q_row = q_ben.iloc[0]
    c_row = c_ben.iloc[0]

    categories  = ["Lead Time\n(days)", "Alerts\nFired", "Crashes\nCaught"]

    def get_val(row, *keys):
        for k in keys:
            try:
                v = row.get(k, None)
                if v is not None and str(v) not in ("nan", ""):
                    return float(v)
            except Exception:
                pass
        return 0.0

    q_special = [get_val(q_row, "lead_time_days"),
                 get_val(q_row, "n_alerts", "Alerts", "alerts"),
                 get_val(q_row, "n_crashes_caught", "Crashes", "crashes_caught")]
    c_special = [get_val(c_row, "lead_time_days"),
                 get_val(c_row, "n_alerts", "Alerts", "alerts"),
                 get_val(c_row, "n_crashes_caught", "Crashes", "crashes_caught")]

    x2 = np.arange(len(categories))
    ax_bar2.bar(x2 - w/2, c_special, w, color=CLAS_C,  alpha=0.85, label="Classical")
    ax_bar2.bar(x2 + w/2, q_special, w, color=QUANT_C, alpha=0.85, label="Quantum")
    ax_bar2.set_xticks(x2)
    ax_bar2.set_xticklabels(categories, color=TEXT, fontsize=9)
    ax_bar2.set_ylabel("Value", color=TEXT, fontsize=9)
    ax_bar2.set_title("Lead Time, Alert Volume & Coverage",
                       color=SUB, fontsize=8.5, loc="left", pad=3)
    ax_bar2.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8)

    for ax2b in [ax_bar2]:
        for p in ax2b.patches:
            h = p.get_height()
            ax2b.text(p.get_x() + p.get_width()/2, h + 0.5,
                      f"{h:.0f}", ha="center", va="bottom",
                      color=TEXT, fontsize=7.5, fontweight="bold")

    # ── Panel 3: Rolling delta ────────────────────────────────────────
    ax_delta.fill_between(delta_n.index, delta_n.values, 0,
                          where=delta_n.values >= 0,
                          color=QUANT_C, alpha=0.55, label="Quantum ahead")
    ax_delta.fill_between(delta_n.index, delta_n.values, 0,
                          where=delta_n.values < 0,
                          color=CLAS_C,  alpha=0.55, label="Classical ahead")
    ax_delta.axhline(0, color=SUB, lw=0.8, ls="--")
    ax_delta.plot(delta_n.index, delta_n.rolling(5).mean().values,
                  color=DELTA_C, lw=1.0, alpha=0.8, label="5-window MA")
    shade_crashes(ax_delta)
    ax_delta.set_ylabel("Delta (Q - C)", color=TEXT, fontsize=9)
    ax_delta.set_title("Rolling Signal Advantage (Quantum - Classical, normalised)",
                        color=SUB, fontsize=8.5, loc="left", pad=3)
    ax_delta.legend(loc="upper left", facecolor=PANEL, edgecolor=GRID,
                    labelcolor=TEXT, fontsize=8)

    # ── X-axis formatting ─────────────────────────────────────────────
    for ax in [ax_nifty, ax_tau, ax_delta]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        plt.setp(ax.xaxis.get_majorticklabels(),
                 rotation=30, ha="right", color=SUB, fontsize=7.5)

    for ax in [ax_nifty, ax_tau]:
        ax.set_xticklabels([])

    # ── Legend patch ──────────────────────────────────────────────────
    crash_patch = mpatches.Patch(color=SHADE, alpha=0.4,
                                  label="Crash Periods (>15% drawdown)")
    fig.legend(handles=[crash_patch], loc="lower center",
               bbox_to_anchor=(0.5, 0.001), facecolor=PANEL,
               edgecolor=GRID, labelcolor=TEXT, fontsize=8.5)

    out = os.path.join(OUTPUT_DIR, "comparison.png")
    plt.savefig(out, dpi=150, bbox_inches="tight",
                facecolor=BG, edgecolor="none")
    plt.close()
    print(f"[Saved] Comparison figure -> outputs/comparison.png")


# ============================================================================
#  MAIN
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 62)
    print("  Phase 1 vs Phase 2 — Benchmark Comparison")
    print("=" * 62)

    q_res, q_ben, c_res, c_ben, nifty = load_results()

    print(f"\n  Quantum results:   {len(q_res)} windows")
    print(f"  Classical results: {len(c_res)} windows")
    print(f"  Overlap:           {len(q_res.index.intersection(c_res.index))} windows\n")

    table = print_comparison_table(q_ben, c_ben)
    plot_comparison(q_res, q_ben, c_res, c_ben, nifty, table)

    print("\n  Done.\n")
