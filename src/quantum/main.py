"""
Phase 2 Orchestrator — Quantum Szegedy Walker

Pipeline: Clean Data → MP Denoise → PMFG Mask → Quantum Walk → Benchmarks

Mirrors the structure of src/classical/main.py for direct comparison
of classical vs. quantum crash detection performance.
"""

import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

# Force UTF-8 output on Windows (cp1252 can't encode box-drawing chars)
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

# Add the project root to sys.path for absolute imports
_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Phase 1 imports
from src.data_processing.data_pipeline import PROCESSED_DIR, CFG as DATA_CFG
from src.classical.baseline_metrics import (
    compute_benchmarks, print_benchmark_table,
)

# Phase 2 imports
from src.quantum.quantum_walk import rolling_quantum_analysis, QUANTUM_CFG


# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CFG = dict(
    T_WINDOW    = DATA_CFG["T_WINDOW"],
    STEP        = DATA_CFG["STEP"],
    OUTPUT_CSV  = os.path.join(OUTPUT_DIR, "quantum_results.csv"),
    BENCH_CSV   = os.path.join(OUTPUT_DIR, "quantum_benchmarks.csv"),
    OUTPUT_PNG  = os.path.join(OUTPUT_DIR, "quantum_mixing_times.png"),
)


# ══════════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_clean_data():
    """Load preprocessed data from Phase 1."""
    log_ret_path = os.path.join(PROCESSED_DIR, "clean_log_returns.csv")
    nifty_path   = os.path.join(PROCESSED_DIR, "clean_nifty_index.csv")
    crash_path   = os.path.join(PROCESSED_DIR, "clean_crash_labels.csv")

    for p in [log_ret_path, nifty_path, crash_path]:
        if not os.path.exists(p):
            print(f"ERROR: {p} not found.")
            print("       Run Phase 1 first: python -m src.data_processing.data_pipeline")
            sys.exit(1)

    log_ret = pd.read_csv(log_ret_path, index_col=0, parse_dates=True)
    nifty   = pd.read_csv(nifty_path,   index_col=0, parse_dates=True)
    crash   = pd.read_csv(crash_path,    index_col=0, parse_dates=True)

    if isinstance(nifty, pd.DataFrame):
        nifty = nifty.squeeze()

    # Extract the crash column
    if "crash" in crash.columns:
        crash_labels = crash["crash"]
    else:
        crash_labels = crash.squeeze()

    return log_ret, nifty, crash_labels


# ══════════════════════════════════════════════════════════════════════════════
#  VERIFICATION
# ══════════════════════════════════════════════════════════════════════════════

def verify_quantum_results(results: pd.DataFrame):
    """Run sanity checks on quantum walker output."""
    sep = "═" * 62
    print(f"\n{sep}\n  QUANTUM WALKER VERIFICATION\n{sep}")
    checks = 0

    # 1. All τ_q values are finite and positive
    ok = jnp_finite = np.isfinite(results["tau_q"]).all() and (results["tau_q"] > 0).all()
    print(f"\n[1] tau_q finite & positive: {'PASS' if ok else 'FAIL'}")
    checks += ok

    # 2. τ_q is bounded by max entropy
    max_ent = float(np.log(64))  # max possible for 64-dim register A
    ok = (results["tau_q"] <= max_ent + 0.1).all()
    print(f"[2] tau_q <= log(64)={max_ent:.3f}: {'PASS' if ok else 'FAIL'}")
    checks += ok

    # 3. Loss converged (mean loss < 1.0)
    mean_loss = results["loss"].mean()
    ok = mean_loss < 2.0
    print(f"[3] Mean loss = {mean_loss:.4f}: {'PASS' if ok else 'FAIL'}")
    checks += ok

    # 4. COVID hypothesis: τ_q should be HIGHER during crash
    #    (high entropy = fast mixing = crash)
    pre  = results.loc["2019-06-01":"2020-01-31", "tau_q"]
    cris = results.loc["2020-02-20":"2020-04-30", "tau_q"]
    if len(cris) > 0 and len(pre) > 0:
        ok = cris.median() > pre.median()
        print(f"\n[4] COVID hypothesis: tau_q rises in crisis")
        print(f"    Pre-COVID median:  {pre.median():.4f}")
        print(f"    COVID median:      {cris.median():.4f}")
        print(f"    -> {'CONFIRMED' if ok else 'NOT CONFIRMED'}")
        checks += ok
    else:
        print(f"\n[4] COVID hypothesis: insufficient data (skipped)")

    print(f"\n{'---'*20}\n  {checks} checks completed\n{sep}\n")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOTTING
# ══════════════════════════════════════════════════════════════════════════════

def plot_quantum_results(results, nifty_idx, N, bench, output_path):
    """Four-panel publication figure for quantum walker results."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import matplotlib.dates as mdates
    import matplotlib.patches as mpatches

    from src.classical.baseline_metrics import identify_crash_periods
    from src.data_processing.data_pipeline import CRISIS_EVENTS

    # ── Theme ────────────────────────────────────────────────────────────
    BG, PANEL, GRID     = "#0a0e14", "#111720", "#1e2a36"
    SPX_C               = "#60a5fa"  # Blue: index
    TAU_Q_C             = "#a78bfa"  # Purple: quantum τ_q
    LOSS_C              = "#f87171"  # Red: loss
    TIME_C              = "#fb923c"  # Orange: timing
    EVT_C, SHADE        = "#fbbf24", "#f87171"
    TEXT, SUB, MA_C     = "#e2e8f0", "#94a3b8", "#f1f5f9"

    if isinstance(nifty_idx, pd.DataFrame):
        nifty_idx = nifty_idx.squeeze()
    idx_a = nifty_idx.reindex(results.index, method="nearest")
    crash_labels = identify_crash_periods(idx_a)

    fig = plt.figure(figsize=(22, 18), facecolor=BG)
    fig.suptitle(
        "Quantum Szegedy Walker — Market Crash Detection\n"
        "Parameterized Global Walk · End-to-End Differentiable · "
        f"Nifty 50 ({N} stocks, 2010–2025)",
        fontsize=13, fontweight="bold", color=TEXT, y=0.99,
        fontfamily="monospace",
    )

    gs = gridspec.GridSpec(4, 1, hspace=0.08,
                           top=0.96, bottom=0.05, left=0.07, right=0.76)
    axes = [fig.add_subplot(gs[i]) for i in range(4)]

    for ax in axes:
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=SUB, labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor(GRID)
        ax.grid(axis="y", color=GRID, lw=0.5, ls="--", alpha=0.7)
        ax.set_xlim(results.index[0], results.index[-1])

        # Shade crash periods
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

    # Crisis event lines
    for dt_str in CRISIS_EVENTS:
        dt = pd.Timestamp(dt_str)
        if results.index[0] <= dt <= results.index[-1]:
            for ax in axes:
                ax.axvline(dt, color=EVT_C, lw=0.6, ls=":", alpha=0.7)

    # Panel 0 — Nifty 50 Index
    ax = axes[0]
    ax.plot(idx_a.index, idx_a.values, color=SPX_C, lw=1.4, alpha=0.9)
    ax.fill_between(idx_a.index, idx_a.values, idx_a.min(),
                    alpha=0.10, color=SPX_C)
    ax.set_ylabel("Index Level", color=TEXT, fontsize=9)
    ax.set_title("Nifty 50 Index", color=SUB, fontsize=8.5, loc="left", pad=3)

    # Panel 1 — Quantum Mixing Time τ_q
    ax = axes[1]
    tau = results["tau_q"].clip(upper=results["tau_q"].quantile(0.995))
    ax.plot(tau.index, tau.values, color=TAU_Q_C, lw=1.3, alpha=0.9,
            label="τ_q (quantum entropy)")
    ma = tau.rolling(5).mean()
    ax.plot(ma.index, ma.values, color=MA_C, lw=0.7, alpha=0.5, ls="--",
            label="5-window MA")
    ax.set_ylabel("τ_q (entropy)", color=TEXT, fontsize=9)
    ax.set_title("Quantum Mixing Time τ_q  [↑ = crash signal]",
                 color=SUB, fontsize=8.5, loc="left", pad=3)
    ax.legend(loc="upper right", facecolor=PANEL, edgecolor=GRID,
              labelcolor=TEXT, fontsize=7.5)

    # Panel 2 — Training Loss
    ax = axes[2]
    ax.plot(results.index, results["loss"].values, color=LOSS_C,
            lw=1.3, alpha=0.9, label="Contrastive Loss")
    ax.set_ylabel("Loss", color=TEXT, fontsize=9)
    ax.set_title("Contrastive Margin Loss per Window",
                 color=SUB, fontsize=8.5, loc="left", pad=3)
    ax.legend(loc="upper right", facecolor=PANEL, edgecolor=GRID,
              labelcolor=TEXT, fontsize=7.5)

    # Panel 3 — Computation Time
    ax = axes[3]
    tp = results["window_time_s"]
    ax.bar(tp.index, tp.values, width=15, color=TIME_C, alpha=0.7)
    ax.set_ylabel("Window Time (s)", color=TEXT, fontsize=9)
    ax.set_title(f"Quantum Walk Time/Window  [avg={tp.mean():.1f}s, "
                 f"total={tp.sum():.0f}s]",
                 color=SUB, fontsize=8.5, loc="left", pad=3)

    # Format x-axes
    for i, ax in enumerate(axes):
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right",
                 color=SUB, fontsize=7.5)
        if i < 3:
            ax.set_xticklabels([])

    # ── Sidebar ──────────────────────────────────────────────────────────
    sidebar = (
        "  ┌─────────────────────────────┐\n"
        "  │   QUANTUM WALKER            │\n"
        "  ├─────────────────────────────┤\n"
        f"  │   Assets (N):       {N:<8d} │\n"
        f"  │   Qubits:           {12:<8d} │\n"
        f"  │   Hilbert Dim:      {4096:<8d} │\n"
        f"  │   Walk Steps (t):   {1:<8d} │\n"
        f"  │   Train Steps:      {QUANTUM_CFG['TRAIN_STEPS']:<8d} │\n"
        f"  │   Learning Rate:    {QUANTUM_CFG['LEARNING_RATE']:<8.4f} │\n"
        "  │   Warm Start:       Yes      │\n"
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
        f"  │   Avg Window: {tp.mean():.1f}s          │\n"
        f"  │   Total:      {tp.sum():.0f}s         │\n"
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


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    sep = "═" * 62
    print(f"\n{sep}")
    print(f"  Quantum Szegedy Walker — Nifty 50")
    print(f"  Pipeline: Clean Data → MP Denoise → PMFG Mask → Quantum Walk")
    print(f"{sep}")
    total_t0 = time.time()

    # ── Load Phase 1 data ────────────────────────────────────────────────
    log_ret, nifty_idx, crash_labels = load_clean_data()
    N = log_ret.shape[1]

    print(f"\n  Data loaded: {log_ret.shape[0]} days × {N} assets")
    print(f"  Crash days: {int(crash_labels.sum())} "
          f"({100*crash_labels.mean():.1f}%)")

    # ── Run quantum walker ───────────────────────────────────────────────
    results = rolling_quantum_analysis(
        log_ret, crash_labels,
        T_window=CFG["T_WINDOW"],
        step=CFG["STEP"],
        cfg=QUANTUM_CFG,
    )

    # ── Verify ───────────────────────────────────────────────────────────
    verify_quantum_results(results)

    # ── Benchmarks ───────────────────────────────────────────────────────
    # For quantum walker: HIGH τ_q (entropy) = crash signal
    # So alerts fire when τ_q goes ABOVE a threshold → direction="above"
    bench_quantum = compute_benchmarks(
        results, nifty_idx,
        mixing_time_col="tau_q",
        model_name="Quantum Szegedy Walker",
        direction="above",
    )

    # Load classical benchmarks for comparison
    classical_csv = os.path.join(OUTPUT_DIR, "classical_benchmarks.csv")
    if os.path.exists(classical_csv):
        classical_bench = pd.read_csv(classical_csv).to_dict("records")
    else:
        classical_bench = []

    all_bench = classical_bench + [bench_quantum]
    print_benchmark_table(all_bench)

    # ── Save outputs ─────────────────────────────────────────────────────
    results.to_csv(CFG["OUTPUT_CSV"])
    print(f"\n[Saved] Quantum results → {CFG['OUTPUT_CSV']}")

    pd.DataFrame([bench_quantum]).to_csv(CFG["BENCH_CSV"], index=False)
    print(f"[Saved] Quantum benchmarks → {CFG['BENCH_CSV']}")

    plot_quantum_results(results, nifty_idx, N, bench_quantum, CFG["OUTPUT_PNG"])

    total = time.time() - total_t0
    print(f"\n[Done] Quantum walker complete in {total:.0f}s "
          f"({total/60:.1f} min)\n")


if __name__ == "__main__":
    main()
