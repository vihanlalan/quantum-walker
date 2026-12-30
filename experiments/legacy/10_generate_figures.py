"""
Experiment 10 — Generate All Phase 5 Figures and Statistical Tests

Master runner for Phase 5. Loads pre-computed CSVs and produces:

  outputs/figures/
    fig02_tau_q_timeseries.png
    fig03_per_crisis_zoomin.png
    fig04_ablation_train_steps.png
    fig05_ablation_heatmap.png
    fig06_roc_pr_curves.png
    fig07_ensemble_comparison.png
    fig08_window_size.png
    fig09_universe_size.png

  outputs/stats/
    h1_phase_transition_test.txt
    h2_lead_time_analysis.txt
    h3_training_optimum.txt
    h4_architectural_prior.txt
    h5_complementarity.txt
    bootstrap_ci.csv
    bootstrap_ci.txt

Expected runtime: ~90 seconds (dominated by permutation test and bootstrap).
"""

import os
import sys
import time

_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Visualization modules
from src.visualization.crisis_plots         import plot_tau_q_timeseries, plot_per_crisis_zoomin
from src.visualization.ablation_plots       import (plot_train_steps_ablation, plot_ablation_heatmap,
                                                    plot_window_size, plot_universe_size)
from src.visualization.model_comparison_plots import plot_roc_curves, plot_ensemble_comparison

# Stats module
from src.stats.tests import run_all_tests


def main():
    t0 = time.time()

    fig_dir  = os.path.join(PROJECT_ROOT, "outputs", "figures")
    stat_dir = os.path.join(PROJECT_ROOT, "outputs", "stats")
    os.makedirs(fig_dir,  exist_ok=True)
    os.makedirs(stat_dir, exist_ok=True)

    sep = "=" * 60

    # ── FIGURES ──────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  Phase 5 — Generating Paper Figures")
    print(sep)

    figures = [
        ("Fig 02 — tau_q Timeseries",          lambda: plot_tau_q_timeseries(
            os.path.join(fig_dir, "fig02_tau_q_timeseries.png"))),
        ("Fig 03 — Per-Crisis Zoom-In",        lambda: plot_per_crisis_zoomin(
            os.path.join(fig_dir, "fig03_per_crisis_zoomin.png"))),
        ("Fig 04 — Training Steps Ablation",   lambda: plot_train_steps_ablation(
            os.path.join(fig_dir, "fig04_ablation_train_steps.png"))),
        ("Fig 05 — Ablation Heatmap",          lambda: plot_ablation_heatmap(
            os.path.join(fig_dir, "fig05_ablation_heatmap.png"))),
        ("Fig 06 — ROC & PR Curves",           lambda: plot_roc_curves(
            os.path.join(fig_dir, "fig06_roc_pr_curves.png"))),
        ("Fig 07 — Ensemble Comparison",       lambda: plot_ensemble_comparison(
            os.path.join(fig_dir, "fig07_ensemble_comparison.png"))),
        ("Fig 08 — Window Size Sensitivity",   lambda: plot_window_size(
            os.path.join(fig_dir, "fig08_window_size.png"))),
        ("Fig 09 — Universe Size Scaling",     lambda: plot_universe_size(
            os.path.join(fig_dir, "fig09_universe_size.png"))),
    ]

    fig_results = {}
    for name, fn in figures:
        print(f"\n[FIG] {name}...")
        try:
            path = fn()
            fig_results[name] = "OK" if path else "SKIPPED"
        except Exception as e:
            fig_results[name] = f"ERROR: {e}"
            import traceback
            traceback.print_exc()

    # ── STATS ─────────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  Phase 5 — Running Statistical Tests")
    print(sep)

    try:
        stat_results = run_all_tests(stat_dir)
        stats_ok = True
    except Exception as e:
        print(f"  ERROR in stats: {e}")
        import traceback
        traceback.print_exc()
        stats_ok = False

    # ── SUMMARY ───────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print(f"\n{sep}")
    print(f"  Phase 5 Complete in {elapsed:.1f}s")
    print(sep)

    print("\n  Figure Status:")
    for name, status in fig_results.items():
        icon = "[OK]" if status == "OK" else "[--]" if status == "SKIPPED" else "[ERR]"
        print(f"    {icon} {name}: {status}")

    print(f"\n  Statistical Tests: {'OK' if stats_ok else 'ERROR'}")
    print(f"\n  Figures saved to : {fig_dir}")
    print(f"  Stats saved to   : {stat_dir}")
    print()


if __name__ == "__main__":
    main()
