"""
classical — Phase 1 Classical Random Walker

Modules:
    main               Orchestrator: loads clean data, runs rolling spectral
                       analysis, benchmarks, and saves plots/CSVs.
    baseline_metrics   Precision/Recall/F1/AUC-ROC computation + benchmark
                       table formatting for any mixing-time signal.
    visuals            Four-panel dark-themed publication figure for classical
                       mixing times (tau_C) vs Nifty 50 index.
"""

from src.classical.baseline_metrics import compute_benchmarks, print_benchmark_table
