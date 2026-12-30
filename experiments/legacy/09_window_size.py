"""
Experiment 09 — Window Size Sensitivity (T_window = 126, 189, 252, 378)

Tests how the rolling window length (and consequently the MP denoising
quality ratio Q = T/N) affects the downstream quantum mixing time signal.

Window sizes:
  T=126 → Q=2.68 — barely above MP validity threshold (Q > 1)
  T=189 → Q=4.02 — moderate denoising quality
  T=252 → Q=5.36 — our current standard (1 year)
  T=378 → Q=8.04 — strong denoising, but slower regime adaptation

Expected output:
  outputs/experiments/ablation_window_size/summary.csv
"""

import os
import sys

_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.legacy.run_experiment import run_ablation


def main():
    ablation_name = "ablation_window_size"
    print("=" * 60)
    print("  Experiment 09 — Window Size Sensitivity")
    print("  Vary: T_window in {126, 189, 252, 378}")
    print("  Fix:  train_steps=5, lr=0.005")
    print("  Measures: Q = T/N ratio vs. signal quality (F1, Cohen's d)")
    print("=" * 60)
    run_ablation(ablation_name)


if __name__ == "__main__":
    main()
