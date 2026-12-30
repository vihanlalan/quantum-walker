"""
Experiment 06 — Walk Depth Ablation (t = 1, 2, 3, 5)

Tests the effect of applying the Szegedy walk operator multiple times
per circuit. The hypothesis (from Section 4.3 of the research plan):
  - t=1 is optimal
  - t>=3 shows vanishing gradients (barren plateau)
  - This validates the single-step architectural decision for NISQ hardware

This experiment uses the modified quantum engine which supports t>1 via
jax.lax.fori_loop, keeping the walk JIT-compiled and differentiable.

Expected output:
  outputs/experiments/ablation_walk_depth/summary.csv
"""

import os
import sys

_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.legacy.run_experiment import run_ablation


def main():
    ablation_name = "ablation_walk_depth"
    print(f"=" * 60)
    print(f"  Experiment 06 — Walk Depth Ablation")
    print(f"  Vary: walk_steps in {{1, 2, 3, 5}}")
    print(f"  Fix:  train_steps=5, lr=0.005")
    print(f"  Hypothesis: t=1 optimal; t>=3 shows barren plateaus")
    print(f"=" * 60)
    run_ablation(ablation_name)


if __name__ == "__main__":
    main()
