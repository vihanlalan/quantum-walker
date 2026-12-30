"""
Experiment 02 — Threshold Calibration

Compares multiple threshold methods on the optimal configuration (or
train_steps_75) to find the best balance of Precision and Recall.
"""

import os
import sys
import pandas as pd

_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.legacy.run_experiment import run_ablation

def main():
    ablation_name = "ablation_threshold"
    print(f"Starting {ablation_name}...")
    run_ablation(ablation_name)

if __name__ == "__main__":
    main()
