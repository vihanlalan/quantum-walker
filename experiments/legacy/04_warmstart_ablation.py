"""
Experiment 04 — Warm-Start vs Cold-Start Ablation

Compares carrying Theta across windows vs re-initializing randomly.
Proves that Theta encodes persistent market memory.
"""

import os
import sys

_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.legacy.run_experiment import run_ablation

def main():
    ablation_name = "ablation_warmstart"
    print(f"Starting {ablation_name}...")
    run_ablation(ablation_name)

if __name__ == "__main__":
    main()
