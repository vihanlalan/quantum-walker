"""
Experiment 05 — Architecture Prior Test

Runs the quantum walker with ZERO gradient updates (train_steps = 0)
and re-initializes Theta randomly for each window (warm_start = False).

Hypothesis: If AUC-ROC > 0.5 with random weights, it proves the Szegedy
walk architecture itself encodes useful market structure priors.
"""

import os
import sys
import subprocess

_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def main():
    print("Starting Architecture Prior Test (Untrained Quantum Walker)...")
    run_script = os.path.join(PROJECT_ROOT, "experiments", "legacy", "run_experiment.py")
    subprocess.run([sys.executable, run_script, "--single", "--config", "architecture_prior"], check=True)

if __name__ == "__main__":
    main()
