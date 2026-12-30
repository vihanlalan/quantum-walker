"""
Experiment 03 — Optimal Model Final Run

Runs the final optimal configuration (K* steps and best threshold) to
produce the main results row for the paper's comparison table.
"""

import os
import sys
import pandas as pd

_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import subprocess

def main():
    print("Starting optimal model run...")
    run_script = os.path.join(PROJECT_ROOT, "experiments", "legacy", "run_experiment.py")
    subprocess.run([sys.executable, run_script, "--single", "--config", "optimal"], check=True)

if __name__ == "__main__":
    main()
