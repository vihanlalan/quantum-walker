"""
Experiment 01 — Training Budget Ablation

Runs the `ablation_train_steps` configuration, varying K (gradient steps)
from 5 to 500. This is the primary experiment for the paper to prove
that K* = 75 is the optimal training budget.

Also computes Cohen's d for each variant to measure class separation.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.legacy.run_experiment import run_ablation
from src.quantum.training_logger import TrainingLogger

def compute_cohens_d(tau_series: pd.Series, labels: pd.Series) -> float:
    """Compute Cohen's d effect size for tau_q between crash and normal."""
    # Align
    df = pd.concat([tau_series, labels], axis=1).dropna()
    df.columns = ["tau", "label"]
    
    crash = df[df["label"] == 1]["tau"]
    normal = df[df["label"] == 0]["tau"]
    
    if len(crash) < 2 or len(normal) < 2:
        return np.nan
        
    n1, n2 = len(crash), len(normal)
    var1, var2 = crash.var(ddof=1), normal.var(ddof=1)
    
    # Pooled standard deviation
    s_pooled = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    # We expect tau_q to be HIGHER in crashes
    return (crash.mean() - normal.mean()) / s_pooled

def main():
    ablation_name = "ablation_train_steps"
    print(f"Starting {ablation_name}...")
    
    # Run the ablation (this might take 20-30 minutes)
    run_ablation(ablation_name)
    
    # Post-process: Compute Cohen's d and average drift
    out_dir = os.path.join(PROJECT_ROOT, "outputs", "experiments", ablation_name)
    summary_path = os.path.join(out_dir, "summary.csv")
    
    if not os.path.exists(summary_path):
        print("Run failed, no summary.csv found.")
        return
        
    summary = pd.read_csv(summary_path)
    
    # Add new columns
    cohens_d_list = []
    mean_drift_list = []
    
    # We need crash labels
    spx_path = os.path.join(PROJECT_ROOT, "data", "processed", "clean_nifty_index.csv")
    spx = pd.read_csv(spx_path, index_col=0, parse_dates=True).squeeze()
    from src.classical.baseline_metrics import identify_crash_periods
    labels = identify_crash_periods(spx)
    
    for idx, row in summary.iterrows():
        model_name = row["model"]
        variant = model_name.split("__")[-1]  # e.g. "train_steps_50"
        
        # Load results
        res_path = os.path.join(out_dir, f"results_{variant}.csv")
        if os.path.exists(res_path):
            res = pd.read_csv(res_path, index_col=0, parse_dates=True)
            d = compute_cohens_d(res["tau_q"], labels)
            cohens_d_list.append(d)
        else:
            cohens_d_list.append(np.nan)
            
        # Load logger to get average drift
        try:
            win_log = TrainingLogger.load_windows(model_name)
            mean_drift = win_log["theta_drift"].mean()
            mean_drift_list.append(mean_drift)
        except Exception:
            mean_drift_list.append(np.nan)
            
    summary["cohens_d"] = cohens_d_list
    summary["mean_theta_drift"] = mean_drift_list
    
    # Save enriched summary
    summary.to_csv(summary_path, index=False)
    
    print("\n--- Final Enriched Summary ---")
    print(summary[["model", "f1", "cohens_d", "mean_theta_drift"]])

if __name__ == "__main__":
    main()
