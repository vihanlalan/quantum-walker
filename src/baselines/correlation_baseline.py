"""
Baseline: Mean Pairwise Correlation (τ_corr)

The most standard practitioner metric for systemic risk.
Computes the mean absolute pairwise correlation across the rolling window.
When correlation spikes, the market is synchronizing (crash precondition).
"""

import os
import sys
import numpy as np
import pandas as pd

_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))

from src.data_processing.rmt_filter import empirical_correlation
from src.classical.baseline_metrics import compute_benchmarks

def run_correlation_baseline(
    log_ret: pd.DataFrame,
    spx: pd.Series,
    T_window: int = 252,
    step: int = 21
) -> dict:
    """
    Run the correlation baseline across rolling windows.
    """
    T_total, N = log_ret.shape
    dates = log_ret.index
    ret_arr = log_ret.values.astype(np.float64)

    n_windows = (T_total - T_window) // step + 1
    
    records = []
    
    print("Running Correlation Baseline...")
    
    for i, t_end in enumerate(range(T_window, T_total, step)):
        t_start = t_end - T_window
        R = ret_arr[t_start:t_end]
        date_end = dates[t_end - 1]
        
        # Compute empirical correlation
        C_emp = empirical_correlation(R)
        
        # Mean absolute pairwise correlation (off-diagonal)
        # We take the upper triangle to avoid double counting and diagonal
        upper_tri = np.triu(C_emp, k=1)
        mean_corr = np.mean(np.abs(upper_tri[upper_tri != 0]))
        
        records.append({
            "date": date_end,
            "tau_corr": mean_corr
        })

    df = pd.DataFrame(records).set_index("date")
    
    # Benchmarks (direction="above" because higher correlation = crash)
    bench = compute_benchmarks(
        df,
        spx,
        mixing_time_col="tau_corr",
        model_name="Mean Correlation",
        direction="above",
        threshold_method="percentile_85"
    )
    
    return bench

if __name__ == "__main__":
    data_path = os.path.join(PROJECT_ROOT, "data", "processed", "clean_log_returns.csv")
    spx_path = os.path.join(PROJECT_ROOT, "data", "processed", "clean_nifty_index.csv")
    
    log_ret = pd.read_csv(data_path, index_col=0, parse_dates=True)
    spx = pd.read_csv(spx_path, index_col=0, parse_dates=True).squeeze()
    
    bench = run_correlation_baseline(log_ret, spx)
    print("\nCorrelation Baseline Results:")
    print(pd.DataFrame([bench]).T)
