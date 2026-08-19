"""
Baseline: India VIX

Uses the ^INDIAVIX index from Yahoo Finance.
VIX is known as the "fear gauge". It is generally a concurrent indicator
(spikes during the crash) rather than a leading indicator. This baseline
validates our claim that the quantum walker provides an early warning
advantage.
"""

import os
import sys
import numpy as np
import pandas as pd
import yfinance as yf

_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)

from src.classical.baseline_metrics import compute_benchmarks

def run_vix_baseline(spx: pd.Series) -> dict:
    """
    Downloads ^INDIAVIX and evaluates it against our crash labels.
    """
    print("Downloading ^INDIAVIX from Yahoo Finance...")
    vix = yf.download("^INDIAVIX", start=spx.index[0], end=spx.index[-1], progress=False)
    
    if vix.empty:
        print("Warning: Could not download ^INDIAVIX. Returning empty benchmark.")
        return {"model": "India VIX", "error": "Download failed"}
        
    vix_close = vix['Close'].squeeze()
    
    # Forward fill missing dates
    vix_aligned = vix_close.reindex(spx.index, method='ffill')
    
    # We create a dummy DataFrame since compute_benchmarks expects one
    df = pd.DataFrame({"vix": vix_aligned})
    
    bench = compute_benchmarks(
        df,
        spx,
        mixing_time_col="vix",
        model_name="India VIX",
        direction="above",
        threshold_method="percentile_85"
    )
    
    return bench

if __name__ == "__main__":
    spx_path = os.path.join(PROJECT_ROOT, "data", "processed", "clean_nifty_index.csv")
    spx = pd.read_csv(spx_path, index_col=0, parse_dates=True).squeeze()
    
    bench = run_vix_baseline(spx)
    print("\nIndia VIX Baseline Results:")
    print(pd.DataFrame([bench]).T)
