"""
Standalone extended-data downloader for out-of-sample leakage verification.
Reuses the exact NIFTY50_TICKERS list and cleaning logic from
src/data_processing/data_pipeline.py, but writes to data/processed_verify/
and extends END to today, so we never touch the original processed files.
"""
import os
import time
import numpy as np
import pandas as pd
from scipy import linalg
import yfinance as yf

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_processing.data_pipeline import NIFTY50_TICKERS, impute_missing_values
from src.data_processing.rmt_filter import empirical_correlation

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed_verify")
os.makedirs(OUT_DIR, exist_ok=True)

CFG = dict(
    START="2010-01-01",
    END=None,  # None = today
    T_WINDOW=252,
    STEP=21,
    IMPUTE_WINDOW=10,
    DROP_THRESH=0.80,
    DRAWDOWN_THR=0.15,
    PEAK_WINDOW=252,
)

def main():
    tickers = NIFTY50_TICKERS
    print(f"Downloading {len(tickers)} tickers + ^NSEI ({CFG['START']} -> today) ...")
    t0 = time.time()
    raw = yf.download(
        tickers + ["^NSEI"],
        start=CFG["START"], end=CFG["END"],
        auto_adjust=True, progress=True, threads=True,
    )["Close"]
    print(f"Downloaded {raw.shape} in {time.time()-t0:.1f}s, last date: {raw.index[-1].date()}")

    nifty_raw = raw["^NSEI"].copy()
    if isinstance(nifty_raw, pd.DataFrame):
        nifty_raw = nifty_raw.squeeze()

    stocks_raw = raw.drop(columns=["^NSEI"], errors="ignore")
    n_before = stocks_raw.shape[1]
    min_obs = int(CFG["DROP_THRESH"] * len(stocks_raw))
    stocks_raw = stocks_raw.dropna(axis=1, thresh=min_obs)
    dropped = n_before - stocks_raw.shape[1]
    print(f"Dropped {dropped} tickers, {stocks_raw.shape[1]} remaining: "
          f"{list(stocks_raw.columns)}")

    stocks_clean = impute_missing_values(stocks_raw, window=CFG["IMPUTE_WINDOW"])
    nan_after = stocks_clean.isna().sum().sum()
    if nan_after > 0:
        stocks_clean.dropna(inplace=True)

    log_ret = np.log(stocks_clean / stocks_clean.shift(1)).dropna()
    N, T = log_ret.shape[1], log_ret.shape[0]
    print(f"log_ret shape: {log_ret.shape}  ({log_ret.index[0].date()} -> {log_ret.index[-1].date()})")

    nifty_aligned = nifty_raw.reindex(log_ret.index, method="ffill").dropna()
    nifty_aligned.name = "NSEI"

    rolling_peak = nifty_aligned.rolling(CFG["PEAK_WINDOW"], min_periods=1).max()
    drawdown = (nifty_aligned - rolling_peak) / rolling_peak
    crash_labels = (drawdown < -CFG["DRAWDOWN_THR"]).astype(int)
    crash_labels.name = "crash"
    print(f"Crash days: {crash_labels.sum()} / {len(crash_labels)} "
          f"({100*crash_labels.sum()/len(crash_labels):.2f}%)")
    print(f"Max drawdown in extended sample: {drawdown.min():.4f} on {drawdown.idxmin().date()}")

    log_ret.to_csv(os.path.join(OUT_DIR, "clean_log_returns.csv"))
    nifty_aligned.to_frame().to_csv(os.path.join(OUT_DIR, "clean_nifty_index.csv"))
    pd.DataFrame({"NSEI": nifty_aligned, "drawdown": drawdown, "crash": crash_labels}).to_csv(
        os.path.join(OUT_DIR, "clean_crash_labels.csv"))

    print(f"\nSaved to {OUT_DIR}")

if __name__ == "__main__":
    main()
