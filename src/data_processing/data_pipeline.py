"""
Data Cleaning and Preprocessing Pipeline
Handles yfinance downloading, imputation, and generating log returns.
"""

import os
import time
import numpy as np
import pandas as pd
from scipy import linalg
import yfinance as yf

# Import mathematical filters from the sibling module
from src.data_processing.rmt_filter import empirical_correlation, mp_denoise


# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

# Resolve paths relative to the project root (2 levels up from src/classical/)
_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
DATA_DIR     = os.path.join(PROJECT_ROOT, "data")
PROCESSED_DIR= os.path.join(DATA_DIR, "processed")

NIFTY50_TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "BAJFINANCE.NS", "ASIANPAINT.NS", "MARUTI.NS",
    "HCLTECH.NS", "SUNPHARMA.NS", "TITAN.NS", "WIPRO.NS", "ULTRACEMCO.NS",
    "NESTLEIND.NS", "TRENT.NS", "M&M.NS", "POWERGRID.NS", "NTPC.NS",
    "TATASTEEL.NS", "TECHM.NS", "JSWSTEEL.NS", "INDUSINDBK.NS", "HINDALCO.NS",
    "ADANIENT.NS", "ADANIPORTS.NS", "COALINDIA.NS", "ONGC.NS", "BPCL.NS",
    "GRASIM.NS", "DRREDDY.NS", "CIPLA.NS", "APOLLOHOSP.NS", "EICHERMOT.NS",
    "BAJAJ-AUTO.NS", "DIVISLAB.NS", "HEROMOTOCO.NS", "SBILIFE.NS",
    "BAJAJFINSV.NS", "BRITANNIA.NS", "TATACONSUM.NS", "HDFCLIFE.NS",
    "LTIM.NS", "SHRIRAMFIN.NS",
]

CFG = dict(
    START         = "2010-01-01",
    END           = "2025-03-31",
    T_WINDOW      = 252,           # rolling window (1 trading year)
    STEP          = 21,            # step size (~1 month)
    IMPUTE_WINDOW = 10,            # ±N-neighbour mean for NaN imputation
    DROP_THRESH   = 0.80,          # drop ticker if <80% of days have data
    DRAWDOWN_THR  = 0.15,          # crash = >15% below rolling 252-day peak
    PEAK_WINDOW   = 252,
    OUTPUT_DIR    = PROCESSED_DIR,
)

# Indian market crisis events (for annotation, not computation)
CRISIS_EVENTS = {
    "2011-08-09": ("US Downgrade + Euro Crisis",    "top"),
    "2013-08-28": ("Taper Tantrum / INR Crash",      "bottom"),
    "2015-08-24": ("China Devaluation Selloff",      "top"),
    "2016-11-08": ("Demonetisation",                  "bottom"),
    "2018-09-21": ("IL&FS / NBFC Crisis",            "top"),
    "2020-03-23": ("COVID-19 Crash Bottom",          "bottom"),
    "2022-06-17": ("Rate Hike Selloff",              "top"),
}


# ─── Imputation ──────────────────────────────────────────────────────────────

def impute_missing_values(df: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """
    Impute NaN values using the mean of up to `window` valid neighbours
    on each side. Falls back to forward-fill then back-fill for edges.
    Operates on raw prices (before log-return transformation).
    """
    result = df.copy()
    for col in result.columns:
        s = result[col]
        nan_idx = s[s.isna()].index
        for idx in nan_idx:
            pos = s.index.get_loc(idx)
            vals = []
            for k in range(1, window + 1):
                if pos - k >= 0 and not np.isnan(s.iloc[pos - k]):
                    vals.append(s.iloc[pos - k])
                if pos + k < len(s) and not np.isnan(s.iloc[pos + k]):
                    vals.append(s.iloc[pos + k])
            if vals:
                result.at[idx, col] = float(np.mean(vals))
    return result.ffill().bfill()


# ══════════════════════════════════════════════════════════════════════════════
#  DATA DOWNLOAD & CLEANING 
# ══════════════════════════════════════════════════════════════════════════════

def download_and_clean():
    """Download Nifty 50 data, clean it, and save CSVs."""
    os.makedirs(CFG["OUTPUT_DIR"], exist_ok=True)

    sep = "=" * 70
    print(f"\n{sep}")
    print("  Data Cleaning — Nifty 50")
    print(sep)

    # ── 1. Download ──────────────────────────────────────────────────────────
    tickers = NIFTY50_TICKERS
    print(f"\n[1/6] Downloading {len(tickers)} tickers + ^NSEI "
          f"({CFG['START']} → {CFG['END']}) …")
    t0 = time.time()

    raw = yf.download(
        tickers + ["^NSEI"],
        start=CFG["START"], end=CFG["END"],
        auto_adjust=True, progress=True, threads=True,
    )["Close"]
    print(f"    Downloaded {raw.shape} in {time.time()-t0:.1f}s")

    # ── 2. Separate index, drop bad tickers ──────────────────────────────────
    print("\n[2/6] Separating index and quality-filtering tickers …")

    nifty_raw = raw["^NSEI"].copy()
    if isinstance(nifty_raw, pd.DataFrame):
        nifty_raw = nifty_raw.squeeze()

    stocks_raw = raw.drop(columns=["^NSEI"], errors="ignore")

    n_before = stocks_raw.shape[1]
    min_obs  = int(CFG["DROP_THRESH"] * len(stocks_raw))
    stocks_raw = stocks_raw.dropna(axis=1, thresh=min_obs)
    dropped = n_before - stocks_raw.shape[1]
    print(f"    Dropped {dropped} tickers (<{CFG['DROP_THRESH']*100:.0f}% coverage), "
          f"{stocks_raw.shape[1]} remaining")

    # ── 3. Imputation ────────────────────────────────────────────────────────
    print(f"\n[3/6] Imputing NaNs (±{CFG['IMPUTE_WINDOW']}-neighbour mean) …")

    nan_counts_before = stocks_raw.isna().sum()
    total_days        = len(stocks_raw)

    stocks_clean = impute_missing_values(stocks_raw, window=CFG["IMPUTE_WINDOW"])
    nan_after    = stocks_clean.isna().sum().sum()
    print(f"    NaNs remaining: {nan_after}")
    if nan_after > 0:
        stocks_clean.dropna(inplace=True)

    # ── 4. Log returns ───────────────────────────────────────────────────────
    print("\n[4/6] Computing log returns …")

    log_ret = np.log(stocks_clean / stocks_clean.shift(1)).dropna()
    N, T = log_ret.shape[1], log_ret.shape[0]
    print(f"    Shape : {log_ret.shape}  "
          f"({log_ret.index[0].date()} → {log_ret.index[-1].date()})")
    print(f"    μ = {log_ret.values.mean():.6f}  σ = {log_ret.values.std():.6f}")

    # ── 5. Align Nifty index + crash labels ──────────────────────────────────
    print("\n[5/6] Aligning Nifty index and computing crash labels …")

    nifty_aligned = nifty_raw.reindex(log_ret.index, method="ffill").dropna()
    nifty_aligned.name = "NSEI"

    rolling_peak = nifty_aligned.rolling(CFG["PEAK_WINDOW"], min_periods=1).max()
    drawdown     = (nifty_aligned - rolling_peak) / rolling_peak
    crash_labels = (drawdown < -CFG["DRAWDOWN_THR"]).astype(int)
    crash_labels.name = "crash"

    n_crash = crash_labels.sum()
    pct     = 100 * n_crash / len(crash_labels)
    print(f"    Crash days: {n_crash} / {len(crash_labels)} ({pct:.1f}%)")

    # ── 6. Rolling MP parameters (metadata for both walkers) ─────────────────
    print("\n[6/6] Computing rolling MP parameters …")

    T_WINDOW = CFG["T_WINDOW"]
    STEP     = CFG["STEP"]
    Q        = T_WINDOW / N
    lp       = (1.0 + np.sqrt(1.0 / Q)) ** 2

    print(f"    N={N}  Q={Q:.4f}  λ+={lp:.4f}")

    ret_arr   = log_ret.values.astype(float)
    dates_arr = log_ret.index
    n_windows = (T - T_WINDOW) // STEP + 1

    meta_records = []
    for i, t_end in enumerate(range(T_WINDOW, T, STEP)):
        t_start = t_end - T_WINDOW
        R       = ret_arr[t_start:t_end]
        date    = dates_arr[t_end - 1]

        C = empirical_correlation(R)
        ev = linalg.eigvalsh(C)
        noise_mask = ev <= lp

        triu_idx  = np.triu_indices(N, k=1)
        mean_corr = float(C[triu_idx].mean())

        meta_records.append(dict(
            date           = date,
            window_start   = dates_arr[t_start],
            Q              = Q,
            lambda_plus    = lp,
            n_assets       = N,
            n_noise        = int(noise_mask.sum()),
            n_signal       = N - int(noise_mask.sum()),
            noise_fraction = int(noise_mask.sum()) / N,
            mean_corr      = mean_corr,
            ev_min         = float(ev[0]),
            ev_max         = float(ev[-1]),
            ev_lambda2     = float(ev[-2]) if N >= 2 else 0.0,
        ))

        if i % 50 == 0:
            print(f"    window {i+1}/{n_windows}  {date.date()}  "
                  f"noise={int(noise_mask.sum())}/{N}  mean_ρ={mean_corr:.3f}")

    meta_df = pd.DataFrame(meta_records).set_index("date")

    # ── SAVE ─────────────────────────────────────────────────────────────────
    paths = dict(
        log_ret      = os.path.join(PROCESSED_DIR, "clean_log_returns.csv"),
        nifty        = os.path.join(PROCESSED_DIR, "clean_nifty_index.csv"),
        crash        = os.path.join(PROCESSED_DIR, "clean_crash_labels.csv"),
        meta         = os.path.join(PROCESSED_DIR, "clean_metadata.csv"),
        ticker_audit = os.path.join(PROCESSED_DIR, "clean_ticker_audit.csv"),
        config       = os.path.join(PROCESSED_DIR, "clean_config.csv"),
    )

    log_ret.to_csv(paths["log_ret"])
    print(f"\n[Saved] Log returns      → {paths['log_ret']}  {log_ret.shape}")

    nifty_aligned.to_frame().to_csv(paths["nifty"])
    print(f"[Saved] Nifty index      → {paths['nifty']}  {nifty_aligned.shape}")

    crash_df = pd.DataFrame({
        "NSEI": nifty_aligned, "drawdown": drawdown, "crash": crash_labels,
    })
    crash_df.to_csv(paths["crash"])
    print(f"[Saved] Crash labels     → {paths['crash']}  {crash_df.shape}")

    meta_df.to_csv(paths["meta"])
    print(f"[Saved] MP metadata      → {paths['meta']}  {meta_df.shape}")

    # Ticker audit
    audit_df = pd.DataFrame({
        "ticker"   : nan_counts_before.index,
        "nan_before": nan_counts_before.values,
        "total_days": total_days,
        "nan_pct"  : (nan_counts_before.values / total_days * 100).round(2),
        "retained" : [t in log_ret.columns for t in nan_counts_before.index],
    }).set_index("ticker").sort_values("nan_pct", ascending=False)
    audit_df.to_csv(paths["ticker_audit"])
    print(f"[Saved] Ticker audit     → {paths['ticker_audit']}")

    # Config snapshot (exclude non-serialisable keys)
    cfg_save = {k: v for k, v in CFG.items() if isinstance(v, (str, int, float))}
    config_df = pd.Series(cfg_save).to_frame("value")
    config_df.to_csv(paths["config"])
    print(f"[Saved] Config snapshot  → {paths['config']}")

    # ── SUMMARY ──────────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  CLEANING SUMMARY")
    print(sep)
    print(f"  Assets retained   : {N} / {n_before}")
    print(f"  Trading days (T)  : {T}  ({log_ret.index[0].date()} → {log_ret.index[-1].date()})")
    print(f"  Q = T/N           : {Q:.4f}")
    print(f"  MP λ+             : {lp:.4f}")
    print(f"  Rolling windows   : {n_windows}")
    print(f"  Crash days        : {n_crash} ({pct:.1f}%)")
    print(f"\n  ✓ Clean data ready.\n")

    return log_ret, nifty_aligned, crash_labels, meta_df

if __name__ == "__main__":
    download_and_clean()