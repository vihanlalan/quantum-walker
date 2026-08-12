"""
Classical Phase 1 Orchestrator
"""

import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

# Force UTF-8 output on Windows
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

# Add the project root to sys.path to allow absolute imports
_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR)) 
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Updated: Fetch core pipeline logic from data_processing
from src.data_processing.data_pipeline import PROCESSED_DIR, CFG as DATA_CFG
from src.data_processing.rmt_filter import empirical_correlation, mp_denoise
from src.data_processing.pmfg_graph import build_pmfg, pmfg_transition_matrix

# Fetch evaluation and plotting from classical
from src.classical.baseline_metrics import (
    pmfg_spectral_gap, correlation_spectral_metrics,
    compute_benchmarks, print_benchmark_table
)
from src.classical.visuals import plot_results


# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CFG = dict(
    T_WINDOW   = DATA_CFG["T_WINDOW"],
    STEP       = DATA_CFG["STEP"],
    OUTPUT_PNG = os.path.join(OUTPUT_DIR, "classical_mixing_times.png"),
    OUTPUT_CSV = os.path.join(OUTPUT_DIR, "classical_results.csv"),
    BENCH_CSV  = os.path.join(OUTPUT_DIR, "classical_benchmarks.csv"),
)

# ══════════════════════════════════════════════════════════════════════════════
#  ORCHESTRATION LOGIC
# ══════════════════════════════════════════════════════════════════════════════

def load_clean_data():
    log_ret_path = os.path.join(PROCESSED_DIR, "clean_log_returns.csv")
    nifty_path   = os.path.join(PROCESSED_DIR, "clean_nifty_index.csv")

    if not os.path.exists(log_ret_path):
        print(f"ERROR: {log_ret_path} not found.")
        print("       Run `python src/classical/data_pipeline.py` first.")
        sys.exit(1)

    log_ret = pd.read_csv(log_ret_path, index_col=0, parse_dates=True)
    nifty   = pd.read_csv(nifty_path,   index_col=0, parse_dates=True)
    if isinstance(nifty, pd.DataFrame): nifty = nifty.squeeze()

    return log_ret, nifty

def _process_window(args):
    idx, t_start, t_end, R, Q, date_end, date_start, n_windows = args
    wt0 = time.time()

    C_emp = empirical_correlation(R)
    C_clean, mp = mp_denoise(C_emp, Q)
    
    pt0 = time.time()
    G = build_pmfg(C_clean, verbose=False)
    pmfg_sec = time.time() - pt0

    P, pinfo = pmfg_transition_matrix(G)
    spec = pmfg_spectral_gap(P)

    N = R.shape[1]
    cmet = correlation_spectral_metrics(C_clean, N)

    return dict(
        _idx              = idx,
        date              = date_end,
        window_start      = date_start,
        mixing_time_pmfg  = spec["mixing_time_pmfg"],
        spectral_gap_pmfg = spec["spectral_gap_pmfg"],
        lambda1_pmfg      = spec["lambda1_pmfg"],
        lambda2_pmfg      = spec["lambda2_pmfg"],
        tau_C             = cmet["tau_C"],
        delta_C           = cmet["delta_C"],
        lambda1_C         = cmet["lambda1_C"],
        lambda2_C         = cmet["lambda2_C"],
        pmfg_n_edges      = pinfo["n_edges"],
        pmfg_mean_degree  = pinfo["mean_degree"],
        pmfg_density      = pinfo["density"],
        lambda_plus       = mp["lambda_plus"],
        n_noise           = mp["n_noise"],
        n_signal          = mp["n_signal"],
        noise_fraction    = mp["noise_fraction"],
        min_ev_clean      = mp["min_ev_clean"],
        pmfg_time_s       = pmfg_sec,
        window_time_s     = time.time() - wt0,
    )

def rolling_analysis(log_ret, T_window=252, step=21):
    T_total, N = log_ret.shape
    dates = log_ret.index
    Q  = T_window / N
    lp = (1.0 + np.sqrt(1.0 / Q)) ** 2
    n_windows = (T_total - T_window) // step + 1

    print(f"\n{'─'*62}")
    print(f"  Rolling Window Analysis — Classical Walker")
    print(f"  N={N}  T_window={T_window}  Q={Q:.4f}  λ+={lp:.4f}")
    print(f"  Total windows: {n_windows} (step={step} days)")
    print(f"{'─'*62}")

    window_args = []
    for i, t_end in enumerate(range(T_window, T_total, step)):
        t_start = t_end - T_window
        R = log_ret.iloc[t_start:t_end].values
        window_args.append((i, t_start, t_end, R, Q, dates[t_end - 1], dates[t_start], n_windows))

    print(f"  [  1/{n_windows}] {dates[window_args[0][1]].date()} → {dates[window_args[0][2]-1].date()}  (verbose)")
    first = _process_window(window_args[0])

    t_all = time.time()
    records = [first]

    for args in window_args[1:]:
        records.append(_process_window(args))
        done = len(records)
        if done % 10 == 0 or done == n_windows:
            elapsed = time.time() - t_all
            eta = elapsed / (done - 1) * (n_windows - done) if done > 1 else 0
            print(f"  [{done:3d}/{n_windows}] elapsed={elapsed:.0f}s  ETA={eta:.0f}s")

    records.sort(key=lambda r: r["_idx"])
    for r in records: del r["_idx"]
    df = pd.DataFrame(records).set_index("date")
    
    total = time.time() - t_all + first["window_time_s"]
    print(f"\n  Complete — {len(df)} windows.\n  PMFG total: {df['pmfg_time_s'].sum():.1f}s\n  Wall-clock: {total:.1f}s\n")
    return df

def verify(results, N):
    sep = "═" * 62
    print(f"\n{sep}\n  MATHEMATICAL VERIFICATION SUITE\n{sep}")
    checks = 0

    min_ev = results["min_ev_clean"].min()
    ok = min_ev >= -1e-6
    print(f"\n[1] C_clean PSD: min_ev={min_ev:.3e} → {'✓' if ok else '✗'}"); checks += ok

    exp = 3 * (N - 2)
    ok = (results["pmfg_n_edges"] == exp).all()
    print(f"[2] PMFG edges = {exp}: {'✓' if ok else '✗'}"); checks += ok

    ok = (results["mixing_time_pmfg"] < 1e7).all()
    print(f"[3] Mixing time finite: {'✓' if ok else '✗'}"); checks += ok

    nf = results["noise_fraction"].mean()
    print(f"[4] MP noise fraction: {nf*100:.1f}%"); checks += 1

    pre  = results.loc["2019-06-01":"2020-01-31", "mixing_time_pmfg"]
    cris = results.loc["2020-02-20":"2020-04-30", "mixing_time_pmfg"]
    if len(cris) > 0 and len(pre) > 0:
        ok = cris.median() < pre.median()
        print(f"\n[5] COVID hypothesis: τ drops in crisis\n    Pre-COVID median:  {pre.median():.2f}\n    COVID median:      {cris.median():.2f}\n    → {'✓ CONFIRMED' if ok else '✗ NOT CONFIRMED'}"); checks += ok

    print(f"\n{'─'*62}\n  {checks} checks completed\n{sep}\n")

def main():
    sep = "═" * 62
    print(f"\n{sep}\n  Classical Random Walker — Nifty 50\n  Pipeline: Clean Data → MP Denoise → PMFG → Spectral Analysis\n{sep}")
    total_t0 = time.time()

    log_ret, nifty_idx = load_clean_data()
    N = log_ret.shape[1]
    Q = CFG["T_WINDOW"] / N

    results = rolling_analysis(log_ret, CFG["T_WINDOW"], CFG["STEP"])
    verify(results, N)

    bench_pmfg = compute_benchmarks(results, nifty_idx, mixing_time_col="mixing_time_pmfg", model_name="Classical Walker (PMFG)", direction="below")
    bench_corr = compute_benchmarks(results, nifty_idx, mixing_time_col="tau_C", model_name="Correlation τ_C (ref)", direction="above")
    bench_szegedy = dict(model="Quantum Szegedy Walker", precision=float('nan'), recall=float('nan'), f1=float('nan'), lead_time_days=float('nan'), auc_roc=float('nan'), threshold=float('nan'), n_alerts=0, n_crash_days=0, n_total_days=0)

    all_bench = [bench_pmfg, bench_corr, bench_szegedy]
    print_benchmark_table(all_bench)

    results.to_csv(CFG["OUTPUT_CSV"])
    pd.DataFrame(all_bench).to_csv(CFG["BENCH_CSV"], index=False)
    plot_results(results, nifty_idx, N, bench_pmfg, CFG["OUTPUT_PNG"])

    total = time.time() - total_t0
    print(f"\n[Done] Classical walker complete in {total:.0f}s ({total/60:.1f} min)\n")

if __name__ == "__main__":
    main()