"""
Out-of-sample leakage verification for the classical PMFG walker.
Runs the full rolling pipeline on the extended dataset (2010-2026) and
evaluates the percentile-85 threshold rule specifically on the NEW,
genuinely unseen tail (windows dated after 2025-03-31), which was never
part of the original 168-window sample used to pick that threshold.
"""
import os, sys, time
import numpy as np
import pandas as pd
from scipy import linalg

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_processing.rmt_filter import empirical_correlation, mp_denoise
from src.data_processing.pmfg_graph import build_pmfg, pmfg_transition_matrix
from src.classical.baseline_metrics import (
    pmfg_spectral_gap, correlation_spectral_metrics, identify_crash_periods,
)
from src.classical.threshold import generate_alerts, THRESHOLD_METHODS
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "processed_verify")
T_WINDOW, STEP = 252, 21
ORIGINAL_END = pd.Timestamp("2025-03-31")

def load():
    log_ret = pd.read_csv(os.path.join(DATA_DIR, "clean_log_returns.csv"), index_col=0, parse_dates=True)
    nifty = pd.read_csv(os.path.join(DATA_DIR, "clean_nifty_index.csv"), index_col=0, parse_dates=True).squeeze()
    return log_ret, nifty

def rolling_analysis(log_ret):
    T_total, N = log_ret.shape
    dates = log_ret.index
    Q = T_WINDOW / N
    n_windows = (T_total - T_WINDOW) // STEP + 1
    print(f"N={N} Q={Q:.4f} windows={n_windows}")
    records = []
    t0 = time.time()
    for i, t_end in enumerate(range(T_WINDOW, T_total, STEP)):
        t_start = t_end - T_WINDOW
        R = log_ret.iloc[t_start:t_end].values
        date_end = dates[t_end - 1]
        C_emp = empirical_correlation(R)
        C_clean, mp = mp_denoise(C_emp, Q)
        G = build_pmfg(C_clean, verbose=False)
        P, pinfo = pmfg_transition_matrix(G)
        spec = pmfg_spectral_gap(P)
        cmet = correlation_spectral_metrics(C_clean, N)
        records.append(dict(
            date=date_end,
            mixing_time_pmfg=spec["mixing_time_pmfg"],
            tau_C=cmet["tau_C"],
        ))
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{n_windows}  elapsed={time.time()-t0:.0f}s")
    df = pd.DataFrame(records).set_index("date")
    print(f"Done in {time.time()-t0:.0f}s, {len(df)} windows")
    return df

def evaluate(results, nifty, method, direction, col, label_split=True):
    spx_aligned = nifty.reindex(results.index, method='nearest')
    crash_labels = identify_crash_periods(spx_aligned)
    signal = results[col]
    alerts = generate_alerts(signal, method=method, direction=direction)

    valid = crash_labels.notna() & alerts.notna() & signal.notna()
    idx = results.index[valid]

    def metrics(sub_idx, label):
        if len(sub_idx) == 0:
            print(f"  [{label}] no windows")
            return
        y_true = crash_labels.loc[sub_idx].values
        y_pred = alerts.loc[sub_idx].values
        n_alerts = int(y_pred.sum())
        n_crash = int(y_true.sum())
        if len(np.unique(y_true)) < 2:
            print(f"  [{label}] n_windows={len(sub_idx)} n_crash={n_crash} n_alerts={n_alerts} "
                  f"(single-class, precision/recall/F1/AUC undefined)")
            if n_crash == 0 and n_alerts > 0:
                print(f"    -> {n_alerts} FALSE POSITIVE alert(s) in a period with ZERO real crashes")
            return
        p = precision_score(y_true, y_pred, zero_division=0)
        r = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        scores = -signal.loc[sub_idx].values if direction == "below" else signal.loc[sub_idx].values
        auc = roc_auc_score(y_true, scores)
        print(f"  [{label}] n_windows={len(sub_idx)} n_crash={n_crash} n_alerts={n_alerts} "
              f"P={p:.3f} R={r:.3f} F1={f1:.3f} AUC={auc:.3f}")

    print(f"\n=== {col} / {method} ===")
    metrics(idx, "FULL (2010-2026)")
    orig_idx = idx[idx <= ORIGINAL_END]
    new_idx = idx[idx > ORIGINAL_END]
    metrics(orig_idx, "ORIGINAL period (<=2025-03-31, used in paper)")
    metrics(new_idx, "NEW period (>2025-03-31, genuinely unseen)")

def main():
    log_ret, nifty = load()
    results = rolling_analysis(log_ret)
    results.to_csv(os.path.join(DATA_DIR, "classical_results_extended.csv"))

    for method in ["percentile_75", "percentile_85", "percentile_90"]:
        evaluate(results, nifty, method, "below", "mixing_time_pmfg")

    evaluate(results, nifty, "percentile_85", "above", "tau_C")

if __name__ == "__main__":
    main()
