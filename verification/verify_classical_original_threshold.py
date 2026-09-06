"""
Corrected out-of-sample check for the CLASSICAL walker, using its actual
original alerting mechanism: a FIXED threshold calibrated ONCE on the
first 30% of the original 168-window sample (25th percentile of
mixing_time_pmfg, direction=below), exactly reproducing
outputs/classical/classical_benchmarks.csv (threshold=2.520239802325779).
This is different from the causal-EXPANDING percentile_85 rule used for
the quantum walker's optimal-K config, which was already tested correctly
in scratch_verify_quantum.py.
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "processed_verify")
ORIGINAL_END = pd.Timestamp("2025-03-31")

def identify_crash_periods(spx, drawdown_threshold=0.15, peak_window=252):
    if isinstance(spx, pd.DataFrame):
        spx = spx.squeeze()
    rolling_peak = spx.rolling(peak_window, min_periods=1).max()
    drawdown = (spx - rolling_peak) / rolling_peak
    return (drawdown < -drawdown_threshold).astype(int)

def main():
    results = pd.read_csv(os.path.join(DATA_DIR, "classical_results_extended.csv"), index_col=0, parse_dates=True)
    nifty = pd.read_csv(os.path.join(DATA_DIR, "clean_nifty_index.csv"), index_col=0, parse_dates=True).squeeze()

    tau = results["mixing_time_pmfg"]
    orig_mask = results.index <= ORIGINAL_END
    orig_tau = tau[orig_mask]
    print(f"Original-period windows: {orig_mask.sum()} (paper used 168)")

    # Reproduce the EXACT original calibration: first 30% of the ORIGINAL
    # 168-window sample, 25th percentile, direction=below.
    n_cal = max(int(len(orig_tau) * 0.30), 10)
    cal_data = orig_tau.iloc[:n_cal]
    threshold = np.percentile(cal_data.dropna(), 25)
    print(f"Reproduced threshold: {threshold:.6f}  (paper reported 2.520239802325779)")

    alerts = (tau < threshold).astype(int)

    spx_aligned = nifty.reindex(results.index, method="nearest")
    crash_labels = identify_crash_periods(spx_aligned)

    def metrics(idx, label):
        y_true = crash_labels.loc[idx].values
        y_pred = alerts.loc[idx].values
        n_alerts = int(y_pred.sum())
        n_crash = int(y_true.sum())
        if len(np.unique(y_true)) < 2:
            print(f"  [{label}] n_windows={len(idx)} n_crash={n_crash} n_alerts={n_alerts} (single-class)")
            if n_crash == 0 and n_alerts > 0:
                print(f"    -> {n_alerts} FALSE POSITIVE alert(s) in a period with ZERO real crashes")
            elif n_alerts == 0 and n_crash == 0:
                print(f"    -> correctly silent (no alerts, no crashes)")
            return
        p = precision_score(y_true, y_pred, zero_division=0)
        r = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        auc = roc_auc_score(y_true, -tau.loc[idx].values)
        print(f"  [{label}] n_windows={len(idx)} n_crash={n_crash} n_alerts={n_alerts} "
              f"P={p:.3f} R={r:.3f} F1={f1:.3f} AUC={auc:.3f}")

    full_idx = results.index
    orig_idx = full_idx[full_idx <= ORIGINAL_END]
    new_idx = full_idx[full_idx > ORIGINAL_END]

    metrics(full_idx, "FULL (2010-2026)")
    metrics(orig_idx, "ORIGINAL period (paper's 168 windows, threshold fit on first 30% of this)")
    metrics(new_idx, "NEW period (>2025-03-31, genuinely unseen, threshold NOT refit)")

    print("\nNew-period alert dates (if any):")
    new_alerts = alerts.loc[new_idx]
    print(new_alerts[new_alerts == 1].index.tolist())
    print("\nNew-period tau values vs threshold:")
    print(tau.loc[new_idx].describe())

if __name__ == "__main__":
    main()
