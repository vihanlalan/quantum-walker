"""
Out-of-sample leakage verification for the quantum walker at the
Pareto-optimal K*=5 configuration, on the extended (2010-2026) dataset.
Evaluates percentile-85 threshold performance split into the ORIGINAL
168-window sample (used in the paper) vs the NEW, genuinely unseen tail.
"""
import os, sys, time
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.quantum.quantum_walk import rolling_quantum_analysis, QUANTUM_CFG
from src.classical.baseline_metrics import identify_crash_periods
from src.classical.threshold import generate_alerts
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "processed_verify")
T_WINDOW, STEP = 252, 21
ORIGINAL_END = pd.Timestamp("2025-03-31")

def load():
    log_ret = pd.read_csv(os.path.join(DATA_DIR, "clean_log_returns.csv"), index_col=0, parse_dates=True)
    nifty = pd.read_csv(os.path.join(DATA_DIR, "clean_nifty_index.csv"), index_col=0, parse_dates=True).squeeze()
    crash = pd.read_csv(os.path.join(DATA_DIR, "clean_crash_labels.csv"), index_col=0, parse_dates=True)["crash"]
    return log_ret, nifty, crash

def evaluate(results, nifty, method, direction, col):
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
                  f"(single-class)")
            if n_crash == 0 and n_alerts > 0:
                print(f"    -> {n_alerts} FALSE POSITIVE alert(s) in a period with ZERO real crashes")
            return
        p = precision_score(y_true, y_pred, zero_division=0)
        r = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        scores = signal.loc[sub_idx].values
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
    log_ret, nifty, crash_labels = load()

    cfg = dict(QUANTUM_CFG)
    cfg["LEARNING_RATE"] = 0.005
    cfg["TRAIN_STEPS"] = 5
    cfg["VERBOSE"] = False

    print(f"Running quantum walker K*=5 optimal config on extended data "
          f"({log_ret.shape[0]} days x {log_ret.shape[1]} assets)...")
    t0 = time.time()
    results = rolling_quantum_analysis(
        log_ret, crash_labels,
        T_window=T_WINDOW, step=STEP,
        cfg=cfg, warm_start=True, log_steps=False,
    )
    print(f"Done in {time.time()-t0:.0f}s, {len(results)} windows")
    results.to_csv(os.path.join(DATA_DIR, "quantum_results_extended.csv"))

    evaluate(results, nifty, "percentile_85", "above", "tau_q")

if __name__ == "__main__":
    main()
