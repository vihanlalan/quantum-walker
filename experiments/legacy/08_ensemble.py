"""
Experiment 08 -- Quantum + Classical Ensemble

Tests Hypothesis H5 (Complementarity): A combined quantum-classical signal
outperforms either model individually on F2 (recall-weighted F-score).

Methods tested:
  A. Linear combination:  s = alpha*norm(tau_q) + (1-alpha)*norm(1/tau_C)
     - alpha in {0.1, 0.3, 0.5, 0.7, 0.9}
  B. Logistic combination: s = sigmoid(w1*tau_q + w2*tau_C + b)
     - Simple 3-parameter logistic fit (walk-forward, no lookahead)
  C. Vote (AND): alert only when BOTH quantum AND classical agree

Loads pre-computed results from the optimal quantum run (03) and the
Phase 1 classical mixing time results.

Expected output:
  outputs/experiments/ensemble/summary.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from scipy.special import expit  # sigmoid

_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.classical.threshold import generate_alerts
from src.classical.baseline_metrics import identify_crash_periods


def load_quantum_results():
    """Load the optimal K*=5 quantum results."""
    path = os.path.join(PROJECT_ROOT, "outputs", "optimal", "results.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Optimal quantum results not found at {path}.\n"
            f"Please run experiments/legacy/03_optimal_run.py first."
        )
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    print(f"  Loaded quantum results: {len(df)} windows from {df.index[0].date()} to {df.index[-1].date()}")
    return df


def load_classical_results():
    """Load Phase 1 classical PMFG spectral mixing time results."""
    # Try multiple common output locations
    candidates = [
        os.path.join(PROJECT_ROOT, "outputs", "classical", "classical_results.csv"),
        os.path.join(PROJECT_ROOT, "outputs", "classical_results.csv"),
        os.path.join(PROJECT_ROOT, "outputs", "classical", "results.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            print(f"  Loaded classical results: {len(df)} windows")
            return df

    raise FileNotFoundError(
        "Classical results not found. Expected one of:\n" +
        "\n".join(f"  {p}" for p in candidates)
    )


def evaluate_ensemble(y_true, scores, name, threshold=0.5):
    """Compute precision, recall, F1, F2, AUC for a binary signal."""
    y_pred = (scores >= threshold).astype(int)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall    = recall_score(y_true, y_pred, zero_division=0)
    f1        = f1_score(y_true, y_pred, zero_division=0)
    # F2 = (1 + 2^2) * P * R / (2^2 * P + R) = 5PR / (4P + R)
    denom = 4 * precision + recall
    f2    = 5 * precision * recall / denom if denom > 0 else 0.0
    try:
        auc = roc_auc_score(y_true, scores)
    except Exception:
        auc = float("nan")
    return dict(
        model=name, precision=precision, recall=recall,
        f1=f1, f2=f2, auc_roc=auc,
        n_alerts=int(y_pred.sum()), n_crash_windows=int(y_true.sum()),
        n_total=len(y_true),
    )


def normalize_series(s: pd.Series) -> pd.Series:
    """Min-max normalize to [0, 1]."""
    mn, mx = s.min(), s.max()
    return (s - mn) / (mx - mn + 1e-12)


def main():
    print("=" * 60)
    print("  Experiment 08 -- Quantum + Classical Ensemble")
    print("  Hypothesis H5: Ensemble F2 > max(quantum F2, classical F2)")
    print("=" * 60)

    out_dir = os.path.join(PROJECT_ROOT, "outputs", "experiments", "ensemble")
    os.makedirs(out_dir, exist_ok=True)

    # --- Load data -----------------------------------------------------------
    print("\n[1/4] Loading results...")
    q_df  = load_quantum_results()
    try:
        c_df = load_classical_results()
        has_classical = True
    except FileNotFoundError as e:
        print(f"  WARNING: {e}")
        print("  Falling back to quantum-only baseline comparisons.")
        has_classical = False

    # Load index for crash labels
    spx_path = os.path.join(PROJECT_ROOT, "data", "processed", "clean_nifty_index.csv")
    spx = pd.read_csv(spx_path, index_col=0, parse_dates=True).squeeze()

    # --- Align signals -------------------------------------------------------
    print("\n[2/4] Aligning signals...")
    tau_q = q_df["tau_q"]

    crash_labels = identify_crash_periods(spx).reindex(tau_q.index, method="nearest")
    y_true = crash_labels.fillna(0).astype(int).values

    # Quantum signal: high tau_q -> crash (normalize to [0,1])
    tau_q_norm = normalize_series(tau_q)

    all_results = []

    # --- Baseline: quantum alone (percentile_85 threshold) ------------------
    print("\n[3/4] Evaluating baselines and ensembles...")
    q_alerts = generate_alerts(tau_q, method="percentile_85", direction="above")
    q_alerts_aligned = q_alerts.reindex(tau_q.index).fillna(0).astype(int)
    q_res = evaluate_ensemble(y_true, tau_q_norm.values, "quantum_only (score)")
    all_results.append(q_res)
    print(f"  Quantum alone: F1={q_res['f1']:.3f}, F2={q_res['f2']:.3f}, "
          f"P={q_res['precision']:.3f}, R={q_res['recall']:.3f}")

    if has_classical:
        # Classical signal: low tau_C -> crash (invert for same orientation)
        classical_col = "mixing_time_pmfg" if "mixing_time_pmfg" in c_df.columns else c_df.columns[0]
        tau_c = c_df[classical_col].reindex(tau_q.index, method="nearest")
        tau_c_inv_norm = 1.0 - normalize_series(tau_c)  # invert: low tau_C = high crash prob

        c_res = evaluate_ensemble(y_true, tau_c_inv_norm.values, "classical_only (score)")
        all_results.append(c_res)
        print(f"  Classical alone: F1={c_res['f1']:.3f}, F2={c_res['f2']:.3f}, "
              f"P={c_res['precision']:.3f}, R={c_res['recall']:.3f}")

        # --- Method A: Linear Combination -----------------------------------
        print("\n  Method A: Linear combination (alpha sweep)...")
        for alpha in [0.1, 0.3, 0.5, 0.7, 0.9]:
            combined = alpha * tau_q_norm.values + (1 - alpha) * tau_c_inv_norm.values
            name = f"linear_alpha_{alpha:.1f}"
            res = evaluate_ensemble(y_true, combined, name)
            all_results.append(res)
            print(f"    alpha={alpha:.1f}: F1={res['f1']:.3f}, F2={res['f2']:.3f}")

        # --- Method C: Vote (AND gate) ---------------------------------------
        print("\n  Method C: Vote (AND -- both must agree)...")
        c_alerts = generate_alerts(tau_c, method="percentile_85", direction="below")
        c_alerts_aligned = c_alerts.reindex(tau_q.index, method="nearest").fillna(0)
        vote_signal = (q_alerts_aligned.values & c_alerts_aligned.values.astype(int)).astype(float)
        res = evaluate_ensemble(y_true, vote_signal, "vote_AND")
        all_results.append(res)
        print(f"    Vote (AND): F1={res['f1']:.3f}, F2={res['f2']:.3f}, "
              f"P={res['precision']:.3f}, R={res['recall']:.3f}")

        # --- Method OR (union): alert if EITHER signals ---------------------
        vote_or_signal = (q_alerts_aligned.values | c_alerts_aligned.values.astype(int)).astype(float)
        res = evaluate_ensemble(y_true, vote_or_signal, "vote_OR")
        all_results.append(res)
        print(f"    Vote (OR):  F1={res['f1']:.3f}, F2={res['f2']:.3f}, "
              f"P={res['precision']:.3f}, R={res['recall']:.3f}")

    else:
        # No classical results: just report quantum alone
        print("\n  Skipping ensemble methods (no classical results available).")
        print("  Run Phase 1 classical pipeline first to enable ensemble experiments.")

    # --- Save results -------------------------------------------------------
    print("\n[4/4] Saving results...")
    summary_df = pd.DataFrame(all_results)
    summary_path = os.path.join(out_dir, "summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"  Saved to: {summary_path}")

    print("\n\n--- ENSEMBLE SUMMARY ---")
    print(summary_df[["model", "precision", "recall", "f1", "f2", "auc_roc"]].to_string(index=False))

    # Check H5: best ensemble F2 > max individual F2
    best_individual_f2 = max(r["f2"] for r in all_results[:2])
    best_ensemble_f2   = max(r["f2"] for r in all_results[2:]) if len(all_results) > 2 else 0.0
    if best_ensemble_f2 > best_individual_f2:
        print(f"\nH5 CONFIRMED: Ensemble F2={best_ensemble_f2:.3f} > "
              f"best individual F2={best_individual_f2:.3f}")
    else:
        print(f"\nH5 NOT CONFIRMED: Ensemble F2={best_ensemble_f2:.3f} <= "
              f"best individual F2={best_individual_f2:.3f}")

    print(f"\nEnsemble experiment complete -> {summary_path}")


if __name__ == "__main__":
    main()
