"""
Classical Spectral Metrics and Benchmark Framework
"""

import numpy as np
import pandas as pd
from scipy import linalg
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score,
)

# ─── Spectral Gap Math ──────────────────────────────────────────────────────

def pmfg_spectral_gap(P: np.ndarray) -> dict:
    """
    Compute spectral gap and mixing time from the PMFG transition matrix.

    Uses the symmetric normalised form M = D^{-1/2} W D^{-1/2} for
    guaranteed real eigenvalues.

    Spectral gap:  Δ = 1 - |λ₂(M)/λ₁(M)|
    Mixing time:   τ = 1/Δ   (up to log factors)

    Hypothesis: τ DECREASES during crashes on PMFG
      • Normal: heterogeneous graph → slow mixing → high τ
      • Crisis: homogeneous graph   → fast mixing → low τ
    """
    N = P.shape[0]

    # Recover weighted adjacency from transition matrix
    A = P * (P.sum(axis=1))[:, None]
    A = 0.5 * (A + A.T)
    np.fill_diagonal(A, 0.0)

    deg = A.sum(axis=1)
    deg[deg < 1e-12] = 1.0
    d_inv_sqrt = 1.0 / np.sqrt(deg)
    M_sym = A * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]

    ev = np.sort(np.real(linalg.eigvalsh(M_sym)))[::-1]   # descending

    lam1 = float(ev[0])
    lam2 = float(ev[1]) if len(ev) > 1 else 0.0

    gap = 1.0 - abs(lam2 / lam1) if abs(lam1) > 1e-10 else 0.0
    tau = 1.0 / gap if gap > 1e-10 else 1e8

    return dict(
        lambda1_pmfg     = lam1,
        lambda2_pmfg     = lam2,
        spectral_gap_pmfg= gap,
        mixing_time_pmfg = tau,
    )

def correlation_spectral_metrics(C_clean: np.ndarray, N: int) -> dict:
    """
    Spectral gap from the cleaned correlation matrix (reference).
    Δ_C = λ₂(C)/N,  τ_C = N/λ₂(C)
    NOTE: τ_C INCREASES during crashes (opposite to PMFG τ).
    """
    ev = np.sort(np.real(linalg.eigvalsh(C_clean)))[::-1]
    lam1 = float(ev[0])
    lam2 = float(ev[1])
    return dict(
        lambda1_C = lam1,
        lambda2_C = lam2,
        delta_C   = lam2 / N,
        tau_C     = N / lam2 if lam2 > 1e-10 else 1e8,
    )


# ─── Benchmark Framework ────────────────────────────────────────────────────

def identify_crash_periods(
    spx,
    drawdown_threshold: float = 0.15,
    peak_window: int = 252,
) -> pd.Series:
    """
    Label each trading day as crash (1) or normal (0).
    A crash period starts when drawdown from rolling peak exceeds
    the threshold and ends when the index recovers.
    """
    if isinstance(spx, pd.DataFrame):
        spx = spx.squeeze()
    rolling_peak = spx.rolling(peak_window, min_periods=1).max()
    drawdown = (spx - rolling_peak) / rolling_peak
    is_crash = (drawdown < -drawdown_threshold).astype(int)
    return is_crash

def generate_alerts(
    mixing_time: pd.Series,
    threshold_percentile: float = 25,
    direction: str = "below",
) -> tuple:
    """
    Generate binary alerts from the mixing time signal.

    For classical walker on PMFG:
      Hypothesis: mixing time DECREASES during crash
      → alert when mixing time drops BELOW a threshold
    """
    # Use first 30% of data as calibration window
    n_cal = max(int(len(mixing_time) * 0.30), 10)
    cal_data = mixing_time.iloc[:n_cal]
    threshold = np.percentile(cal_data.dropna(), threshold_percentile)

    if direction == "below":
        alerts = (mixing_time < threshold).astype(int)
    else:
        alerts = (mixing_time > threshold).astype(int)

    return alerts, threshold

def compute_lead_time(
    alerts: pd.Series,
    crash_labels: pd.Series,
) -> float:
    """
    Average number of trading days between first alert and crash onset.
    Positive = alert leads crash (good).
    Negative = alert lags crash (bad).
    """
    crash_starts = crash_labels.diff().fillna(0)
    crash_onset_dates = crash_starts[crash_starts == 1].index

    lead_times = []
    for onset in crash_onset_dates:
        window_start = onset - pd.Timedelta(days=90)
        pre_crash_alerts = alerts.loc[window_start:onset]
        alert_dates = pre_crash_alerts[pre_crash_alerts == 1].index

        if len(alert_dates) > 0:
            first_alert = alert_dates[0]
            lead_days = (onset - first_alert).days
            lead_times.append(lead_days)

    return float(np.mean(lead_times)) if lead_times else float('nan')

def compute_benchmarks(
    results: pd.DataFrame,
    spx: pd.Series,
    mixing_time_col: str = "mixing_time_pmfg",
    model_name: str = "Classical Walker",
    direction: str = "below",
) -> dict:
    """
    Full benchmark suite for a crash prediction model.
    """
    if isinstance(spx, pd.DataFrame):
        spx = spx.squeeze()

    spx_aligned = spx.reindex(results.index, method='nearest')
    crash_labels = identify_crash_periods(spx_aligned)
    mixing_time = results[mixing_time_col]

    alerts, threshold = generate_alerts(mixing_time, direction=direction)

    valid = crash_labels.notna() & alerts.notna() & mixing_time.notna()
    y_true = crash_labels[valid].values
    y_pred = alerts[valid].values

    # Handle edge case: no crashes or all crashes
    if len(np.unique(y_true)) < 2:
        return dict(
            model=model_name,
            precision=float('nan'), recall=float('nan'),
            f1=float('nan'), lead_time_days=float('nan'),
            auc_roc=float('nan'), threshold=float(threshold),
            n_alerts=int(y_pred.sum()),
            n_crash_days=int(y_true.sum()),
            n_total_days=len(y_true),
        )

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    # AUC — use negative mixing time if direction is 'below'
    if direction == "below":
        scores = -mixing_time[valid].values
    else:
        scores = mixing_time[valid].values
    auc = roc_auc_score(y_true, scores)

    lead_time = compute_lead_time(alerts, crash_labels)

    return dict(
        model=model_name,
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        lead_time_days=float(lead_time),
        auc_roc=float(auc),
        threshold=float(threshold),
        n_alerts=int(y_pred.sum()),
        n_crash_days=int(y_true.sum()),
        n_total_days=len(y_true),
    )

def print_benchmark_table(benchmarks: list) -> str:
    """Pretty-print benchmark comparison table."""
    header = (
        f"{'Model':<25} {'Precision':>9} {'Recall':>8} "
        f"{'F1':>8} {'Lead(d)':>8} {'AUC':>8} "
        f"{'Alerts':>7} {'Crashes':>8}"
    )
    sep = "─" * len(header)

    lines = ["\n" + sep, "  BENCHMARK COMPARISON", sep, header, sep]

    for b in benchmarks:
        line = (
            f"{b['model']:<25} "
            f"{b['precision']:>9.3f} "
            f"{b['recall']:>8.3f} "
            f"{b['f1']:>8.3f} "
            f"{b.get('lead_time_days', float('nan')):>8.1f} "
            f"{b['auc_roc']:>8.3f} "
            f"{b['n_alerts']:>7d} "
            f"{b['n_crash_days']:>8d}"
        )
        lines.append(line)

    lines.append(sep)
    table = "\n".join(lines)
    print(table)
    return table