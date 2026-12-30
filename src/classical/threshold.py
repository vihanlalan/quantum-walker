"""
Adaptive Threshold Module — Causal Alert Generation

Replaces the fixed-margin alert system in baseline_metrics.py with
data-driven, causal (no-lookahead) threshold methods.

All methods are causal: at time t, the threshold is computed using
only information available up to t-1. This is critical for avoiding
look-ahead bias in a rolling-window research design.

Methods
-------
fixed_margin(tau_series, margin)
    Current baseline — constant threshold.

percentile_expanding(tau_series, pct=85)
    Expanding-window percentile. At window t, threshold = pct-th
    percentile of all tau values seen in windows 1..t-1.
    Requires at least 10 windows to "warm up" before firing.

rolling_zscore(tau_series, lookback=52, n_sigma=1.5)
    Fire when tau_q > mean + n_sigma * std of trailing `lookback` windows.

otsu(tau_series)
    Otsu's method: find threshold that maximises inter-class variance
    of the tau_q distribution. Non-causal (global) — use for reference only.

generate_alerts(tau_series, method, **kwargs)
    Unified interface. Returns a binary pd.Series (1 = alert, 0 = no alert).
"""

import numpy as np
import pandas as pd
from typing import Union


# ============================================================================
#  INDIVIDUAL THRESHOLD METHODS
# ============================================================================

def fixed_margin(tau_series: pd.Series,
                 margin: float,
                 direction: str = "above") -> pd.Series:
    """
    Constant threshold.
    """
    if direction == "above":
        return (tau_series > margin).astype(int)
    else:
        return (tau_series < margin).astype(int)


def percentile_expanding(tau_series: pd.Series,
                         pct: float = 85,
                         min_warmup: int = 10,
                         direction: str = "above") -> pd.Series:
    """
    Causal expanding-window percentile threshold.
    """
    alerts = pd.Series(0, index=tau_series.index)
    values = tau_series.values

    # If direction is below, flip the series and the percentile logic
    if direction == "below":
        pct = 100 - pct

    for t in range(min_warmup, len(values)):
        history   = values[:t]          # strictly causal
        threshold = np.percentile(history, pct)
        if direction == "above":
            if values[t] > threshold:
                alerts.iloc[t] = 1
        else:
            if values[t] < threshold:
                alerts.iloc[t] = 1

    return alerts


def rolling_zscore(tau_series: pd.Series,
                   lookback: int = 52,
                   n_sigma: float = 1.5,
                   direction: str = "above") -> pd.Series:
    """
    Causal rolling z-score threshold.
    """
    rolling_mean = tau_series.shift(1).rolling(lookback, min_periods=10).mean()
    rolling_std  = tau_series.shift(1).rolling(lookback, min_periods=10).std()

    if direction == "above":
        threshold = rolling_mean + n_sigma * rolling_std
        alerts    = (tau_series > threshold).astype(int)
    else:
        threshold = rolling_mean - n_sigma * rolling_std
        alerts    = (tau_series < threshold).astype(int)

    # NaN threshold during warmup → no alert
    alerts = alerts.fillna(0).astype(int)
    return alerts


def otsu(tau_series: pd.Series, direction: str = "above") -> pd.Series:
    """
    Otsu's method — optimal binary threshold by inter-class variance.
    """
    values = tau_series.values
    best_thresh = values.mean()
    best_var    = 0.0

    # Try each unique value as a candidate threshold
    thresholds = np.unique(values)
    for t in thresholds:
        w0 = np.sum(values <= t) / len(values)
        w1 = 1.0 - w0
        if w0 == 0 or w1 == 0:
            continue
        mu0 = values[values <= t].mean()
        mu1 = values[values > t].mean()
        var = w0 * w1 * (mu0 - mu1) ** 2
        if var > best_var:
            best_var    = var
            best_thresh = t

    if direction == "above":
        alerts = (tau_series > best_thresh).astype(int)
    else:
        alerts = (tau_series < best_thresh).astype(int)
    return alerts, best_thresh


# ============================================================================
#  UNIFIED INTERFACE
# ============================================================================

THRESHOLD_METHODS = {
    "fixed_margin"         : fixed_margin,
    "percentile_85"        : lambda s, dir: percentile_expanding(s, pct=85, direction=dir),
    "percentile_90"        : lambda s, dir: percentile_expanding(s, pct=90, direction=dir),
    "percentile_75"        : lambda s, dir: percentile_expanding(s, pct=75, direction=dir),
    "rolling_zscore_1_5"   : lambda s, dir: rolling_zscore(s, n_sigma=1.5, direction=dir),
    "rolling_zscore_2_0"   : lambda s, dir: rolling_zscore(s, n_sigma=2.0, direction=dir),
    "otsu"                 : lambda s, dir: otsu(s, direction=dir)[0],
}


def generate_alerts(tau_series: pd.Series,
                    method: str = "percentile_85",
                    direction: str = "above",
                    **kwargs) -> pd.Series:
    """
    Generate binary crash alerts.
    """
    if method not in THRESHOLD_METHODS and method != "fixed_margin":
        raise ValueError(
            f"Unknown threshold method: {method!r}. "
            f"Choose from: {list(THRESHOLD_METHODS.keys())}"
        )

    if method == "fixed_margin":
        margin = kwargs.get("margin")
        if margin is None:
            # Calibrate once: 25th percentile of the first 30% of windows.
            n_cal = max(int(len(tau_series) * 0.30), 10)
            margin = np.percentile(tau_series.iloc[:n_cal].dropna(), 25)
        return fixed_margin(tau_series, margin, direction=direction)

    return THRESHOLD_METHODS[method](tau_series, direction)


def compare_thresholds(tau_series: pd.Series,
                       crash_labels: pd.Series,
                       methods: list = None) -> pd.DataFrame:
    """
    Run all threshold methods and compare Precision, Recall, F1, F2.

    Parameters
    ----------
    tau_series    : pd.Series of tau_q values
    crash_labels  : pd.Series of true crash labels (0/1), aligned by date
    methods       : list of method names to compare (default: all)

    Returns
    -------
    summary : pd.DataFrame with one row per method
    """
    from sklearn.metrics import precision_score, recall_score, f1_score
    from sklearn.metrics import roc_auc_score, average_precision_score

    if methods is None:
        methods = list(THRESHOLD_METHODS.keys())

    # Align series
    common = tau_series.index.intersection(crash_labels.index)
    tau_a  = tau_series.loc[common]
    lab_a  = crash_labels.loc[common].values.astype(int)

    rows = []
    for method in methods:
        try:
            alerts = generate_alerts(tau_a, method=method)
            preds  = alerts.values.astype(int)

            # Guard: no alerts fired
            if preds.sum() == 0:
                rows.append({"method": method, "precision": 0,
                             "recall": 0, "f1": 0, "f2": 0,
                             "auc_roc": 0.5, "auc_pr": 0,
                             "n_alerts": 0})
                continue

            p  = precision_score(lab_a, preds, zero_division=0)
            r  = recall_score(lab_a, preds, zero_division=0)
            f1 = f1_score(lab_a, preds, zero_division=0)
            # F2: weights recall twice as much as precision
            f2 = (5 * p * r) / (4 * p + r + 1e-9)

            try:
                auc_roc = roc_auc_score(lab_a, tau_a.values)
            except Exception:
                auc_roc = float("nan")

            try:
                auc_pr = average_precision_score(lab_a, tau_a.values)
            except Exception:
                auc_pr = float("nan")

            rows.append({
                "method"    : method,
                "precision" : round(p, 4),
                "recall"    : round(r, 4),
                "f1"        : round(f1, 4),
                "f2"        : round(f2, 4),
                "auc_roc"   : round(auc_roc, 4),
                "auc_pr"    : round(auc_pr, 4),
                "n_alerts"  : int(preds.sum()),
            })
        except Exception as e:
            rows.append({"method": method, "error": str(e)})

    return pd.DataFrame(rows).sort_values("f2", ascending=False)
