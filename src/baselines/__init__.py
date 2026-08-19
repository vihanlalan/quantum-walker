"""
Baseline Models for Crash Prediction

Provides classical and deep learning baselines to benchmark against the
Quantum Szegedy Walker.
"""

from .correlation_baseline import run_correlation_baseline
from .vix_baseline import run_vix_baseline
from .lstm_baseline import run_lstm_baseline

__all__ = [
    "run_correlation_baseline",
    "run_vix_baseline",
    "run_lstm_baseline",
]
