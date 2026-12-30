"""
Marchenko-Pastur Denoising and Empirical Correlation Filters
"""

import numpy as np
from scipy import linalg


# ─── Empirical Correlation ───────────────────────────────────────────────────

def empirical_correlation(R: np.ndarray) -> np.ndarray:
    """
    Compute sample correlation matrix from (T × N) return matrix.
    Demean → covariance → standardise → clip → force diagonal=1.
    """
    T, N = R.shape
    Rc = R - R.mean(axis=0)
    cov = (Rc.T @ Rc) / (T - 1)
    sd = np.sqrt(np.diag(cov))
    sd[sd < 1e-12] = 1.0
    C = cov / np.outer(sd, sd)
    np.fill_diagonal(C, 1.0)
    return np.clip(C, -1.0, 1.0)


# ─── Marchenko-Pastur Denoising ─────────────────────────────────────────────

def mp_denoise(C: np.ndarray, Q: float, sigma2: float = 1.0) -> tuple:
    """
    Marchenko-Pastur eigenvalue clipping.

    1. Decompose C = V Λ Vᵀ
    2. MP upper edge: λ+ = (1 + 1/√Q)²
    3. Clip noise eigenvalues (≤ λ+) to their mean
    4. Reconstruct, re-normalise diagonal, project PSD

    Parameters
    ----------
    C : (N, N) symmetric correlation matrix
    Q : ratio T/N (number of observations / number of assets)
    sigma2 : noise variance that scales the edge

    Returns
    -------
    C_clean : (N, N) denoised correlation matrix (PSD)
    info    : dict with MP diagnostics
    """
    N = C.shape[0]
    ev, evec = linalg.eigh(C)
    ev   = np.real(ev)
    evec = np.real(evec)

    lambda_plus = sigma2 * (1.0 + np.sqrt(1.0 / Q)) ** 2

    noise_mask = ev <= lambda_plus
    n_noise  = int(noise_mask.sum())
    n_signal = N - n_noise
    mu_noise = ev[noise_mask].mean() if n_noise > 0 else 0.0

    ev_clean = ev.copy()
    ev_clean[noise_mask] = mu_noise

    # Reconstruct and symmetrise
    C_clean = evec @ np.diag(ev_clean) @ evec.T
    C_clean = 0.5 * (C_clean + C_clean.T)

    # Re-normalise diagonal to 1
    d = np.sqrt(np.abs(np.diag(C_clean)))
    d[d < 1e-12] = 1.0
    C_clean /= np.outer(d, d)
    np.fill_diagonal(C_clean, 1.0)
    C_clean = np.clip(C_clean, -1.0, 1.0)

    # PSD projection: shift so min eigenvalue ≥ 0
    min_ev = linalg.eigvalsh(C_clean).min()
    if min_ev < 0.0:
        C_clean += (-min_ev + 1e-9) * np.eye(N)

    info = dict(
        lambda_plus    = float(lambda_plus),
        n_noise        = n_noise,
        n_signal       = n_signal,
        noise_fraction = n_noise / N,
        mu_noise       = float(mu_noise),
        trace_original = float(ev.sum()),
        trace_clean    = float(ev_clean.sum()),
        trace_delta    = abs(float(ev.sum()) - float(ev_clean.sum())),
        min_ev_clean   = float(linalg.eigvalsh(C_clean).min()),
    )
    return C_clean, info