"""Untrained walks on a masked, weighted graph (NumPy)."""
import numpy as np


def transition(W):
    return W / W.sum(1, keepdims=True)


def entropy(p):
    """Shannon entropy over the last axis."""
    p = p / p.sum(-1, keepdims=True)
    return -np.sum(np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0), axis=-1)


def original_walk(W, depths):
    """Repo's walk: psi -> (2|psi0><psi0| - I) SWAP psi, from psi0. Entropy per depth."""
    psi0 = np.sqrt(transition(W) / len(W))
    psi, out = psi0, {}
    for t in range(1, max(depths) + 1):
        s = psi.T
        psi = 2 * np.sum(psi0 * s) * psi0 - s
        if t in depths:
            out[t] = float(entropy((psi ** 2).sum(1)))
    return out


def original_walk_closed_form(W):
    """Depth-1 marginal: p_i = [4c^2 - 4c (M1)_i + (P^T 1)_i] / N, c = 1'M1/N."""
    d = W.sum(1)
    m = (W / np.sqrt(np.outer(d, d))).sum(1)
    c = m.mean()
    return float(entropy((4 * c * c - 4 * c * m + transition(W).sum(0)) / len(W)))


def szegedy_step(X, A):
    """U = S(2 Pi - I); A = sqrt(P); X[..., j, k] are amplitudes of |j>|k>."""
    a = (X * A).sum(-1, keepdims=True)
    return np.swapaxes(2 * a * A - X, -1, -2)


def szegedy_entropy(W, T=10):
    """Mean entropy over steps 1..T: (averaged over start vertices, uniform start)."""
    A = np.sqrt(transition(W))
    N = len(W)
    X = np.zeros((N + 1, N, N))
    X[np.arange(N), np.arange(N)] = A
    X[N] = A / np.sqrt(N)
    h = np.zeros(N + 1)
    for _ in range(T):
        X = szegedy_step(X, A)
        h += entropy((X ** 2).sum(-1)) / T
    return float(h[:N].mean()), float(h[N])


def classical_entropy(W, T=10):
    """Same readout for the classical walk p -> pP."""
    P = transition(W)
    N = len(W)
    p = np.vstack([np.eye(N), np.full(N, 1 / N)])
    h = np.zeros(N + 1)
    for _ in range(T):
        p = p @ P
        h += entropy(p) / T
    return float(h[:N].mean()), float(h[N])
