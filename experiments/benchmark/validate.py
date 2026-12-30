"""Check walks.py against the repo's JAX engine and against theory."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from walks import original_walk, original_walk_closed_form, szegedy_step, transition
from src.classical.baseline_metrics import pmfg_spectral_gap
from src.quantum.quantum_engine import forward_pass

rng = np.random.default_rng(0)
N = 46


def planar(rng):
    """Random maximal planar graph: insert each vertex into a random face."""
    A, faces = np.zeros((N, N)), [(0, 1, 2), (0, 1, 2)]
    A[:3, :3] = 1 - np.eye(3)
    for v in range(3, N):
        a, b, c = faces.pop(rng.integers(len(faces)))
        A[v, [a, b, c]] = A[[a, b, c], v] = 1
        faces += [(a, b, v), (a, c, v), (b, c, v)]
    return A


for _ in range(3):
    A = planar(rng)
    th = 0.1 * rng.standard_normal((N, N))
    W = A * (np.logaddexp(0, th) + np.logaddexp(0, th).T)
    mine = original_walk(W, [1, 2, 3, 5, 10])
    repo = {t: float(forward_pass(th, A, walk_steps=t)) for t in mine}
    err = max(abs(mine[t] - repo[t]) for t in mine)
    cf = abs(mine[1] - original_walk_closed_form(W))
    print("entropy by depth", {t: round(h, 4) for t, h in mine.items()},
          f"| vs JAX engine {err:.1e} | closed form {cf:.1e}")
    assert err < 1e-4 and cf < 1e-10

# Szegedy: unitary, and spectrum obeys the spectral mapping theorem (small graph).
n = 8
W = rng.random((n, n)) * (rng.random((n, n)) < .6)
W = np.triu(W, 1) + np.triu(W, 1).T + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)
Q = np.sqrt(transition(W))
U = szegedy_step(np.eye(n * n).reshape(n * n, n, n), Q).reshape(n * n, -1).T
assert np.allclose(U @ U.T, np.eye(n * n))
d = W.sum(1)
lam = np.linalg.eigvalsh(W / np.sqrt(np.outer(d, d)))
phases = np.linalg.eigvals(U).real
gap = max(np.abs(phases - l).min() for l in lam)
print(f"Szegedy step unitary; worst distance from cos(theta) to an eigenvalue of M: {gap:.1e}")
assert gap < 1e-6

# Mixing time computed from P must match the definition, M = D^-1/2 W D^-1/2.
lam2 = np.sort(lam)[-2]
tau = pmfg_spectral_gap(transition(W))["mixing_time_pmfg"]
print(f"mixing time from P {tau:.6f} vs definition {1 / (1 - abs(lam2)):.6f}")
assert abs(tau - 1 / (1 - abs(lam2))) < 1e-9
print("ALL CHECKS PASSED")
