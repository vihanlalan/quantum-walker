"""Compute every signal for every window. Usage: signals.py {nifty|sp500|legacy}

legacy = the committed 47-asset returns, used only to reproduce the old numbers.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import time
from multiprocessing import Pool

import networkx as nx
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from walks import classical_entropy, original_walk, szegedy_entropy
from src.classical.baseline_metrics import (correlation_spectral_metrics,
                                            identify_crash_periods, pmfg_spectral_gap)
from src.data_processing.pmfg_graph import build_pmfg, pmfg_transition_matrix
from src.data_processing.rmt_filter import empirical_correlation, mp_denoise

T, OFFSET = int(os.environ.get("T", 252)), int(os.environ.get("OFFSET", 0))
STEP, SEEDS, DEPTHS = 21, int(os.environ.get("SEEDS", 100)), [1, 2, 3, 5, 10]
DENOISE = os.environ.get("DENOISE", "mp")  # mp | adj (edge scaled by 1 - lambda_1/N) | none
TAG = "" if (T, OFFSET, DENOISE) == (252, 0, "mp") else f"_T{T}_o{OFFSET}_{DENOISE}"


def load(market):
    if market == "legacy":
        d = os.path.join(ROOT, "data", "processed")
        ret = pd.read_csv(f"{d}/clean_log_returns.csv", index_col=0, parse_dates=True)
        idx = pd.read_csv(f"{d}/clean_nifty_index.csv", index_col=0, parse_dates=True).squeeze()
        return ret, idx
    d = os.path.join(ROOT, "data", "benchmark")
    px = pd.read_csv(f"{d}/{market}_prices.csv", index_col=0, parse_dates=True)
    idx = pd.read_csv(f"{d}/{market}_index.csv", index_col=0, parse_dates=True).squeeze()
    return np.log(px).diff().iloc[1:], idx


def window(args):
    i, R = args
    N = R.shape[1]
    C = empirical_correlation(R)
    ev = np.linalg.eigvalsh(C)
    Cc, info = mp_denoise(C, T / N, 1 - ev[-1] / N if DENOISE == "adj" else 1.0)
    if DENOISE == "none":
        Cc = C
    G = build_pmfg(Cc, verbose=False)
    P, _ = pmfg_transition_matrix(G)
    W = np.zeros((N, N))
    for a, b, w in G.edges(data="weight"):
        W[a, b] = W[b, a] = w
    mask = (W > 0).astype(float)
    row = dict(mean_corr=np.abs(C[np.triu_indices(N, 1)]).mean(),
               tau_cl=pmfg_spectral_gap(P)["mixing_time_pmfg"],
               tau_C=correlation_spectral_metrics(Cc, N)["tau_C"],
               n_signal=info["n_signal"], n_edges=G.number_of_edges(),
               max_degree=max(dict(G.degree()).values()),
               absorption=ev[-round(N / 5):].sum() / N,
               modularity=nx.community.modularity(G, nx.community.greedy_modularity_communities(G, weight="weight")),
               path_len=nx.average_shortest_path_length(G))
    row["sz"], row["sz_uniform"] = szegedy_entropy(W)
    row["cw"], row["cw_uniform"] = classical_entropy(W)
    for name, w in (("corr", W), ("equal", mask)):
        for t, h in original_walk(w, DEPTHS).items():
            row[f"orig_{name}_t{t}"] = h
    for s in range(SEEDS):
        sp = np.logaddexp(0, 0.1 * np.random.default_rng([s, i]).standard_normal((N, N)))
        for t, h in original_walk(mask * (sp + sp.T), DEPTHS).items():
            row[f"orig_rand{s}_t{t}"] = h
        wide = np.exp(np.random.default_rng([s, i, 1]).standard_normal((N, N)))
        row[f"orig_wide{s}_t1"] = original_walk(mask * (wide + wide.T), [1])[1]
    return row


def main(market):
    t0 = time.time()
    ret, idx = load(market)
    crash = identify_crash_periods(idx)
    ends = list(range(T + OFFSET, len(ret), STEP))
    R = ret.values
    with Pool(int(os.environ.get("WORKERS", 3))) as pool:
        rows = pool.map(window, [(i, R[e - T:e]) for i, e in enumerate(ends)], chunksize=2)
    df = pd.DataFrame(rows, index=ret.index[[e - 1 for e in ends]])
    df.index.name = "date"
    df.insert(0, "crash", crash.reindex(df.index, method="nearest"))
    # Crash onset (first crash day after a non-crash day) within the next 63 trading days.
    onset = ((crash == 1) & (crash.shift(1) == 0)).astype(int).values
    pos = crash.index.get_indexer(df.index, method="nearest")
    df.insert(1, "onset63", [onset[p + 1:p + 64].max() if p + 63 < len(onset) else np.nan for p in pos])
    out = os.path.join(ROOT, "outputs", "benchmark")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, f"{market}{TAG}_signals.csv"))
    print(f"{market}: {len(df)} windows, N={R.shape[1]}, crash={df.crash.sum()}, "
          f"episodes={(df.crash.diff() == 1).sum()}, edges={sorted(df.n_edges.unique())}, "
          f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
