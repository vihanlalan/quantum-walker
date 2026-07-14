"""
Planar Maximally Filtered Graph (PMFG) Construction
"""

import time
import numpy as np
import networkx as nx


# ─── PMFG Construction ──────────────────────────────────────────────────────

def build_pmfg(corr_matrix: np.ndarray, verbose: bool = True) -> nx.Graph:
    """
    Construct the Planar Maximally Filtered Graph (PMFG).

    Greedy algorithm: add edges by descending |correlation| if the graph
    remains planar.  Stops at 3(N-2) edges.

    Parameters
    ----------
    corr_matrix : (N, N) symmetric MP-denoised correlation matrix
    verbose     : print progress

    Returns
    -------
    G : nx.Graph with N nodes and 3(N-2) edges
        Edge attributes: 'weight' = |corr|, 'corr' = signed correlation
    """
    N = corr_matrix.shape[0]
    max_edges = 3 * (N - 2)

    # Vectorised edge extraction and sorting
    rows, cols = np.triu_indices(N, k=1)
    abs_corr    = np.abs(corr_matrix[rows, cols])
    signed_corr = corr_matrix[rows, cols]

    order = np.argsort(-abs_corr)
    rows, cols       = rows[order], cols[order]
    abs_corr         = abs_corr[order]
    signed_corr      = signed_corr[order]
    n_candidates     = len(rows)

    if verbose:
        print(f"  [PMFG] N={N}, max_edges={max_edges}, "
              f"candidate_edges={n_candidates}")

    G = nx.Graph()
    G.add_nodes_from(range(N))

    t0 = time.time()
    added = checked = 0

    for idx in range(n_candidates):
        if added >= max_edges:
            break
        i, j = int(rows[idx]), int(cols[idx])
        ac, sc = float(abs_corr[idx]), float(signed_corr[idx])
        checked += 1

        G.add_edge(i, j, weight=ac, corr=sc)
        if nx.check_planarity(G)[0]:
            added += 1
            if verbose and added % 50 == 0:
                print(f"    edges: {added}/{max_edges} "
                      f"(checked {checked}, {time.time()-t0:.1f}s)")
        else:
            G.remove_edge(i, j)

    if verbose:
        print(f"  [PMFG] Complete: {added} edges in {time.time()-t0:.1f}s "
              f"(checked {checked} candidates)")
    return G


# ─── Transition Matrix ──────────────────────────────────────────────────────

def pmfg_transition_matrix(G: nx.Graph) -> tuple:
    """
    Build a row-stochastic transition matrix from the PMFG graph.

    P_ij = w_ij / Σ_k w_ik   for edges (i,j) in G
    P_ij = 0                   if (i,j) not in G

    Returns
    -------
    P    : (N, N) row-stochastic transition matrix
    info : dict with graph statistics
    """
    N = G.number_of_nodes()
    A = np.zeros((N, N))
    for i, j, data in G.edges(data=True):
        w = data.get('weight', 1.0)
        A[i, j] = A[j, i] = w

    deg = A.sum(axis=1)
    deg[deg < 1e-12] = 1e-12
    P = A / deg[:, None]

    info = dict(
        n_nodes    = N,
        n_edges    = G.number_of_edges(),
        mean_degree= 2 * G.number_of_edges() / N,
        min_degree = min(dict(G.degree()).values()) if N > 0 else 0,
        max_degree = max(dict(G.degree()).values()) if N > 0 else 0,
        density    = nx.density(G),
    )
    return P, info