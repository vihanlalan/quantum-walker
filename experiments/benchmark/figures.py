"""Paper figures (IEEE column widths), drawn only from outputs/benchmark and data/benchmark."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

import stats as S
from signals import load
from src.data_processing.pmfg_graph import build_pmfg
from src.data_processing.rmt_filter import empirical_correlation, mp_denoise

FIG = os.path.join(S.ROOT, "paper", "figures")
INK, SUB, GRID = "#191919", "#666666", "#e4e4e4"
COL = {"nifty": "#257de0", "sp500": "#f47230"}
NAME = {"nifty": "Nifty 50", "sp500": "S&P 500"}
MK = {"nifty": "o", "sp500": "s"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.edgecolor": SUB, "axes.linewidth": .6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": SUB, "ytick.color": SUB, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.frameon": False, "legend.fontsize": 7.5, "pdf.fonttype": 42,
})


def save(f, n):
    for ext in ("pdf", "png"):
        f.savefig(f"{FIG}/{n}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.02)
    plt.close(f)


def auc_forest():
    d = pd.read_csv(f"{S.OUT}/auc_ci.csv")
    rows = [("mean_corr", "Mean correlation"), ("tau_cl", "Classical mixing time"),
            ("cw", "Classical walk entropy"), ("sz", "Szegedy walk entropy"),
            ("orig_equal_t1", "One-reflection walk,\nequal weights"),
            ("orig_corr_t1", "One-reflection walk,\ncorrelation weights")]
    f, ax = plt.subplots(figsize=(3.45, 2.7))
    ax.axvline(.5, color=SUB, lw=1, ls=(0, (6, 4)), zorder=1)
    for m, dy in (("nifty", -.16), ("sp500", .16)):
        e = d[d.market == m].set_index("signal").loc[[r[0] for r in rows]]
        y = np.arange(len(rows)) + dy
        ax.hlines(y, e.lo, e.hi, color=COL[m], lw=1.4, zorder=2)
        ax.plot(e.auc, y, MK[m], color=COL[m], ms=6, mec="white", mew=.8, label=NAME[m], zorder=3)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("AUC, 95% interval (dashed: chance)")
    ax.tick_params(length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(.4, 1.0), ncol=2, handletextpad=.2)
    save(f, "auc_forest")


def depth():
    f, ax = plt.subplots(figsize=(3.45, 1.9))
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.set_axisbelow(True)
    ax.axhline(.5, color=SUB, lw=1, ls=(0, (6, 4)), zorder=1)
    x = [1, 2, 3, 5, 10]
    for m in COL:
        d = pd.read_csv(f"{S.OUT}/{m}_signals.csv", index_col=0)
        a = np.array([[S.auc(d.crash.values, d[f"orig_rand{s}_t{t}"].values) for t in x] for s in range(100)])
        ax.fill_between(x, *np.quantile(a, [.025, .975], axis=0), color=COL[m], alpha=.15, lw=0)
        ax.plot(x, np.median(a, 0), "-" + MK[m], color=COL[m], lw=1.6, ms=6, mec="white", mew=.8, label=NAME[m])
    ax.set_xticks(x)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Walk depth $t$ (steps)")
    ax.set_ylabel("AUC (100 random seeds)")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2)
    save(f, "depth")


def timeline():
    f, axs = plt.subplots(2, 1, figsize=(7.1, 2.9), gridspec_kw=dict(hspace=.42))
    for ax, m in zip(axs, COL):
        d = pd.read_csv(f"{S.OUT}/{m}_signals.csv", index_col=0, parse_dates=True)
        c = d.crash.values
        st, en = np.flatnonzero(np.diff(np.r_[0, c]) == 1), np.flatnonzero(np.diff(np.r_[c, 0]) == -1)
        for i, (a, b) in enumerate(zip(st, en)):
            ax.axvspan(d.index[a] - pd.Timedelta(days=10), d.index[b] + pd.Timedelta(days=10), color="#d9d9d9",
                       lw=0, zorder=0, label="Crash window" if i == 0 else None)
        ax.plot(d.index, d.tau_cl, color=COL[m], lw=1.3, label="Mixing time")
        o = d[d.n_signal == 1]
        ax.plot(o.index, o.tau_cl, "o", color=INK, ms=3.2, mec="white", mew=.4, label="Single-factor window")
        ax.set_ylim(0, None)
        ax.set_xlim(d.index[0], d.index[-1])
        ax.set_ylabel(r"$\tau_{\mathrm{cl}}$")
        ax.set_title(NAME[m], loc="left", fontsize=8.5, pad=3)
        ax.legend(loc="lower right", bbox_to_anchor=(1, .98), ncol=3, columnspacing=1.2, handlelength=1.4)
    save(f, "timeline")


def graphs():
    """Nifty graph in the median single-factor window and the next multi-factor window after it."""
    d = pd.read_csv(f"{S.OUT}/nifty_signals.csv", index_col=0, parse_dates=True)
    one = np.flatnonzero(d.n_signal == 1)
    a = one[len(one) // 2]
    b = a + np.flatnonzero(d.n_signal.values[a:] >= 3)[0]
    R = load("nifty")[0]
    f, axs = plt.subplots(1, 2, figsize=(3.45, 1.75), gridspec_kw=dict(wspace=.02))
    for ax, i, t in zip(axs, (a, b), ("(a) one factor", "(b) several factors")):
        p = R.index.get_loc(d.index[i])
        W = R.iloc[p - 251:p + 1].values
        G = build_pmfg(mp_denoise(empirical_correlation(W), 252 / W.shape[1])[0], verbose=False)
        deg = np.array([G.degree(n) for n in G])
        assert deg.max() == d.max_degree.iloc[i]
        pos = nx.kamada_kawai_layout(G, weight=None)
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#b5b5b5", width=.4)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=6 + 2.2 * deg, node_color=COL["nifty"],
                               edgecolors="white", linewidths=.5)
        ax.set_axis_off()
        ax.set_title(f"{t}, {d.index[i]:%b %Y}\nmax degree {deg.max()}, "
                     rf"$\tau_{{\mathrm{{cl}}}}={d.tau_cl.iloc[i]:.1f}$", fontsize=7.5, pad=2)
        print("graph", t, d.index[i].date(), "factors", d.n_signal.iloc[i], "max degree", deg.max())
    save(f, "graphs")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    for n in sys.argv[1:] or ["auc_forest", "depth", "timeline", "graphs"]:
        globals()[n]()
