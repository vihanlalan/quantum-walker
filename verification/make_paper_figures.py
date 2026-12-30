"""
Generate light-themed, journal-appropriate figures for the paper directly
from verified real data (extended results CSVs + the numbers already
cross-checked against the repo's output CSVs and the paper text).
Nothing here is synthetic; the PMFG snapshots are built from the real
data pipeline at two real dates.
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGDIR = os.path.join(ROOT, "paper", "archive", "original", "figures")
os.makedirs(FIGDIR, exist_ok=True)
VERIFY_DIR = os.path.join(ROOT, "data", "processed_verify")

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#111111",
    "text.color": "#111111",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

ORIGINAL_END = pd.Timestamp("2025-03-31")

def identify_crash_periods(spx, drawdown_threshold=0.15, peak_window=252):
    if isinstance(spx, pd.DataFrame):
        spx = spx.squeeze()
    rolling_peak = spx.rolling(peak_window, min_periods=1).max()
    drawdown = (spx - rolling_peak) / rolling_peak
    return (drawdown < -drawdown_threshold).astype(int)

# ═══════════════════════════════════════════════════════════════════════
# FIGURE 1: Combined time series with in-sample / out-of-sample split
# ═══════════════════════════════════════════════════════════════════════

def fig1_timeseries():
    classical = pd.read_csv(os.path.join(VERIFY_DIR, "classical_results_extended.csv"), index_col=0, parse_dates=True)
    quantum = pd.read_csv(os.path.join(VERIFY_DIR, "quantum_results_extended.csv"), index_col=0, parse_dates=True)
    nifty = pd.read_csv(os.path.join(VERIFY_DIR, "clean_nifty_index.csv"), index_col=0, parse_dates=True).squeeze()

    idx_a = nifty.reindex(classical.index, method="nearest")
    crash = identify_crash_periods(idx_a)

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True,
                              gridspec_kw=dict(hspace=0.12, height_ratios=[1.1, 1, 1]))

    # shade crash periods + out-of-sample region
    for ax in axes:
        in_crash = False
        for dt, val in crash.items():
            if val == 1 and not in_crash:
                cs = dt; in_crash = True
            elif val == 0 and in_crash:
                ax.axvspan(cs, dt, color="#e05a5a", alpha=0.15, zorder=0)
                in_crash = False
        if in_crash:
            ax.axvspan(cs, crash.index[-1], color="#e05a5a", alpha=0.15, zorder=0)
        ax.axvspan(ORIGINAL_END, classical.index[-1], color="#4a7fd6", alpha=0.08, zorder=0)
        ax.axvline(ORIGINAL_END, color="#4a7fd6", lw=1.0, ls="--", alpha=0.7)

    ax = axes[0]
    ax.plot(idx_a.index, idx_a.values, color="#2456a8", lw=1.2)
    ax.fill_between(idx_a.index, idx_a.values, idx_a.min(), color="#2456a8", alpha=0.08)
    ax.set_ylabel("Nifty 50 index")
    ax.set_title("(a) Nifty 50 index level, 2010–2026", fontsize=10, loc="left")

    ax = axes[1]
    tau_cl = classical["mixing_time_pmfg"].clip(upper=classical["mixing_time_pmfg"].quantile(0.995))
    ax.plot(tau_cl.index, tau_cl.values, color="#c0392b", lw=1.1)
    ax.axhline(2.520240, color="#c0392b", lw=0.8, ls=":", alpha=0.7, label=r"fixed alert threshold")
    ax.set_ylabel(r"$\tau_{\mathrm{cl}}$")
    ax.set_title(r"(b) Classical PMFG mixing time $\tau_{\mathrm{cl}}$ [$\downarrow$ = crash signal]", fontsize=10, loc="left")
    ax.legend(loc="upper left", fontsize=8, frameon=False)

    ax = axes[2]
    tau_q = quantum["tau_q"]
    ax.plot(tau_q.index, tau_q.values, color="#7b3fa0", lw=1.1)
    ax.set_ylabel(r"$\tau_q$")
    ax.set_title(r"(c) Quantum walker entropy $\tau_q$, $K^*=5$ [$\uparrow$ = crash signal]", fontsize=10, loc="left")

    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlim(classical.index[0], classical.index[-1])

    handles = [
        plt.Rectangle((0, 0), 1, 1, color="#e05a5a", alpha=0.15, label=r"Crash period ($\geq$15% drawdown)"),
        plt.Rectangle((0, 0), 1, 1, color="#4a7fd6", alpha=0.15, label="Out-of-sample extension (Apr 2025–Aug 2026)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=9)

    fig.suptitle("Classical and quantum mixing-time signals, with the genuinely unseen\nout-of-sample verification window shaded blue", fontsize=11, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig1_timeseries.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1_timeseries.png")

# ═══════════════════════════════════════════════════════════════════════
# FIGURE 2: Benchmark comparison bar chart (all models, real numbers)
# ═══════════════════════════════════════════════════════════════════════

def fig2_benchmarks():
    models = [
        "Classical\nwalker",
        "Quantum\n(default $K$=20)",
        "Quantum\n($K^*$=5)",
        "Quantum\n($K$=0, H4)",
        "Ensemble\n(OR)",
        "Mean\ncorrelation",
        "India\nVIX",
        "LSTM",
    ]
    precision = [0.286, 0.090, 0.462, np.nan, 0.357, 0.229, 0.437, 0.042]
    recall    = [0.308, 1.000, 0.462, np.nan, 0.385, 0.615, 0.521, 0.636]
    f1        = [0.296, 0.165, 0.462, np.nan, 0.370, 0.333, 0.475, 0.080]
    auc       = [0.739, 0.506, 0.748, 0.698, 0.663, 0.851, 0.914, 0.791]

    x = np.arange(len(models))
    width = 0.2

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(x - 1.5*width, precision, width, label="Precision", color="#4a7fd6")
    ax.bar(x - 0.5*width, recall, width, label="Recall", color="#5aa469")
    ax.bar(x + 0.5*width, f1, width, label="F1", color="#e0a458")
    ax.bar(x + 1.5*width, auc, width, label="AUC-ROC", color="#c0392b")

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.legend(loc="upper left", ncol=4, frameon=False, fontsize=9)
    ax.set_title("Benchmark comparison across all models evaluated in this study\n"
                  "(H4 = $K$=0 architecture-only; precision/recall/F1 undefined for H4's permutation-test setup)",
                  fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig2_benchmarks.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_benchmarks.png")

# ═══════════════════════════════════════════════════════════════════════
# FIGURE 3: H3 training-budget sweep
# ═══════════════════════════════════════════════════════════════════════

def fig3_trainsweep():
    K = [5, 10, 20, 50, 75, 100, 150, 200, 500]
    F1 = [0.4571, 0.1818, 0.1026, 0.0444, 0.1667, 0.4242, 0.4000, 0.4444, 0.4706]
    AUC = [0.7464, 0.5990, 0.5057, 0.4342, 0.5816, 0.7300, 0.8124, 0.8447, 0.9459]
    drift = [0.7542, 1.5039, 2.9736, 7.0873, 10.3723, 13.2816, 18.8528, 23.6817, 42.8831]

    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    ax1.plot(K, F1, "o-", color="#c0392b", label="F1")
    ax1.plot(K, AUC, "s-", color="#4a7fd6", label="AUC-ROC")
    ax1.set_xscale("log")
    ax1.set_xlabel("Training steps per window, $K$")
    ax1.set_ylabel("F1 / AUC-ROC")
    ax1.axvline(5, color="#5aa469", lw=1.2, ls="--", alpha=0.8)
    ax1.text(5.3, 0.05, "$K^*=5$\n(selected)", color="#5aa469", fontsize=8.5)

    ax2 = ax1.twinx()
    ax2.plot(K, drift, "^--", color="#7b3fa0", alpha=0.6, label=r"$\|\Delta\Theta\|$ (warm-start drift)")
    ax2.set_ylabel(r"Warm-start parameter drift $\|\Delta\Theta\|$", color="#7b3fa0")
    ax2.tick_params(axis="y", labelcolor="#7b3fa0")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8.5, frameon=False)
    ax1.set_title("H3: training-budget sweep is non-monotone in $K$;\n"
                   "$K^*=5$ is a Pareto choice, not the unconditional F1 maximum", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig3_trainsweep.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_trainsweep.png")

# ═══════════════════════════════════════════════════════════════════════
# FIGURE 4: Real PMFG network snapshots, healthy vs crisis window
# ═══════════════════════════════════════════════════════════════════════

def fig4_pmfg():
    import networkx as nx
    from src.data_processing.rmt_filter import empirical_correlation, mp_denoise
    from src.data_processing.pmfg_graph import build_pmfg

    log_ret = pd.read_csv(os.path.join(VERIFY_DIR, "clean_log_returns.csv"), index_col=0, parse_dates=True)
    T_WINDOW = 252
    N = log_ret.shape[1]
    Q = T_WINDOW / N

    healthy_end = pd.Timestamp("2017-09-29")   # calm window, pre-selected from the classical run's low-tau period
    crisis_end = pd.Timestamp("2020-04-24")    # COVID crash window

    def window_graph(end_date):
        pos = log_ret.index.get_indexer([end_date], method="nearest")[0]
        R = log_ret.iloc[pos - T_WINDOW: pos].values
        C_emp = empirical_correlation(R)
        C_clean, _ = mp_denoise(C_emp, Q)
        G = build_pmfg(C_clean, verbose=False)
        return G, log_ret.index[pos]

    G_healthy, d_healthy = window_graph(healthy_end)
    G_crisis, d_crisis = window_graph(crisis_end)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, G, date, title in [
        (axes[0], G_healthy, d_healthy, "(a) Calm window"),
        (axes[1], G_crisis, d_crisis, "(b) COVID-19 crash window"),
    ]:
        pos = nx.spring_layout(G, seed=7, k=0.5)
        deg = dict(G.degree())
        node_sizes = [80 + 40 * deg[n] for n in G.nodes()]
        weights = [abs(G[u][v].get("weight", 0.3)) for u, v in G.edges()]
        nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.35, width=[1.5 * w for w in weights], edge_color="#666666")
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_sizes, node_color="#4a7fd6", edgecolors="#22335a", linewidths=0.6)
        ax.set_title(f"{title}\n(window ending {date.date()})", fontsize=10)
        ax.set_axis_off()

    fig.suptitle("PMFG topology, 47-asset Nifty 50 universe: a calm 2017 window\n"
                  "vs. the March–April 2020 COVID-19 crash window", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig4_pmfg.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved fig4_pmfg.png (healthy={d_healthy.date()}, crisis={d_crisis.date()}, "
          f"healthy_edges={G_healthy.number_of_edges()}, crisis_edges={G_crisis.number_of_edges()})")

if __name__ == "__main__":
    fig1_timeseries()
    fig2_benchmarks()
    fig3_trainsweep()
    fig4_pmfg()
    print("All figures generated.")
