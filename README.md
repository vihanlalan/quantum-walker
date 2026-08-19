# Quantum Walker — End-to-End Differentiable QML for Market Crash Detection

> **Thesis:** Systemic market crashes are not exogenous price shocks — they are **endogenous topological phase transitions**. This framework detects the structural preconditions of a crash by measuring the collapse of a financial graph's mixing time using a parameterized Szegedy quantum walk.

**Status:** Programmatic codebase and experiment execution complete. Generating final statistics and figures for paper publication.

---

## Results at a Glance

Our empirical evaluation on the Nifty 50 universe (2010–2025) across 7 historical crisis events yields the following key metrics for crash-regime discrimination:

| Model | Precision | Recall | F1 Score | AUC-ROC | Cohen's d |
|---|---|---|---|---|---|
| Classical Walker (PMFG mixing time) | 0.108 | 0.769 | 0.190 | 0.745 | — |
| **Quantum Szegedy Walker (K*=5)** | 0.461 | 0.461 | 0.461 | 0.747 | **0.69** (p=0.009) |
| Ensemble (Logical OR) | 0.357 | 0.384 | 0.370 | — | — |

> **Key Finding:** The optimal Quantum Walker achieves an F1 of 0.461 using a highly efficient training budget (K=5 steps) and maintaining warm-start memory across rolling windows. The architecture encodes strong inductive biases for market topology, significantly outperforming a randomized null distribution (p=0.005, permutation test).

---

## Architecture Overview

```text
┌─────────────────────────────────────────────────────────────────┐
│                    QUANTUM WALKER PIPELINE                       │
│                                                                  │
│  Phase 1 (Classical)          Phase 2 (Quantum)                  │
│  ─────────────────            ────────────────                   │
│  yfinance OHLCV data    →     Binary PMFG Mask (frozen)          │
│  Marchenko-Pastur denoise →   Trainable Θ (continuous weights)   │
│  PMFG Graph (planar)    →     Szegedy Walk |Ψ⟩ in 4096-d space  │
│  Spectral τ_classical   →     Quantum τ_q (Shannon entropy)      │
│                               ↓                                  │
│                          Contrastive Margin Loss                 │
│                          JAX autograd ∂L/∂Θ                      │
│                          Adam optimizer (warm-start)             │
└─────────────────────────────────────────────────────────────────┘
```

### The Topological Phase Transition Hypothesis

- **Healthy market:** Assets cluster into distinct sectors (Tech, Finance, Healthcare). The PMFG is heterogeneous. The quantum walker gets *trapped* in sectors → **low entropy τ_q**.
- **Crisis state:** Sector boundaries dissolve into global synchronization. The PMFG becomes homogeneous. The walker *spreads freely* → **high entropy τ_q**.

By training Θ to push τ_q *low for healthy* and *high for crash* windows, the model learns the edge-weight signatures of systemic risk buildup.

---

## Project Structure

```text
quantum-walker/
├── data/
│   ├── raw/                        # (gitignored) raw yfinance downloads
│   └── processed/                  # Phase 1 outputs (committed)
│       ├── clean_log_returns.csv   # 3762 days × 47 Nifty 50 assets
│       ├── clean_crash_labels.csv  # Binary crash labels (7.1% positive rate)
│       ├── clean_nifty_index.csv   # ^NSEI index prices
│       ├── clean_metadata.csv      # Rolling MP parameters
│       └── clean_ticker_audit.csv  # Ticker inclusion/exclusion log
│
├── src/
│   ├── data_processing/            # Data ingestion and cleaning
│   ├── classical/                  # RMT filter, PMFG graphs, classical tau
│   ├── quantum/                    # JAX-based Szegedy walker and engine
│   ├── visualization/              # Plotting for paper figures
│   └── stats/                      # Statistical hypothesis testing
│
├── experiments/                    # Execution scripts
│   ├── 01_to_05_core_ablations.py  # Core QML experiments
│   ├── 06_to_09_scale_ablations.py # Walk depth, window size, etc.
│   └── 10_generate_figures.py      # Produces all paper outputs
│
├── outputs/
│   ├── classical/                  # Phase 1 baseline results
│   ├── optimal/                    # Final optimal QML runs
│   ├── experiments/                # Ablation output directories
│   ├── figures/                    # Generated paper plots (PNGs)
│   └── stats/                      # Statistical test reports (txt/csv)
│
├── configs/                        # YAML experiment configurations
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **Windows users:** Ensure Python ≥ 3.10 and that `jaxlib` installs correctly. Use `pip install jax[cpu]` if issues arise.

### 2. Run the Full Pipeline

The project provides modular runners for all phases:

```bash
# 1. Classical PMFG baseline pipeline
python -m src.data_processing.data_pipeline
python -m src.classical.main

# 2. Optimal Quantum Walker training
python -m src.quantum.main

# 3. Ablation Experiments (e.g., training budget)
python experiments/01_ablation_train_steps.py

# 4. Generate Paper Figures & Statistics
python experiments/10_generate_figures.py
```

All figures and hypothesis tests will be placed in `outputs/figures/` and `outputs/stats/`.

---

## Technical Highlights

1. **Differentiable Bridge:** Phase 1 hands off the *binary adjacency mask* of the PMFG. Phase 2 applies *continuous trainable weights* Θ on this mask. This allows JAX autograd to flow without breaking on discrete graph-theoretic planarity checks.
2. **Qubit Mapping:** 47 assets are mapped to a bipartite Hilbert space of 4096 states (two 6-qubit registers), natively scaling as $O(\log N)$.
3. **Pareto Optimization (K*=5):** Ablation shows that maximum F1 efficiency and warm-start topological memory stability are achieved with only 5 training steps per window. Overtraining destroys cross-window memory.
4. **Pure JAX Implementation:** Built natively in JAX for CPU acceleration, avoiding the immense gate overhead of PQC circuit simulators for state preparation.

---

## Requirements

See [requirements.txt](requirements.txt). Core dependencies:

```text
numpy, pandas, scipy, networkx    # Classical pipeline
yfinance, scikit-learn            # Data & metrics
matplotlib                        # Visualization
jax, jaxlib, optax                # Quantum autograd engine
```

---

## Citation & Theory

This framework builds upon and fuses:
- Szegedy (2004) — *Quantum speed-up of Markov chain based algorithms*
- Marchenko & Pastur (1967) — *Distribution of eigenvalues for some sets of random matrices*
- Mantegna (1999) — *Hierarchical structure in financial markets* (PMFG)
