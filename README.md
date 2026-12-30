# Quantum Walker: benchmarking a Szegedy quantum walk for market-crash detection

Stocks move together in a crash, so the shape of a stock correlation network should change too. This project tests whether a **Szegedy quantum walk** on such a network detects crashes better than simpler tools: the average correlation, matched classical random walks, and direct measures of network shape.

**Short answer: no.** We found no advantage for the quantum walk on this task, in either the Indian or the US market. This is a benchmark of an existing algorithm, simulated exactly on a classical computer. It makes no claim about quantum hardware or speed-up.

The paper describing this benchmark is in preparation and is not included in this repository.

## Results

AUC for telling crash windows from normal ones, with the crash direction fixed in advance. 0.5 is chance; below 0.5 means the signal points the wrong way.

| Signal | Nifty 50 | S&P 500 |
|---|---|---|
| Mean correlation (reference) | 0.778 | 0.619 |
| Classical mixing time | 0.795 | 0.347 |
| Classical walk entropy | 0.800 | 0.371 |
| Szegedy walk entropy | 0.159 | 0.610 |
| One-reflection walk, correlation weights | 0.355 | 0.354 |

- **Nothing adds to mean correlation.** In the pooled test, none of the four walk signals improves on it after correction for multiple testing. The Szegedy walk changes the AUC by −0.064 (p = 0.97).
- **Classical signals do not replicate.** Mixing time and classical entropy look good on the Nifty and fail on the S&P 500.
- **Same start, same ranking.** When both walks start from the uniform distribution, Szegedy and classical entropies rank windows almost identically (rank correlation at least 0.97 in all seven configurations).

Limits: the Nifty sample has only 11 crash windows from four crash onsets, both stock lists contain current index members (survivorship bias), and the test would often miss an effect of moderate size.

## How it works

1. Take daily returns of 46 stocks per market in 252-day windows, moved forward 21 days at a time.
2. Denoise each correlation matrix (Marchenko–Pastur) and keep the 132 strongest links that fit in a planar graph (PMFG).
3. Run classical and quantum walks on the graph and reduce each to one number per window.
4. Test whether that number adds to mean correlation. Significance comes from 2,000 time rotations, which preserve autocorrelation, with Holm correction.

The rules were written down before the corrected results were computed. See [PROTOCOL.md](experiments/benchmark/PROTOCOL.md), which also lists every later amendment.

## Repository layout

```text
experiments/benchmark/   Code for the paper (start here)
experiments/legacy/      Earlier trained-walk experiments, superseded
src/                     Shared library: denoising, PMFG, metrics, JAX walk engine
outputs/benchmark/       Signals, tests and reports used in the paper
outputs/ (other)         Results of the earlier experiments, superseded
data/processed*/         Data for the earlier experiments
verification/            Out-of-sample checks of the earlier experiments
configs/                 Settings for the earlier experiments
```

## Reproducing the results

Python 3.10 or newer; last run on Python 3.13 under Linux (WSL).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The computed signals are included, so the primary tests run without downloading anything:

```bash
python experiments/benchmark/validate.py      # walks vs. theory and the JAX engine
python experiments/benchmark/stats.py         # primary tests
python experiments/benchmark/walk_match.py    # Szegedy vs. classical ranking
```

Raw prices are not included. The remaining steps need them, and `download.py` fetches them from Yahoo Finance. Yahoo revises its adjusted prices, so recomputed numbers may differ slightly.

```bash
python experiments/benchmark/download.py
python experiments/benchmark/signals.py nifty        # slow; WORKERS=8 uses 8 processes
python experiments/benchmark/signals.py sp500

# Variants: window length T, grid OFFSET, DENOISE = mp | adj | none
for m in nifty sp500; do
  for v in "252 7 mp" "252 14 mp" "126 0 mp" "504 0 mp" "252 0 adj" "252 0 none"; do
    set -- $v
    SEEDS=0 T=$1 OFFSET=$2 DENOISE=$3 python experiments/benchmark/signals.py $m
  done
done

python experiments/benchmark/robustness.py
python experiments/benchmark/test_size.py
python experiments/benchmark/figures.py
```

These commands overwrite the files in `outputs/benchmark/`. Figures are written to `paper/figures/`, which git ignores.

## Earlier results are superseded

Earlier versions of this repository reported that a trained quantum walker detected crashes well (F1 0.461, AUC 0.747). **Do not cite those numbers.** They did not hold up when we re-tested them:

- The trained model used one reflection, not the two of a Szegedy walk, and one step of it reduces to a classical formula.
- The classical mixing time contained a normalisation bug, now fixed in `src/classical/baseline_metrics.py`. Files in `outputs/classical/` predate the fix.
- The walk-depth setting was not passed to the model, so the saved depth ablation did not vary depth.
- The significance tests ignored the overlap between neighbouring windows.

The old code and outputs are kept for the record in `experiments/legacy/` and `outputs/`.

## Authors

Vihan Gunjan Lalan, Hriday Manoj Patel and Narendra Shekokar, Dwarkadas J. Sanghvi College of Engineering, Mumbai.

## Key references

- M. Szegedy, "Quantum speed-up of Markov chain based algorithms," FOCS 2004.
- M. Tumminello et al., "A tool for filtering information in complex systems," PNAS 2005 (PMFG).
- L. Laloux et al., "Noise dressing of financial correlation matrices," Phys. Rev. Lett. 1999.
