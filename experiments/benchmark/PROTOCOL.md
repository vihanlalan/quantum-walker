# Protocol for the corrected experiments

Written before any corrected result was computed. Later changes go under "Amendments".

**Question.** Does either network walker add crash information beyond mean correlation?

## Data
- Nifty 50: the repo's ticker list, 2010-01 to 2026-12. S&P 500: current S&P 100 members, 2000-01 to 2026-12.
- Keep stocks priced within the first 5 days with at least 99% coverage; fill gaps from the past only.
- S&P: keep the 46 with the highest median dollar volume in 2000, to match the Nifty count.
- Known limitation: both lists are current members (survivorship bias).

## Windows and labels
- 252-day windows, step 21, dated by their last day.
- One label: index more than 15% below its trailing 252-day peak, computed on daily data, read on the window's last day.

## Signals (direction fixed: which way means crash)
- Reference: mean absolute pairwise correlation, raw matrix (high).
- Classical mixing time 1/(1-|lambda2|) on the PMFG (low).
- Original one-reflection walk, untrained entropy (high): 100 random seeds, equal weights, |C| weights; depth 1, 2, 3, 5, 10.
- Two-reflection Szegedy walk on |C| weights (high): entropy of the vertex distribution, averaged over
  steps 1-10 and all starting vertices. Same readout for the classical walk as its control.
  A uniform start is reported as secondary.

## Primary tests (four signals)
Classical mixing time; original walk with |C| weights at depth 1; Szegedy walk; its classical control.
- Statistic: gain in AUC (mean of the two within-market AUCs) of a logistic model with mean correlation + signal over mean correlation alone. Inputs are standardised within market; each market has an intercept.
- Null: rotate the signal in time, independently per market, 2,000 times. This keeps its autocorrelation.
- "Adds value" means: gain > 0, coefficient in the expected direction, Holm-adjusted p < 0.05.
- Robustness: the same gain with whole crash episodes held out.

## Secondary
- Each signal's own AUC, with p-values from rotating the labels; Nifty and S&P separately.
- H4: untrained original walk vs. the rotation null, across 100 seeds.
- Does the mixing-time floor coincide with windows that have a single eigenvalue above the noise edge?
- Early warning: among non-crash windows, does the signal rank those with a crash starting in the next 63 days?

No tuning after results are seen.

## Amendments
1. (Before any results) Nifty starts 2010-01-08. Yahoo repeats a stale NESTLEIND price on
   2010-01-04..07, creating a false -76% one-day return.
2. (After the main results, before running these) Robustness checks, all exploratory. They cannot
   change the primary verdict; every variant is reported.
   - Window grid shifted by 7 and 14 days; window length 126 and 504 days.
   - Crash threshold 10% and 20%.
   - S&P 500 restricted to Nifty's period (from 2011), to separate market from period.
   - Reversal test: Nifty AUC minus S&P AUC, null from rotating labels in both markets, two-sided.
   - Block-bootstrap 95% intervals (blocks of 12 windows, about one year) for each AUC.
   - Primary signals without single-factor windows.
3. (2026-12-30, after an internal review that had already seen the main results; written before the runs below)
   - Bug fix: `pmfg_spectral_gap` used (P+P^T)/2 instead of the defined M. All mixing times are recomputed.
     A quick check during the review had already shown main AUCs .795 / .347, and .85 / .34 with no
     denoising. All other primary signals are unaffected.
   - Everything below is post hoc and exploratory. It cannot change the primary verdict. All is reported.
   - Denoising variants: none; Marchenko-Pastur edge scaled by 1 - lambda_1/N ("adj").
   - Uniform-start entropies (secondary in the original protocol) and held-out gains are now reported.
   - Market-specific test: separate coefficients per market; statistic is the mean of the two
     within-market gains; the sign must be as expected in both markets.
   - Transfer: fit on one market, score the gain on the other.
   - Comparison indicators, crash direction fixed here: absorption ratio, top N/5 eigenvalues (high);
     modularity, greedy (low); average path length, unweighted (low); tau_C = N/lambda_2 of the
     denoised matrix, the repo's earlier indicator (high; its AUC was already known).
   - One-reflection walk with widely spread random weights (log-normal, sigma 1), 100 seeds.
   - Power: a rotated walk entropy with a planted shift of delta standard deviations in crash windows.
   - Robustness p-values now use 2,000 rotations (previously 500).
4. (2026-12-30, after all results above) The paper is presented as a benchmark of the Szegedy walk. The four
   primary signals and the verdict do not change. Added, exploratory: rank correlation between Szegedy and
   classical entropies with the same start, in every signal set (`walk_match.py`).
