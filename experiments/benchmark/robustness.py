"""Exploratory robustness checks (PROTOCOL.md, amendments 2 and 3)."""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import stats as S
from signals import load
from src.classical.baseline_metrics import identify_crash_periods

SIG = {"mean_corr": 1, **S.PRIMARY, "orig_equal_t1": 1}
rng = np.random.default_rng(7)
EXTRA = {"sz_uniform": 1, "cw_uniform": 1, "absorption": 1, "modularity": -1, "path_len": -1, "tau_C": 1}


def read(m, tag=""):
    return pd.read_csv(f"{S.OUT}/{m}{tag}_signals.csv", index_col=0, parse_dates=True)


def relabel(d, m, thr):
    c = identify_crash_periods(load(m)[1], drawdown_threshold=thr)
    return d.assign(crash=c.reindex(d.index, method="nearest").values)


def reversal(a, b, col, sign, n=2000):
    """Two-sided p for AUC(a) - AUC(b), rotating labels independently in each."""
    ya, yb, sa, sb = a.crash.values, b.crash.values, sign * a[col].values, sign * b[col].values
    obs = S.auc(ya, sa) - S.auc(yb, sb)
    na = np.array([S.auc(np.roll(ya, k), sa) for k in range(1, len(ya))])
    nb = np.array([S.auc(np.roll(yb, k), sb) for k in range(1, len(yb))])
    null = rng.choice(na, n) - rng.choice(nb, n)
    return obs, (1 + (np.abs(null - null.mean()) >= abs(obs - null.mean())).sum()) / (n + 1)


def ci(d, col, sign, n=2000, L=12):
    y, s, N = d.crash.values, sign * d[col].values, len(d)
    out = []
    while len(out) < n:
        i = ((rng.integers(0, N, N // L + 1)[:, None] + np.arange(L)) % N).ravel()[:N]
        if 0 < y[i].sum() < N:
            out.append(S.auc(y[i], s[i]))
    return np.quantile(out, [.025, .975])


def within(dfs, col, sign, seed, n=2000):
    """Separate coefficients per market: mean within-market gain; sign must be right in both."""
    r, P = np.random.default_rng(seed), [S.Pooled([d]) for d in dfs]
    x = [S.z(d[col].values) for d in dfs]
    obs = [p.gain([s]) for p, s in zip(P, x)]
    null = np.array([np.mean([p.gain([np.roll(s, r.integers(1, len(s)))])[0] for p, s in zip(P, x)])
                     for _ in range(n)])
    g = np.mean([o[0] for o in obs])
    return dict(gain=g, sign_ok=all(o[1] * sign > 0 for o in obs), p=(1 + (null >= g - 1e-12).sum()) / (n + 1))


def transfer(a, b, col):
    """Fit mean correlation + signal on a; gain in AUC over mean correlation on b."""
    X = lambda d: np.column_stack([S.z(d.mean_corr.values), S.z(d[col].values)])
    w = S.fit(np.column_stack([np.ones(len(a)), X(a)]), a.crash.values)[1:]
    return S.auc(b.crash.values, X(b) @ w) - S.auc(b.crash.values, b.mean_corr.values)


def job(a):
    kind, key, args = a
    if kind == "within":
        return kind, key, within(*args)
    dfs, col, sign, seed = args
    return kind, key, S.Pooled(dfs).test(col, sign, np.random.default_rng(seed))


def planted(a):
    """One power replicate: shift a randomly rotated walk entropy by delta s.d. in crash windows."""
    dfs, delta, seed = a
    r = np.random.default_rng(seed)
    P = S.Pooled(dfs)
    x = [S.z(S.z(np.roll(d.cw.values, r.integers(1, len(d)))) + delta * d.crash.values) for d in dfs]
    g = P.gain(x)[0]
    null = np.array([P.gain([np.roll(p, r.integers(1, len(p))) for p in x])[0] for _ in range(199)])
    return delta, g, (1 + (null >= g - 1e-12).sum()) / 200, P.score(np.concatenate(x))


def main():
    ni, sp = read("nifty"), read("sp500")
    variants = {"main": (ni, sp)}
    for t in ("T252_o0_none", "T252_o0_adj", "T252_o7_mp", "T252_o14_mp", "T126_o0_mp", "T504_o0_mp"):
        variants[t] = (read("nifty", "_" + t), read("sp500", "_" + t))
    for thr in (.10, .20):
        variants[f"crash>{thr:.0%}"] = (relabel(ni, "nifty", thr), relabel(sp, "sp500", thr))
    variants["S&P from 2011"] = (ni, sp[sp.index >= ni.index[0]])
    variants["no single-factor"] = (ni[ni.n_signal > 1], sp[sp.n_signal > 1])

    rows = []
    for v, (a, b) in variants.items():
        r = {"variant": v, "crash": f"{a.crash.sum()}/{len(a)}, {b.crash.sum()}/{len(b)}",
             "one-factor": f"{(a.n_signal == 1).sum()}, {(b.n_signal == 1).sum()}"}
        for c, s in {**SIG, **EXTRA}.items():
            r[c] = f"{S.auc(a.crash.values, s * a[c].values):.3f}/{S.auc(b.crash.values, s * b[c].values):.3f}"
        rows.append(r)
    print("== OWN AUC, Nifty/S&P")
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(f"{S.OUT}/robustness_auc.csv", index=False)

    keep = ["crash", "mean_corr", *S.PRIMARY, *EXTRA]
    jobs = [("pooled", (v, c), ([a[keep], b[keep]], c, s, k)) for k, (v, (a, b)) in enumerate(variants.items())
            for c, s in S.PRIMARY.items()]
    jobs += [("pooled", ("extra", c), ([ni[keep], sp[keep]], c, s, 90)) for c, s in EXTRA.items()]
    jobs += [("within", ("main", c), ([ni[keep], sp[keep]], c, s, 91)) for c, s in {**S.PRIMARY, **EXTRA}.items()]
    with Pool(16) as pool:
        out = pool.map(job, jobs, chunksize=1)
        pw = pool.map(planted, [([ni[["crash", "mean_corr", "cw"]], sp[["crash", "mean_corr", "cw"]]], d, [i, j])
                                for i, d in enumerate((0, .5, 1, 1.5, 2, 2.5)) for j in range(200)], chunksize=5)
    g = pd.DataFrame([dict(test=k, variant=key[0], signal=key[1],
                           **{x: r[x] for x in ("gain", "sign_ok", "p", "heldout_gain") if x in r}) for k, key, r in out])
    g.to_csv(f"{S.OUT}/robustness_gain.csv", index=False)
    print("\n== GAINS over mean correlation (all)")
    print(g.round(3).to_string(index=False))
    q = g[(g.test == "pooled") & (g.variant != "extra")]
    print("pooled, expected sign and uncorrected p<.05:", int(((q.p < .05) & q.sign_ok).sum()), "of", len(q))

    print("\n== POWER (planted shift in crash windows, 200 replicates)")
    pw = pd.DataFrame(pw, columns=["delta", "gain", "p", "auc"])
    pw = pw.assign(p05=pw.p < .05, p0125=pw.p <= .0125).groupby("delta")[["auc", "gain", "p05", "p0125"]].mean()
    print(pw.round(3).to_string())
    pw.to_csv(f"{S.OUT}/power.csv")

    print("\n== TRANSFER gain: Nifty->S&P, S&P->Nifty")
    for c in {**S.PRIMARY, **EXTRA}:
        print(f"{c:14s} {transfer(ni, sp, c):+.3f} {transfer(sp, ni, c):+.3f}")

    print("\n== DIFFERENCE Nifty - S&P (two-sided p) | full, S&P from 2011, no denoising, adjusted edge")
    for c, s in {**SIG, **EXTRA}.items():
        r = [reversal(*variants[v], c, s) for v in ("main", "S&P from 2011", "T252_o0_none", "T252_o0_adj")]
        print(f"{c:14s} " + " | ".join(f"{x:+.3f} p={p:.3f}" for x, p in r))

    print("\n== BLOCK-BOOTSTRAP 95% CI")
    cis = [dict(market=m, signal=c, auc=S.auc(d.crash.values, s * d[c].values),
                **dict(zip(("lo", "hi"), ci(d, c, s))))
           for m, d in (("nifty", ni), ("sp500", sp)) for c, s in {**SIG, **EXTRA}.items()]
    cis = pd.DataFrame(cis)
    print(cis.round(3).to_string(index=False))
    cis.to_csv(f"{S.OUT}/auc_ci.csv", index=False)

    w = np.logaddexp(0, .1 * rng.standard_normal(10**6))
    w = w + np.logaddexp(0, .1 * rng.standard_normal(10**6))
    print(f"\nrandom edge weights: coefficient of variation {w.std() / w.mean():.3f}")


if __name__ == "__main__":
    main()
