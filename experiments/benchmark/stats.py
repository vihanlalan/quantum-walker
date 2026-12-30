"""Pre-specified tests from PROTOCOL.md. Reads outputs/benchmark/*_signals.csv."""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "outputs", "benchmark")
NPERM = 2000
# signal -> expected sign for "crash"
PRIMARY = {"tau_cl": -1, "orig_corr_t1": 1, "sz": 1, "cw": 1}
OTHER = {"mean_corr": 1, "absorption": 1, "modularity": -1, "path_len": -1, "tau_C": 1, "orig_equal_t1": 1, "sz_uniform": 1, "cw_uniform": 1,
         **{f"orig_corr_t{t}": 1 for t in (2, 3, 5, 10)}}


def auc(y, s):
    n1 = y.sum()
    return (rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def z(x):
    return (x - x.mean()) / x.std()


def fit(X, y, ridge=1e-3):
    """Logistic regression by Newton steps; tiny ridge guards against separation."""
    b = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        H = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(len(b))
        d = np.linalg.solve(H, X.T @ (y - p) - ridge * b)
        b += d
        if np.abs(d).max() < 1e-7:
            break
    return b


class Pooled:
    def __init__(self, dfs):
        self.dfs = dfs
        self.y = np.concatenate([d.crash.values for d in dfs])
        self.g = np.repeat(np.arange(len(dfs)), [len(d) for d in dfs])
        self.I = (self.g[:, None] == np.arange(len(dfs))).astype(float)
        self.mc = np.concatenate([z(d.mean_corr.values) for d in dfs])
        self.base = self.score(self.mc)

    def score(self, s):
        return np.mean([auc(self.y[self.g == k], s[self.g == k]) for k in range(len(self.dfs))])

    def gain(self, parts):
        X = np.column_stack([self.I, self.mc, np.concatenate(parts)])
        b = fit(X, self.y)
        return self.score(X[:, -2:] @ b[-2:]) - self.base, b[-1]

    def test(self, col, sign, rng):
        parts = [z(d[col].values) for d in self.dfs]
        g, b = self.gain(parts)
        null = np.array([self.gain([np.roll(p, rng.integers(1, len(p))) for p in parts])[0]
                         for _ in range(NPERM)])
        return dict(gain=g, sign_ok=bool(b * sign > 0), null_mean=null.mean(),
                    null_95=np.quantile(null, .95), p=(1 + (null >= g - 1e-12).sum()) / (1 + NPERM),
                    heldout_gain=self.heldout(np.concatenate(parts)))

    def heldout(self, s):
        """Hold out blocks, each containing one crash episode (split midway between episodes)."""
        block = np.zeros(len(self.y), int)
        n = 0
        for k, d in enumerate(self.dfs):
            c = d.crash.values
            st = np.flatnonzero(np.diff(np.r_[0, c]) == 1)
            en = np.flatnonzero(np.diff(np.r_[c, 0]) == -1)
            cuts = [(e + s_) // 2 + 1 for e, s_ in zip(en[:-1], st[1:])]
            block[self.g == k] = n + np.searchsorted(cuts, np.arange(len(c)), side="right")
            n = block.max() + 1
        full = np.zeros((2, len(s)))
        for j, X in enumerate([self.mc[:, None], np.column_stack([self.mc, s])]):
            for b in range(n):
                tr = block != b
                w = fit(np.column_stack([self.I, X])[tr], self.y[tr])[-X.shape[1]:]
                full[j, ~tr] = X[~tr] @ w
        return self.score(full[1]) - self.score(full[0])


def solo(d, col, sign, target="crash"):
    """AUC with an exhaustive label-rotation p-value (one-sided, expected direction)."""
    y, s = d[target].values.astype(int), sign * d[col].values
    a = auc(y, s)
    null = np.array([auc(np.roll(y, k), s) for k in range(1, len(y))])
    return a, (1 + (null >= a - 1e-12).sum()) / len(y)


def main():
    rng = np.random.default_rng(42)
    D = {m: pd.read_csv(f"{OUT}/{m}_signals.csv", index_col=0, parse_dates=True)
         for m in ("nifty", "sp500")}
    for m, d in D.items():
        ons = d.index[d.crash.diff().fillna(d.crash) == 1]
        print(f"{m}: windows={len(d)} crash={d.crash.sum()} onsets={[str(x.date()) for x in ons]}")

    print("\n== OWN AUC (rotation p)")
    rows = {c: {f"{m}_{k}": v for m, d in D.items() for k, v in zip(("auc", "p"), solo(d, c, s))}
            for c, s in {**OTHER, **PRIMARY}.items()}
    t = pd.DataFrame(rows).T
    print(t.round(3).to_string())
    t.to_csv(f"{OUT}/solo_auc.csv")

    print("\n== PRIMARY: gain over mean correlation")
    main2 = [D["nifty"], D["sp500"]]
    res = []
    for name, dfs in (("pooled", main2), ("nifty", main2[:1]), ("sp500", main2[1:])):
        P = Pooled(dfs)
        rs = [dict(sample=name, signal=c, base_auc=P.base, **P.test(c, s, rng)) for c, s in PRIMARY.items()]
        ps = np.array([r["p"] for r in rs])
        o = np.argsort(ps)
        adj = np.empty(4)
        adj[o] = np.minimum(1, np.maximum.accumulate(ps[o] * np.arange(4, 0, -1)))
        for r, a in zip(rs, adj):
            r["p_holm"] = a
            r["adds_value"] = bool(r["gain"] > 0 and r["sign_ok"] and a < .05)
        res += rs
    res = pd.DataFrame(res)
    print(res.round(4).to_string(index=False))
    res.to_csv(f"{OUT}/primary_tests.csv", index=False)

    print("\n== H4: 100 random seeds, original walk, own AUC (share of seeds with rotation p<.05 at t=1)")
    for m, d in D.items():
        for dep in (1, 2, 3, 5, 10):
            a = np.array([auc(d.crash.values, d[f"orig_rand{s}_t{dep}"].values) for s in range(100)])
            extra = ""
            if dep == 1:
                extra = f" p<.05: {np.mean([solo(d, f'orig_rand{s}_t1', 1)[1] < .05 for s in range(100)]):.2f}"
            print(f"{m} t={dep}: median {np.median(a):.3f} [{np.quantile(a, .025):.3f}, {np.quantile(a, .975):.3f}]{extra}")

    for m, d in D.items():
        a = np.array([auc(d.crash.values, d[f"orig_wide{s}_t1"].values) for s in range(100)])
        print(f"{m} widely spread weights t=1: median {np.median(a):.3f} [{np.quantile(a, .025):.3f}, {np.quantile(a, .975):.3f}]")

    print("\n== FLOOR: single-factor windows")
    for m, d in D.items():
        one = d.n_signal == 1
        print(m, pd.crosstab(d.n_signal, d.crash).to_dict("index"))
        if one.any():
            print("   tau_cl one-factor: %.2f..%.2f | others: %.2f..%.2f | max degree one-factor %d..%d, others %d..%d" % (
                d.tau_cl[one].min(), d.tau_cl[one].max(), d.tau_cl[~one].min(), d.tau_cl[~one].max(),
                d.max_degree[one].min(), d.max_degree[one].max(), d.max_degree[~one].min(), d.max_degree[~one].max()))
        e = d[~one]
        print(f"   tau_cl AUC without one-factor windows: {auc(e.crash.values, -e.tau_cl.values):.3f} (crash n={e.crash.sum()})")

    print("\n== EARLY WARNING: onset in next 63 days, non-crash windows")
    for m in ("nifty", "sp500"):
        d = D[m]
        d = d[(d.crash == 0) & d.onset63.notna()]
        print(m, f"n={len(d)} positives={int(d.onset63.sum())}",
              {c: tuple(round(x, 3) for x in solo(d, c, s, "onset63")) for c, s in {"mean_corr": 1, **PRIMARY}.items()})

    print("\n== Spearman with mean_corr / between walkers")
    for m in ("nifty", "sp500"):
        print(m, D[m][["mean_corr", *PRIMARY]].corr("spearman").round(2).to_string(), sep="\n")


if __name__ == "__main__":
    main()
