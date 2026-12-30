"""False-positive rate of the pooled gain test with no planted effect (1,000 replicates)."""
from multiprocessing import Pool

import numpy as np

import stats as S
from robustness import planted, read

if __name__ == "__main__":
    dfs = [read(m)[["crash", "mean_corr", "cw"]] for m in ("nifty", "sp500")]
    with Pool(16) as pool:
        p = np.array([r[2] for r in pool.map(planted, [(dfs, 0, [99, j]) for j in range(1000)], chunksize=10)])
    line = f"no planted effect, 1000 replicates: P(p<.05)={np.mean(p < .05):.3f}, P(p<=.0125)={np.mean(p <= .0125):.3f}"
    print(line)
    open(f"{S.OUT}/test_size.txt", "w").write(line + "\n")
