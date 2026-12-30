"""Does the Szegedy walk rank windows like a classical walk? Spearman correlations, all signal sets."""
import robustness as B
import stats as S

lines = ["set market | same uniform start | Szegedy vertex start vs classical uniform start | both vertex start"]
for v in ("", "_T252_o0_none", "_T252_o0_adj", "_T252_o7_mp", "_T252_o14_mp", "_T126_o0_mp", "_T504_o0_mp"):
    for m in ("nifty", "sp500"):
        d = B.read(m, v)
        r = [d[a].corr(d[b], method="spearman") for a, b in
             (("sz_uniform", "cw_uniform"), ("sz", "cw_uniform"), ("sz", "cw"))]
        lines.append(f"{v or 'main'} {m} | " + " | ".join(f"{x:+.3f}" for x in r))
print("\n".join(lines))
open(f"{S.OUT}/walk_match.txt", "w").write("\n".join(lines) + "\n")
