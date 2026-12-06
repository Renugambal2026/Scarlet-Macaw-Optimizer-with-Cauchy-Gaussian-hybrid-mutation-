"""Statistics: summary tables, Wilcoxon rank-sum tests (+/=/-) and Friedman ranks."""
import numpy as np
import pandas as pd
from scipy.stats import ranksums, friedmanchisquare, rankdata


def summary(recs):
    rows = []
    for r in recs:
        b = r["best"]
        rows.append(dict(suite=r["suite"], problem=r["problem"], alg=r["alg"], mean=b.mean(), std=b.std(ddof=1),
                         best=b.min(), worst=b.max(), median=np.median(b), time=r["time"].mean()))
    return pd.DataFrame(rows)


def wilcoxon_table(recs, ref="SMO-CGM", alpha=0.05):
    """p-values of the two-sided rank-sum test of ref against each competitor, with the sign:
    '+' ref significantly better (lower median), '-' significantly worse, '=' no significant difference."""
    by = {(r["suite"], r["problem"], r["alg"]): r["best"] for r in recs}
    rows = []
    for (s, p, a), b in by.items():
        if a == ref or (s, p, ref) not in by:
            continue
        x = by[(s, p, ref)]
        if np.allclose(x, b, rtol=0, atol=1e-12) or (np.ptp(np.r_[x, b]) == 0):
            pv, sign = np.nan, "="
        else:
            pv = ranksums(x, b).pvalue
            if pv < alpha:
                sign = "+" if np.median(x) < np.median(b) or (np.median(x) == np.median(b) and x.mean() < b.mean()) else "-"
            else:
                sign = "="
        rows.append(dict(suite=s, problem=p, alg=a, p=pv, sign=sign))
    return pd.DataFrame(rows)


def friedman(summ, suite, algs):
    """Mean Friedman rank per algorithm (rank of mean error on each problem) and the test p-value."""
    piv = summ[summ.suite == suite].pivot(index="problem", columns="alg", values="mean")[algs]
    R = np.vstack([rankdata(row) for row in piv.values])
    stat = friedmanchisquare(*[piv[a].values for a in algs])
    return pd.Series(R.mean(0), index=algs), stat.pvalue, pd.DataFrame(R, index=piv.index, columns=algs)
