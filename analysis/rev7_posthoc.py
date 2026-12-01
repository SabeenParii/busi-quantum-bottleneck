"""Post hoc analyses added in review round 7 (no new runs).
1. Spread of the validation loss in the 90 reselection runs of the second addendum (Table S26).
2. Design-effect sensitivity for BUSI: images of one woman may fall in training and test folds. The bootstrap standard
   errors are inflated by sqrt(DE) for DE = 1.3 (780 images of 600 women) and DE = 2.0, the p values and 90% intervals
   are recomputed under a normal approximation, Holm correction is applied again within each family, and the verdicts
   follow Eq. (2) of the manuscript (Table S27).
Usage: python analysis/rev7_posthoc.py results/stats results/stats/rev7"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm

S, OUT = sys.argv[1], sys.argv[2]
t = pd.read_csv(f'{OUT}/reselection_runs.csv')
g = t.groupby(['model', 'k']).loss
tab = pd.DataFrame({'mean': g.mean(), 'sd': g.std(ddof=1), 'n': g.size()}).reset_index()
wins = t.loc[t.groupby(['model', 'fold', 'seed']).loss.idxmin()].groupby(['model', 'k']).size()
tab['runs_won'] = [int(wins.get((m, k), 0)) for m, k in zip(tab.model, tab.k)]
tab.to_csv(f'{OUT}/reselection_spread.csv', index=False)
print(tab.round(4).to_string(index=False))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); q = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); q[j] = min(run, 1.0)
    return q


c = pd.read_csv(f'{S}/contrasts.csv')
c = c[c.dataset == 'busi'].copy()
rows = []
for de in (1.3, 2.0):
    f = np.sqrt(de); d = c.copy()
    d['p_de'] = 2 * norm.sf(norm.isf(np.clip(d.p, 1e-6, 1) / 2) / f)
    d['lo90_de'] = d['diff'] - (d['diff'] - d.ci90_lo) * f
    d['hi90_de'] = d['diff'] + (d.ci90_hi - d['diff']) * f
    d['pni_de'] = norm.sf(norm.isf(np.clip(d.p_noninf.fillna(1), 1e-6, 1)) / f)
    d['p_holm_de'] = np.nan; d['p_noninf_holm_de'] = np.nan
    for _, gg in d.groupby(['family', 'frac']):
        d.loc[gg.index, 'p_holm_de'] = holm(gg.p_de)
        if gg.p_noninf.notna().any():
            d.loc[gg.index, 'p_noninf_holm_de'] = holm(gg.pni_de)

    def verdict(r):
        v = []
        if r.p_holm_de < 0.05:
            v.append('higher' if r['diff'] > 0 else 'lower')
        if -0.02 < r.lo90_de and r.hi90_de < 0.02:
            v.append('equivalent')
        if r.p_noninf_holm_de < 0.05:
            v.append('noninferior')
        return ', '.join(v) or 'inconclusive'
    d['verdict_de'] = d.apply(verdict, axis=1); d['design_effect'] = de
    rows.append(d)
D = pd.concat(rows)
D[['design_effect', 'family', 'frac', 'contrast', 'diff', 'verdict', 'p_holm_de', 'lo90_de', 'hi90_de', 'verdict_de']].to_csv(
    f'{OUT}/design_effect_busi.csv', index=False)
print(D[['design_effect', 'family', 'contrast', 'verdict', 'verdict_de']].to_string(index=False))
