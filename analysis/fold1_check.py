"""Post hoc check (pre-submission review): family H1 on BUSI without the test images of fold model 1. The validation
images of fold 0, used for the learning-rate factor selection, are the test images of fold model 1. Same crossed
bootstrap and Holm correction as the protocol, random numbers from SeedSequence(2041).
Usage: python analysis/fold1_check.py results/data results/stats/post_hoc"""
import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import analysis as A  # noqa: E402
from review_extra import run  # noqa: E402

src, out = sys.argv[1], sys.argv[2]
summ, meta, tabs = A.load(src)
t = tabs['busi']
t = t[t.fold != 1]


def complete4(tab, plan, frac, a, b, seed):
    x = tab[(tab.plan == plan) & (tab.frac == frac) & (tab.seed == seed) & tab.model.isin([a, b])]
    return x.groupby("model").fold.nunique().reindex([a, b]).fillna(0).min() == 4


A.complete = complete4
import review_extra  # noqa: E402
review_extra.A.complete = complete4
pairs = [p for fam, ds, plan, frac, pairs in A.FAMILIES if fam == 'F1' for p in pairs]
r = run(t, 'A', 1.0, pairs, 'group', np.random.default_rng(np.random.SeedSequence(2041)), 'F1_without_fold1', 'busi')
r.to_csv(os.path.join(out, 'f1_without_fold1.csv'), index=False)
pd.set_option('display.width', 200)
print(r[['contrast', 'diff', 'ci95_lo', 'ci95_hi', 'ci90_lo', 'ci90_hi', 'p_holm', 'equiv_protocol', 'equiv_adjusted']].round(4).to_string(index=False))
