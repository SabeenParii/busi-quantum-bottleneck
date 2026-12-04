"""Post hoc analyses of existing runs added on 5 December 2026 (no new runs).

R1  Margin sensitivity: verdicts of F1 and F2 (plan A, three datasets) with margins 0.01, 0.02 and 0.03 Dice.
    Same crossed bootstrap and random streams as the protocol analysis; only the margin changes.
R2  Leave-one-seed-out estimates of F1 on BUSI (protocol Section 7, previously unreported).
R3  F1 contrasts by class on BUSI (benign, malignant; protocol Section 7, previously unreported).
R4  H2 under two other summaries of lesion Dice (plan A):
    (a) Dice over detected lesions only (non-empty predictions), with the detection rate;
    (b) aggregate Dice, 2*sum(TP)/(sum(predicted)+sum(true)) over all test predictions of a seed.
    Pixel counts come from the stored precision, recall and predicted area of each prediction; the true
    area of an image is the median over all stored predictions of that image (any plan) with nonzero recall.
    Images that no stored prediction overlapped have no known true area and are left out of (b); their number is
    reported.
    BUS-BRA files store no pixel counts, so (b) covers BUSI and BrEaST only.
    Contrasts of (b): paired differences of the five seed values, t interval with 4 degrees of freedom.

Usage: python analysis/review_d1.py results/data results/stats/review_d1
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import analysis as A  # noqa: E402

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
summ, meta, tabs = A.load(src)

# R1 margin sensitivity
fams = [f for f in A.FAMILIES if f[0] in ("F1", "F2", "F1_busbra", "F2_busbra", "F1_breast", "F2_breast")]
idx = {f[0]: i for i, f in enumerate(A.FAMILIES)}
ss = np.random.SeedSequence(0).spawn(len(A.FAMILIES))
rows = []
for margin in (0.01, 0.02, 0.03):
    A.MARGIN = margin
    for fam, ds, plan, frac, pairs in fams:
        rng = np.random.default_rng(ss[idx[fam]])
        cluster = "group" if ds == "busi" else "patient"
        res = [dict(margin=margin, family=fam, dataset=ds, **A.contrast(tabs[ds], plan, frac, a, b, cluster, rng,
                                                                         A.NONINF(fam))) for a, b in pairs]
        ph = A.holm([r["p"] for r in res])
        pn = A.holm([r["p_noninf"] for r in res]) if A.NONINF(fam) else [np.nan] * len(res)
        for r, h, n in zip(res, ph, pn):
            r["p_holm"], r["p_noninf_holm"] = h, n
            r["verdict"] = A.verdict(r, A.NONINF(fam))
        rows += res
A.MARGIN = 0.02
r1 = pd.DataFrame(rows)
r1.drop(columns=["per_seed", "loso"]).to_csv(os.path.join(out, "margin_sensitivity.csv"), index=False)

# R2 leave-one-seed-out, F1 BUSI
f1 = r1[(r1.margin == 0.02) & (r1.family == "F1")]
r2 = []
for _, r in f1.iterrows():
    lo = json.loads(r.loso)
    r2.append(dict(contrast=r.contrast, diff=r["diff"], loso_min=min(lo.values()), loso_max=max(lo.values())))
r2 = pd.DataFrame(r2)
r2.to_csv(os.path.join(out, "f1_loso.csv"), index=False)

# R3 F1 by class, BUSI
r3 = []
ssc = np.random.SeedSequence(20261205).spawn(2)
for (cls, sq) in zip(("benign", "malignant"), ssc):
    rng = np.random.default_rng(sq)
    tab = tabs["busi"][tabs["busi"].cls == cls]
    res = [dict(cls=cls, **A.contrast(tab, "A", 1.0, a, b, "group", rng, False)) for a, b in A.FAMILIES[0][4]]
    ph = A.holm([r["p"] for r in res])
    for r, h in zip(res, ph):
        r["p_holm"] = h
        r["equiv"] = (r["ci90_lo"] > -0.02) and (r["ci90_hi"] < 0.02)
    r3 += res
r3 = pd.DataFrame(r3).drop(columns=["per_seed", "loso"])
r3.to_csv(os.path.join(out, "f1_by_class.csv"), index=False)

# R4 detected-only and aggregate Dice
models = ["q4", "tr4", "full", "unet", "qp4", "s4", "cl4", "id4"]
r4a, r4b, r4c = [], [], []
for ds, tab in tabs.items():
    t = tab[(tab.plan == "A") & (tab.frac == 1.0)].copy()
    has_px = "precision" in t.columns
    if has_px:
        t["tp"] = t.precision * t.pred_pixels
        full = tab.assign(tp=tab.precision * tab.pred_pixels)
        gt = full[full.recall > 0].assign(g=lambda d: d.tp / d.recall).groupby("image").g.median()
        t["gtA"] = t.image.map(gt)
    missing = int(t[t.gtA.isna()].image.nunique()) if has_px else -1
    for m in models:
        u = t[t.model == m]
        if u.empty:
            continue
        det = u[u["empty"] == 0]
        r4a.append(dict(dataset=ds, model=m, detected=1 - u["empty"].mean(), dice_detected=det.dice.mean(),
                        dice_all=u.dice.mean(), missing_true_area=int(missing)))
        for s, g in (u.groupby("seed") if has_px else []):
            r4b.append(dict(dataset=ds, model=m, seed=s,
                            aggdice=2 * g.tp.sum() / (g.pred_pixels.sum() + g.gtA.sum())))
r4a = pd.DataFrame(r4a); r4b = pd.DataFrame(r4b)
for ds in ("busi", "breast"):
    for a, b in [("tr4", "full"), ("q4", "full"), ("tr4", "unet"), ("q4", "unet")]:
        xa = r4b[(r4b.dataset == ds) & (r4b.model == a)].set_index("seed").aggdice
        xb = r4b[(r4b.dataset == ds) & (r4b.model == b)].set_index("seed").aggdice
        d = (xa - xb).dropna()
        tq = stats.t.ppf(0.975, len(d) - 1)
        se = d.std(ddof=1) / np.sqrt(len(d))
        r4c.append(dict(dataset=ds, contrast=f"{a} - {b}", diff=d.mean(), lo=d.mean() - tq * se, hi=d.mean() + tq * se,
                        p=2 * stats.t.sf(abs(d.mean() / se), len(d) - 1)))
r4c = pd.DataFrame(r4c)
r4c["p_holm"] = r4c.groupby("dataset").p.transform(lambda p: A.holm(p.values))
lev = r4b.groupby(["dataset", "model"]).aggdice.agg(["mean", "std"]).reset_index()
r4a = r4a.merge(lev.rename(columns={"mean": "agg_dice", "std": "agg_seed_sd"}), on=["dataset", "model"])
r4a.to_csv(os.path.join(out, "h2_detected_aggregate_levels.csv"), index=False)
r4c.to_csv(os.path.join(out, "h2_aggregate_contrasts.csv"), index=False)
print(r1[["margin", "family", "contrast", "diff", "ci90_lo", "ci90_hi", "p_noninf_holm", "verdict"]].to_string())
print(r2.to_string()); print(r3[["cls", "contrast", "diff", "ci95_lo", "ci95_hi", "p_holm", "equiv"]].to_string())
print(r4a.to_string()); print(r4c.to_string())
