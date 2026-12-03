"""Fourth addendum (3 December 2026): runs of notebook 10 (exploratory, analysis fixed before the runs).

Host without the deepest skip connection. Models q4, qp4, cl4 (k = 100), id4, z4 and mc4; seeds 0 and 1, five folds.
NS   BUSI, BUS-BRA, BrEaST: q4 - qp4, q4 - cl4, q4 - id4, cl4 - id4, z4 - id4, mc4 - id4. Same crossed bootstrap and
     Holm correction as Section 7; random numbers from SeedSequence(2051), one generator per family in the order BUSI,
     BUS-BRA, BrEaST. A contrast is a difference if the Holm p value is below 0.05. No equivalence verdict.
Reading rules: (a) informative host if z4 - id4 on BUSI has Holm p < 0.05 and diff <= -0.10; (b) partial loss detected
if mc4 - id4 on BUSI has Holm p < 0.05 and diff < 0; (c) block contrasts are read only if (a) holds.

Usage: python analysis/noskip.py results/noskip results/stats/noskip
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import analysis as A  # noqa: E402
from review_extra import run  # noqa: E402

DS = ("busi", "busbra", "breast")
NS = [("q4", "qp4"), ("q4", "cl4"), ("q4", "id4"), ("cl4", "id4"), ("z4", "id4"), ("mc4", "id4")]
MODELS = ("q4", "qp4", "cl4", "id4", "z4", "mc4")


def main(src, out):
    os.makedirs(out, exist_ok=True)
    summ, meta, tabs = A.load(src)
    n = summ.groupby("model").size().to_dict()
    assert n == {m: 10 for m in MODELS}, n
    assert (summ.epochs >= 30).all() and set(summ.seed) == {0, 1}
    res = []
    for ds, sq in zip(DS, np.random.SeedSequence(2051).spawn(3)):
        r = run(tabs[ds], "A", 1.0, NS, "group" if ds == "busi" else "patient", np.random.default_rng(sq), "NS", ds)
        r["verdict"] = ["higher" if (p < 0.05 and d > 0) else "lower" if (p < 0.05 and d < 0) else "inconclusive"
                        for p, d in zip(r.p_holm, r["diff"])]
        res.append(r)
    res = pd.concat(res, ignore_index=True)
    res.to_csv(os.path.join(out, "noskip_contrasts.csv"), index=False)
    b = res[res.dataset == "busi"].set_index("contrast")
    z, mc = b.loc["z4 - id4"], b.loc["mc4 - id4"]
    rules = dict(informative=bool(z.p_holm < 0.05 and z["diff"] <= -0.10),
                 partial_loss_detected=bool(mc.p_holm < 0.05 and mc["diff"] < 0))
    rules["block_contrasts_read"] = rules["informative"]
    json.dump(rules, open(os.path.join(out, "noskip_rules.json"), "w"), indent=1)
    normals = os.path.join(src, "normals_busi.csv.gz")
    if os.path.exists(normals):
        nt = pd.read_csv(normals).merge(meta, on="run_id")
        fa = nt.assign(alarm=nt.pred_pixels > 0).groupby("model").alarm.mean().rename("false_alarm_share")
    else:
        fa = pd.Series(dtype=float, name="false_alarm_share")
    lv = summ.groupby("model").agg(runs=("run_id", "size"), dice_busi=("test_dice", "mean"),
                                   dice_busbra=("busbra_dice", "mean"), dice_breast=("breast_dice", "mean"),
                                   drop_const=("drop_const", "mean"), drop_swap=("drop_swap", "mean"),
                                   change_block=("change_block", "mean"), epochs=("epochs", "median"),
                                   minutes=("minutes", "median")).join(fa).reindex(list(MODELS))
    lv.to_csv(os.path.join(out, "noskip_levels.csv"))
    pd.set_option("display.width", 240)
    print(lv.round(4).to_string())
    print(res[["dataset", "contrast", "diff", "ci95_lo", "ci95_hi", "p_holm", "verdict"]].round(4).to_string())
    print(rules)


if __name__ == "__main__":
    main(*sys.argv[1:3])
