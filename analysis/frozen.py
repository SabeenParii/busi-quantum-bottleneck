"""Third addendum (2 December 2026): runs of notebook 09 (exploratory, analysis fixed before the runs).

FR   BUSI, BUS-BRA, BrEaST: Q4 against fq4, Cl4 against fcl4, fq4 against Id4 and fcl4 against Id4.
     fq4 and fcl4 are Q4 and Cl4 with the block frozen at its initial weights. Q4, Cl4 and Id4 are the main plan A runs.
     Same crossed bootstrap and Holm correction as Section 7; random numbers from SeedSequence(2031), one generator per
     family in the order BUSI, BUS-BRA, BrEaST. A contrast is a difference if the Holm p value is below 0.05.
     No equivalence verdict is given for this family.
J    Meyer-Wallach entanglement at initialization of Q4 (plan A) and Q8 (plan B), beside the trained runs.

Usage: python analysis/frozen.py results/data results/frozen results/stats/frozen
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import analysis as A  # noqa: E402
from rev2 import add  # noqa: E402
from review_extra import run  # noqa: E402

DS = ("busi", "busbra", "breast")
FR = [("q4", "fq4"), ("cl4", "fcl4"), ("fq4", "id4"), ("fcl4", "id4")]


def main(data, frozen, out):
    os.makedirs(out, exist_ok=True)
    summ, meta, tabs = A.load(data)
    sf = add(tabs, frozen, {})
    assert sf.groupby("model").size().to_dict() == {"fcl4": 25, "fq4": 25}, sf.groupby("model").size()
    assert (sf.epochs >= 30).all() and (sf.change_block.abs() < 1e-6).all()
    res = []
    for ds, sq in zip(DS, np.random.SeedSequence(2031).spawn(3)):
        r = run(tabs[ds], "A", 1.0, FR, "group" if ds == "busi" else "patient", np.random.default_rng(sq), "FR", ds)
        r["verdict"] = ["higher" if (p < 0.05 and d > 0) else "lower" if (p < 0.05 and d < 0) else "inconclusive"
                        for p, d in zip(r.p_holm, r["diff"])]
        res.append(r)
    res = pd.concat(res, ignore_index=True)
    res.to_csv(os.path.join(out, "frozen_contrasts.csv"), index=False)
    allsum = pd.concat([summ, sf], ignore_index=True)
    lv = allsum[allsum.model.isin(["q4", "fq4", "cl4", "fcl4", "id4"]) & (allsum.plan == "A") & (allsum.frac == 1.0)]
    lv = lv.groupby("model").agg(runs=("run_id", "size"), dice_busi=("test_dice", "mean"), dice_busbra=("busbra_dice", "mean"),
                                 dice_breast=("breast_dice", "mean"), drop_const=("drop_const", "mean"),
                                 drop_swap=("drop_swap", "mean"), change_block=("change_block", "mean"),
                                 mw=("entanglement_mw", "mean"), epochs=("epochs", "median"))
    lv.to_csv(os.path.join(out, "frozen_levels.csv"))
    mwf = os.path.join(frozen, "entanglement_init.csv")
    if os.path.exists(mwf):
        mw = pd.read_csv(mwf)
        tr = summ[summ.model.isin(["q4", "q8"]) & (summ.frac == 1.0) & summ.plan.isin(["A", "B"])].groupby("model").entanglement_mw.mean()
        mt = mw.groupby("model").mw_init.agg(["count", "mean", "min", "max"])
        mt["trained_mean"] = tr
        mt.to_csv(os.path.join(out, "entanglement_init_summary.csv"))
        print(mt.round(4).to_string())
    pd.set_option("display.width", 240)
    print(lv.round(4).to_string())
    print(res[["dataset", "contrast", "diff", "ci95_lo", "ci95_hi", "p_holm", "verdict"]].round(4).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:4])
