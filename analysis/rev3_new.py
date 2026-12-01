"""Second addendum (28 November 2026), parts E and F: runs of notebook 08 (added after the protocol, analysis fixed
before the runs).

PC2  BUSI, BUS-BRA, BrEaST: id4 against ma4, mb4, mc4 (first 3, 2, 1 code values kept) and z4 (no code, notebook 07).
     A loss is detected if the 95% interval of id4 minus the masked slot lies above zero and the Holm p is below 0.05.
     Random numbers: SeedSequence(2029), one generator per family in the order BUSI, BUS-BRA, BrEaST.
F1f  BUSI, BUS-BRA, BrEaST: Q4 against Qp4, S4, Tr4 and Cl4, every block at its reselected factor
     (new_factors.json: q4 1, qp4 1, s4 10, tr4 10, cl4 10). Retrained in notebook 08: q4 (k 1), s4 (k 10), cl4 (k 10);
     qp4 (k 1) and tr4 (k 10) are the main runs. Random numbers: SeedSequence(2030), one generator per family.
     Verdicts as in Section 7: difference if Holm p < 0.05; equivalent if the 90% interval lies within +-0.02,
     reported unadjusted and with the 1 - 2 alpha / m interval.

Usage: python analysis/rev3_new.py results/data results/rev2 results/rev3 results/stats/rev3
"""
import json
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
PC2 = [("id4", "ma4"), ("id4", "mb4"), ("id4", "mc4"), ("id4", "z4")]
F1F = [("q4_k1", "qp4"), ("q4_k1", "s4_k10"), ("q4_k1", "tr4"), ("q4_k1", "cl4_k10")]


def main(data, rev2, rev3, out):
    os.makedirs(out, exist_ok=True)
    summ, meta, tabs = A.load(data)
    assert set(summ[(summ.plan == "A") & (summ.model == "qp4")].k) == {1} and set(summ[(summ.plan == "A") & (summ.model == "tr4")].k) == {10}
    s2 = add(tabs, rev2, {"tr4": "tr4_k100", "tr8": "tr8_k100"})            # z4 (notebook 07)
    nk = json.load(open(os.path.join(rev3, "..", "rev3", "new_factors.json"))) if os.path.exists(os.path.join(rev3, "new_factors.json")) else None
    s3 = add(tabs, rev3, {"q4": "q4_k1", "s4": "s4_k10", "cl4": "cl4_k10"})
    assert s3.groupby("model").size().to_dict() == {m: 25 for m in ("cl4_k10", "ma4", "mb4", "mc4", "q4_k1", "s4_k10")}
    res = []
    for fam, pairs, seed in (("PC2", PC2, 2029), ("F1f", F1F, 2030)):
        for ds, sq in zip(DS, np.random.SeedSequence(seed).spawn(3)):
            r = run(tabs[ds], "A", 1.0, pairs, "group" if ds == "busi" else "patient", np.random.default_rng(sq), fam, ds)
            r["verdict"] = [A.verdict(x, False) for _, x in r.iterrows()]
            if fam == "PC2":
                r["loss_detected"] = (r.ci95_lo > 0) & (r.p_holm < 0.05)
            res.append(r)
    res = pd.concat(res, ignore_index=True)
    res.to_csv(os.path.join(out, "rev3_new_contrasts.csv"), index=False)
    allsum = pd.concat([summ, s2, s3], ignore_index=True)
    lv = allsum[allsum.model.isin(["id4", "ma4", "mb4", "mc4", "z4", "q4", "q4_k1", "qp4", "s4", "s4_k10", "tr4", "cl4",
                                   "cl4_k10"]) & (allsum.frac == 1.0) & (allsum.plan == "A")]
    lv = lv.groupby("model").agg(runs=("run_id", "size"), k=("k", "first"), dice_busi=("test_dice", "mean"),
                                 dice_busbra=("busbra_dice", "mean"), dice_breast=("breast_dice", "mean"),
                                 drop_const=("drop_const", "mean"), change_block=("change_block", "median"),
                                 epochs=("epochs", "median"))
    lv.to_csv(os.path.join(out, "rev3_new_levels.csv"))
    pd.set_option("display.width", 240)
    print(res[["family", "dataset", "contrast", "diff", "ci95_lo", "ci95_hi", "ci90_lo", "ci90_hi", "ci_adj_lo", "ci_adj_hi",
               "p_holm", "equiv_protocol", "equiv_adjusted", "verdict"]].round(4).to_string(index=False))
    print(res[res.family == "PC2"][["dataset", "contrast", "loss_detected"]].to_string(index=False))
    print(lv.round(4).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:5])
