"""Supplementary Tables S34 to S36 from results/stats/review_d1 (post hoc analyses of 5 December 2026)."""
import sys, os
import pandas as pd
d = sys.argv[1]; out = sys.argv[2]
N = {"q4": "Q$_4$", "qp4": "Qp$_4$", "s4": "S$_4$", "tr4": "Tr$_4$", "cl4": "Cl$_4$", "full": "No-slot", "unet": "U-Net", "id4": "Id$_4$"}
DS = {"busi": "BUSI", "busbra": "BUS-BRA", "breast": "BrEaST"}
def f(x, k=3):
    s = f"{x:.{k}f}"
    return s.replace("-", "$-$")
def con(c):
    a, b = c.split(" - "); return f"{N[a]} vs {N[b]}"
def short(v):
    v = v.replace("difference (higher)", "Higher").replace("difference (lower)", "Lower").replace("non-inferior", "noninferior")
    return v[0].upper() + v[1:]
L = []
m = pd.read_csv(os.path.join(d, "margin_sensitivity.csv"))
m["ds"] = m.family.str.split("_").str[1].fillna("busi")
m["fam"] = m.family.str[:2].map({"F1": "H1", "F2": "H2"})
L.append(r"\begin{table}[h]\centering\footnotesize")
L.append(r"\caption{Margin sensitivity (post hoc): verdicts of H1 and H2 (plan A) under the protocol rule with margins of 0.01, 0.02 (prespecified) and 0.03 Dice. Same crossed bootstrap and random streams as the main analysis; only the margin changes. Equivalence uses the unadjusted 90\% interval, noninferiority the Holm-adjusted one-sided test.}\label{stab:margin}")
L.append(r"\begin{tabular}{@{}lllrlll@{}}\toprule Dataset & Family & Contrast & Difference & Margin 0.01 & Margin 0.02 & Margin 0.03\\\midrule")
for (ds, fam, c), g in m.groupby(["ds", "fam", "contrast"], sort=False):
    g = g.set_index("margin")
    L.append(f"{DS[ds]} & {fam} & {con(c)} & {f(g.loc[0.02,'diff'])} & " + " & ".join(short(g.loc[x, 'verdict']) for x in (0.01, 0.02, 0.03)) + r"\\")
L.append(r"\bottomrule\end{tabular}\end{table}")
lo = pd.read_csv(os.path.join(d, "f1_loso.csv")); bc = pd.read_csv(os.path.join(d, "f1_by_class.csv"))
L.append(r"\begin{table}[h]\centering\footnotesize")
L.append(r"\caption{Prespecified outputs of protocol Section 7 not reported before (post hoc computation from the stored runs). Top: leave-one-seed-out estimates of H1 on BUSI, the range of the five estimates that each leave out one seed. Bottom: H1 on BUSI by class (296 benign, 161 malignant images), crossed bootstrap, Holm correction within each class; equivalence under the protocol rule.}\label{stab:loso}")
L.append(r"\begin{tabular}{@{}llrcll@{}}\toprule Subset & Contrast & Difference & Range or 95\% interval & Holm $p$ & Equivalent\\\midrule")
for _, r in lo.iterrows():
    L.append(f"All seeds, leave one out & {con(r.contrast)} & {f(r['diff'])} & {f(r.loso_min)} to {f(r.loso_max)} & -- & --\\\\")
L.append(r"\midrule")
for _, r in bc.iterrows():
    L.append(f"{r.cls.capitalize()} & {con(r.contrast)} & {f(r['diff'])} & {f(r.ci95_lo)} to {f(r.ci95_hi)} & {f(r.p_holm)} & {'Yes' if r.equiv else 'No'}\\\\")
L.append(r"\bottomrule\end{tabular}\end{table}")
lv = pd.read_csv(os.path.join(d, "h2_detected_aggregate_levels.csv")); ac = pd.read_csv(os.path.join(d, "h2_aggregate_contrasts.csv"))
L.append(r"\begin{table}[h]\centering\footnotesize")
L.append(r"\caption{H2 under two other summaries of lesion Dice (post hoc, plan A). Detected: share of lesion images with a nonempty prediction. Dice detected: mean Dice over nonempty predictions only. Aggregate Dice: $2\sum TP/(\sum P+\sum T)$ over all test predictions of a seed, mean (SD) over five seeds; pixel counts are derived from the stored precision, recall and predicted area, which BUS-BRA files do not contain. Bottom: aggregate Dice contrasts, paired over the five seeds, $t$ interval with 4 degrees of freedom, Holm correction within each dataset.}\label{stab:h2alt}")
L.append(r"\begin{tabular}{@{}llrrrl@{}}\toprule Dataset & Model & Detected & Dice (all) & Dice detected & Aggregate Dice\\\midrule")
for ds in ("busi", "busbra", "breast"):
    for mo in ("q4", "tr4", "s4", "id4", "full", "unet"):
        r = lv[(lv.dataset == ds) & (lv.model == mo)]
        if r.empty: continue
        r = r.iloc[0]
        agg = "--" if pd.isna(r.agg_dice) else f"{f(r.agg_dice)} ({f(r.agg_seed_sd)})"
        L.append(f"{DS[ds]} & {N[mo]} & {100*r.detected:.1f}\\% & {f(r.dice_all)} & {f(r.dice_detected)} & {agg}\\\\")
L.append(r"\midrule Dataset & Contrast & Difference & \multicolumn{2}{c}{95\% interval} & Holm $p$\\\midrule")
for _, r in ac.iterrows():
    L.append(f"{DS[r.dataset]} & {con(r.contrast)} & {f(r['diff'])} & \\multicolumn{{2}}{{c}}{{{f(r.lo)} to {f(r.hi)}}} & {f(r.p_holm)}\\\\")
L.append(r"\bottomrule\end{tabular}\end{table}")
open(out, "w").write("\n".join(L) + "\n")
