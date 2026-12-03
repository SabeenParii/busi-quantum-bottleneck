"""Supplementary Table S28 from the outputs of analysis/frozen.py.
Usage: python analysis/supp_frozen.py results/stats/frozen ../p3ieee/supp_frozen.tex"""
import sys
import pandas as pd

st, out = sys.argv[1], sys.argv[2]
C = pd.read_csv(st + '/frozen_contrasts.csv'); L = pd.read_csv(st + '/frozen_levels.csv', index_col=0)
M = pd.read_csv(st + '/entanglement_init_summary.csv', index_col=0)
N = {'q4': 'Q$_4$', 'fq4': 'fQ$_4$', 'cl4': 'Cl$_4$', 'fcl4': 'fCl$_4$', 'id4': 'Id$_4$', 'q8': 'Q$_8$'}
D = {'busi': 'BUSI', 'busbra': 'BUS-BRA', 'breast': 'BrEaST'}
f = lambda x: f'{x:.3f}'.replace('-', '$-$')
o = [r'\begin{longtable}{@{}llrrrlrr@{}}',
     r'\caption{Runs of notebook 09 (third addendum; added after the protocol, analysis fixed before the runs, exploratory). '
     r'(a) Contrasts of the trained blocks Q$_4$ and Cl$_4$ with the same blocks frozen at their initial weights (fQ$_4$, fCl$_4$), '
     r'and of the frozen blocks with the identity slot Id$_4$, plan A, 25 runs each. A positive difference means that the first model scored higher. '
     r'Crossed bootstrap (10,000 replicates), Holm correction over the four contrasts of each dataset. The plan gave no equivalence verdict for this family. '
     r'(b) Dice on lesion images, mean relative change of the block weights, and the drop in BUSI Dice when the code is replaced by the mean training code or by the code of another image. (c) Meyer--Wallach entanglement of 25 initializations each, beside the mean of the 25 trained runs.}\label{stab:frozen}\\',
     r'\hline', r'\multicolumn{8}{@{}l}{(a) Contrasts}\\', r'Dataset & Contrast & Difference & 95\% interval & Holm $p$ & Verdict & & \\', r'\hline\endhead']
for _, r in C.iterrows():
    a, b = [s.strip() for s in r.contrast.split('-')]
    o.append(f"{D[r.dataset]} & {N[a]} vs {N[b]} & {f(r['diff'])} & {f(r.ci95_lo)} to {f(r.ci95_hi)} & {r.p_holm:.3f} & {r.verdict.capitalize()} & & \\\\")
o += [r'\hline', r'\multicolumn{8}{@{}l}{(b) Levels}\\', r'Model & Runs & BUSI & BUS-BRA & BrEaST & Block change & Drop, mean code & Drop, other code \\', r'\hline']
for m in ['q4', 'fq4', 'cl4', 'fcl4', 'id4']:
    r = L.loc[m]
    ch = '' if pd.isna(r.change_block) else f(r.change_block)
    o.append(f"{N[m]} & {int(r.runs)} & {f(r.dice_busi)} & {f(r.dice_busbra)} & {f(r.dice_breast)} & {ch} & {f(r.drop_const)} & {f(r.drop_swap)} \\\\")
o += [r'\hline', r'\multicolumn{8}{@{}l}{(c) Entanglement}\\', r'Circuit & Initializations & Mean & Minimum & Maximum & Trained mean & & \\', r'\hline']
for m, r in M.iterrows():
    o.append(f"{N[m]} & {int(r['count'])} & {f(r['mean'])} & {f(r['min'])} & {f(r['max'])} & {f(r.trained_mean)} & & \\\\")
o += [r'\hline', r'\end{longtable}', '']
open(out, 'w').write('\n'.join(o))
print('ok')
