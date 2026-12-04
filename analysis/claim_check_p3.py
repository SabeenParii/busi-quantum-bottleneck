"""Claim table of the manuscript: every numerical claim of the abstract, contributions and conclusion with its number and the
criterion it must meet. Writes results/stats/rev7/claim_table.csv and stops if a claim does not hold.
Usage: python analysis/claim_check_p3.py"""
import os
import sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

R = 'results/stats/'
C = pd.read_csv(R + 'contrasts.csv'); L = pd.read_csv(R + 'model_levels.csv')
E = pd.read_csv(R + 'rev2/rev2_contrasts.csv'); F = pd.read_csv(R + 'rev3/rev3_new_contrasts.csv')
S = pd.read_csv('results/data/summaries.csv'); N = pd.read_csv(R + 'normals_fp.csv')
rows = []


def claim(where, text, value, crit, ok):
    rows.append(dict(where=where, claim=text, value=value, criterion=crit, holds=bool(ok)))


lv = lambda ds, m: L[(L.dataset == ds) & (L.plan == 'A') & (L.model == m)].dice.iloc[0]
n_main = len(S[S.plan.isin(['A', 'B', 'C'])])
claim('abstract, contributions', '750 main runs', n_main, '= 750', n_main == 750)
ext = S[S.plan.isin(['A', 'C'])].busbra_dice.notna().sum()
claim('abstract, contributions', '500 runs tested externally', ext, '= 500', ext == 500)
claim('abstract', 'circuit Dice 0.665 on BUSI', round(lv('busi', 'q4'), 4), 'rounds to 0.665', round(lv('busi', 'q4'), 3) == 0.665)
f1 = C[(C.family == 'F1') & (C.dataset == 'busi')]
claim('abstract, conclusion', 'differed from four trainable controls by at most 0.011', f'{f1["diff"].abs().max():.4f}', 'max |diff| rounds to <= 0.011', round(f1['diff'].abs().max(), 3) <= 0.011)
claim('abstract, conclusion', 'no H1 difference significant after Holm', f'min Holm p {f1.p_holm.min():.3f}', 'all >= 0.05', (f1.p_holm >= 0.05).all())
eq = ((f1.ci90_lo > -0.02) & (f1.ci90_hi < 0.02)).sum()
adj = pd.read_csv(R + 'post_hoc/f1_adjusted_equivalence.csv')
adj = adj[adj.dataset == 'busi']
claim('results, conclusion', 'equivalence within 0.02 for three controls only under the unadjusted protocol rule', f'{eq} unadjusted; adjusted equivalent {int(adj.filter(like="equiv_adj").any(axis=1).sum()) if adj.filter(like="equiv_adj").shape[1] else "n/a"}',
      '3 unadjusted', eq == 3)
ext_f = C[C.dataset.isin(['busbra', 'breast']) & C.family.str.startswith('F1')]
f3 = C[C.family.str.startswith('F3') & C.contrast.str.contains('cl4')]
f4 = C[C.family == 'F4']
fav = lambda d: ((d.p_holm < 0.05) & (d['diff'] > 0)).sum()
claim('abstract, contributions', 'no prespecified contrast favored the circuit over a trainable control externally, at 2 or 8 qubits or with less data',
      f'external H1 {fav(ext_f)}, H3 vs Cl {fav(f3)}, H4 {fav(f4)}', 'all zero', fav(ext_f) + fav(f3) + fav(f4) == 0)
eqk = E[(E.dataset == 'breast') & (E.contrast == 'q4 - tr4_k100')].iloc[0]
claim('results', 'equal factor: circuit exceeded Tr on BrEaST by 0.036', f'{eqk["diff"]:.4f}, Holm {eqk.p_holm:.4f}', 'rounds to 0.036 and Holm < 0.05',
      round(eqk['diff'], 3) == 0.036 and eqk.p_holm < 0.05)
ff = F[F.family == 'F1f']
claim('abstract', 'reselected factors: no contrast significant', f'min Holm p {ff.p_holm.min():.3f}', 'all >= 0.05', (ff.p_holm >= 0.05).all())
EK = pd.read_csv(R + 'equal_k_levels.csv'); q = EK[EK.model == 'q8_k100'].iloc[0]
claim('abstract, results, conclusion', 'Fourier features reproduced a trained eight-qubit circuit (Q8, k=100): R2 0.999 (0.9988)', f'{q.r2:.4f}, change {q.change_block:.3f}',
      'R2 rounds to 0.999 and 0.9988; block moved (change > 0.05)', round(q.r2, 3) == 0.999 and round(q.r2, 4) == 0.9988 and q.change_block > 0.05)
r2 = S[S.model == 'q8'].surrogate_r2; r2p = S[S.model == 'qp8'].surrogate_r2
claim('results', 'Fourier features reproduced 8-qubit circuits: mean R2 at least 0.998; 0.999 for Q8 and 0.998 for Qp8', f'{r2.mean():.4f}, {r2p.mean():.4f}',
      'both round to >= 0.998; Q8 to 0.999, Qp8 to 0.998', round(r2.mean(), 3) == 0.999 and round(r2p.mean(), 3) == 0.998)
fp = N[(N.plan == 'A') & N.model.isin(['q4', 'qp4', 's4', 'tr4', 'cl4', 'id4'])].fp_rate
claim('abstract, conclusion', 'all slot models marked a lesion on about three quarters of normal images', f'{fp.min():.3f} to {fp.max():.3f}', 'between 0.70 and 0.80', fp.between(0.70, 0.80).all())
qp = S[(S.plan == 'A') & (S.model == 'qp4')].change_block.mean()
claim('conclusion', 'circuit without entangling gates barely trained', f'relative change {qp:.4f}', '< 0.01', qp < 0.01)
eq_qp = E[(E.dataset == 'busi') & (E.contrast == 'q4 - qp4_k100')].iloc[0]
claim('conclusion', 'with equal factors the effect of the entangling gates was inconclusive', eq_qp.verdict, 'inconclusive', eq_qp.verdict == 'inconclusive')
z = E[(E.dataset == 'busi') & (E.contrast == 'z4 - q4')].iloc[0]
claim('abstract, discussion', 'removing the whole code cost about 0.05 Dice internally', f'{z["diff"]:.4f}, Holm {z.p_holm:.4f}', 'Z4 - Q4 on BUSI between -0.055 and -0.045, significant', -0.055 < z['diff'] < -0.045 and z.p_holm < 0.05)
G = F[(F.family == 'PC2') & F.contrast.str.contains('m')]
lower = ((G.p_holm < 0.05) & (G['diff'] > 0)).sum()
claim('abstract, discussion, conclusion', 'removing three quarters of the code went undetected (no graded slot significantly below Id4)', f'{lower} of {len(G)}', 'zero', lower == 0)
lim = max(adj.ci_adj_lo.abs().max(), adj.ci_adj_hi.abs().max())
claim('abstract, results, conclusion', 'after adjustment the data excluded H1 differences larger than about 0.03 Dice (BUSI)', f'largest adjusted limit {lim:.4f}; adjusted equivalent {int(adj.equiv_tost_holm.sum())}',
      'largest |adjusted limit| between 0.025 and 0.035; none equivalent after adjustment', 0.025 <= lim <= 0.035 and adj.equiv_tost_holm.sum() == 0)
G2 = pd.read_csv(R + 'rev3/rev3_existing.csv'); G2 = G2[(G2.family == 'G2') & G2.contrast.isin(['q4 - full', 'tr4 - full'])]
claim('results', 'with lesion and normal images together, Q4 and Tr4 scored significantly lower than No-slot (0.029, 0.033)', '; '.join(f'{c}: {d:.4f}, Holm {p:.3f}' for c, d, p in zip(G2.contrast, G2['diff'], G2.p_holm)),
      'both negative, Holm < 0.05, round to 0.029 and 0.033', len(G2) == 2 and (G2['diff'] < 0).all() and (G2.p_holm < 0.05).all() and sorted(round(-x, 3) for x in G2['diff']) == [0.029, 0.033])
FZ = pd.read_csv(R + 'frozen/frozen_contrasts.csv'); FL = pd.read_csv(R + 'frozen/frozen_levels.csv', index_col=0)
claim('results, conclusion', 'design could not separate trained from frozen blocks: all twelve frozen contrasts inconclusive (Holm)', f'{len(FZ)} contrasts, min Holm p {FZ.p_holm.min():.3f}',
      '12 contrasts, all Holm >= 0.05', len(FZ) == 12 and (FZ.p_holm >= 0.05).all())
claim('results', 'frozen blocks did not move; 25 runs each', f"change fq4 {FL.loc['fq4'].change_block:.1e}, fcl4 {FL.loc['fcl4'].change_block:.1e}; runs {int(FL.loc['fq4'].runs)}, {int(FL.loc['fcl4'].runs)}",
      'change < 1e-6, 25 runs', FL.loc[['fq4', 'fcl4']].change_block.abs().max() < 1e-6 and (FL.loc[['fq4', 'fcl4']].runs == 25).all())
EM = pd.read_csv(R + 'frozen/entanglement_init_summary.csv', index_col=0)
claim('results', 'entanglement at initialization above trained mean: Q4 0.866 vs 0.764, Q8 0.934 vs 0.914', '; '.join(f"{m} {r['mean']:.4f} vs {r.trained_mean:.4f}" for m, r in EM.iterrows()),
      'init mean > trained mean; rounded values match', (EM['mean'] > EM.trained_mean).all() and [round(x, 3) for x in EM['mean']] == [0.866, 0.934] and [round(x, 3) for x in EM.trained_mean] == [0.764, 0.914])
claim('results', 'code replacement: fQ4, fCl4 0.063, 0.074 (mean code) and 0.093, 0.115 (other code); Q4, Cl4 0.065, 0.057 and 0.101, 0.097',
      str(FL.loc[['fq4', 'fcl4', 'q4', 'cl4'], ['drop_const', 'drop_swap']].round(4).values.tolist()), 'rounded to three decimals',
      [round(x, 3) for x in FL.loc[['fq4', 'fcl4', 'q4', 'cl4'], 'drop_const']] == [0.063, 0.074, 0.065, 0.057]
      and [round(x, 3) for x in FL.loc[['fq4', 'fcl4', 'q4', 'cl4'], 'drop_swap']] == [0.093, 0.115, 0.101, 0.097])
EQ = pd.read_csv(R + 'equal_k_contrasts.csv'); q8 = EQ[EQ.contrast == 'q8_k100 - q8'].iloc[0]
claim('results', 'Q8 at k=100 scored 0.021 below barely trained Q8 (-0.037 to -0.003), Holm p 0.077', f"{q8['diff']:.4f} ({q8.ci95_lo:.4f} to {q8.ci95_hi:.4f}), Holm {q8.p_holm:.4f}; Q8 change {S[(S.model == 'q8') & (S.plan == 'B')].change_block.mean():.4f}",
      'rounded as stated, not significant, Q8 change < 0.01', round(q8['diff'], 3) == -0.021 and round(q8.ci95_lo, 3) == -0.037 and round(q8.ci95_hi, 3) == -0.003 and round(q8.p_holm, 3) == 0.077 and q8.p_holm >= 0.05
      and S[(S.model == 'q8') & (S.plan == 'B')].change_block.mean() < 0.01)
pz = F[(F.family == 'PC2') & (F.dataset == 'busi') & (F.contrast == 'id4 - z4')].iloc[0]
claim('abstract, discussion', 'zeroing the code cost 0.038 Dice against the identity slot (BUSI)', f'{pz["diff"]:.4f}, Holm {pz.p_holm:.4f}', 'rounds to 0.038, Holm < 0.05',
      round(pz['diff'], 3) == 0.038 and pz.p_holm < 0.05)
slot = L[(L.plan == 'A') & L.model.isin(['q4', 'qp4', 's4', 'tr4', 'cl4', 'id4'])]
nos = L[(L.plan == 'A') & (L.model == 'full')].set_index('dataset').dice
low = min((slot[slot.dataset == d].dice - nos[d]).min() for d in ('busi', 'busbra', 'breast'))
claim('abstract', 'on lesion images, all slot models scored higher than No-slot (mean Dice, three datasets)', f'smallest margin {low:.4f}', '> 0 on every dataset', low > 0)
FO = pd.read_csv(R + 'post_hoc/f1_without_fold1.csv')
from analysis import holm as _holm  # noqa: E402
claim('methods, results', 'without the test images of fold model 1, no H1 contrast significant after Holm; same three protocol-rule equivalences',
      f'min Holm p {min(_holm(FO.p.values)):.3f}; equivalent {int(((FO.ci90_lo > -0.02) & (FO.ci90_hi < 0.02)).sum())}', 'all >= 0.05; 3',
      min(_holm(FO.p.values)) >= 0.05 and ((FO.ci90_lo > -0.02) & (FO.ci90_hi < 0.02)).sum() == 3)
NS = pd.read_csv(R + 'noskip/noskip_contrasts.csv'); NL = pd.read_csv(R + 'noskip/noskip_levels.csv')
g = lambda d, c: NS[(NS.dataset == d) & (NS.contrast == c)].iloc[0]
z = g('busi', 'z4 - id4')
claim('results, discussion', 'host without deepest skip: Z4-Id4 on BUSI -0.003 (-0.028 to 0.021), not informative; BUS-BRA -0.060 and BrEaST -0.038 lower; Mc4 undetected everywhere; BUSI Dice 0.550-0.580',
      f"{z['diff']:.4f} ({z.ci95_lo:.4f}, {z.ci95_hi:.4f}); {g('busbra','z4 - id4')['diff']:.4f}; {g('breast','z4 - id4')['diff']:.4f}", 'rounds as stated',
      (round(z['diff'], 3), round(z.ci95_lo, 3), round(z.ci95_hi, 3)) == (-0.003, -0.028, 0.021) and z.verdict == 'inconclusive'
      and round(g('busbra', 'z4 - id4')['diff'], 3) == -0.060 and g('busbra', 'z4 - id4').verdict == 'lower'
      and round(g('breast', 'z4 - id4')['diff'], 3) == -0.038 and g('breast', 'z4 - id4').verdict == 'lower'
      and all(g(d, 'mc4 - id4').verdict == 'inconclusive' for d in ('busi', 'busbra', 'breast'))
      and (round(NL.dice_busi.min(), 3), round(NL.dice_busi.max(), 3)) == (0.550, 0.580))
D = 'results/stats/review_d1/'
DL = pd.read_csv(D + 'h2_detected_aggregate_levels.csv'); DC = pd.read_csv(D + 'h2_aggregate_contrasts.csv')
MS = pd.read_csv(D + 'margin_sensitivity.csv'); LO = pd.read_csv(D + 'f1_loso.csv'); BC = pd.read_csv(D + 'f1_by_class.csv')
dl = lambda m: DL[(DL.dataset == 'busi') & (DL.model == m)].iloc[0]
claim('abstract, results', 'four-value slot missed fewer lesions than No-slot (BUSI detection)', f"{dl('q4').detected:.3f}, {dl('tr4').detected:.3f} vs {dl('full').detected:.3f}", 'slot > No-slot', min(dl('q4').detected, dl('tr4').detected) > dl('full').detected)
claim('results', 'Dice over detected lesions: No-slot 0.682, Tr4 0.673, Q4 0.678', f"{dl('full').dice_detected:.4f}, {dl('tr4').dice_detected:.4f}, {dl('q4').dice_detected:.4f}", 'rounds as stated',
      (round(dl('full').dice_detected, 3), round(dl('tr4').dice_detected, 3), round(dl('q4').dice_detected, 3)) == (0.682, 0.673, 0.678))
ac = lambda c: DC[(DC.dataset == 'busi') & (DC.contrast == c)].iloc[0]
claim('results', 'aggregate Dice gains over No-slot 0.025 (Tr4) and 0.028 (Q4), Holm p 0.028 and 0.037', f"{ac('tr4 - full')['diff']:.4f} p {ac('tr4 - full').p_holm:.4f}; {ac('q4 - full')['diff']:.4f} p {ac('q4 - full').p_holm:.4f}", 'rounds as stated',
      (round(ac('tr4 - full')['diff'], 3), round(ac('q4 - full')['diff'], 3), round(ac('tr4 - full').p_holm, 3), round(ac('q4 - full').p_holm, 3)) == (0.025, 0.028, 0.028, 0.037))
fp = N[N.model.isin(['q4', 'tr4']) & (N.plan == 'A')] if 'plan' in N.columns else None
m1 = MS[(MS.margin == 0.01) & (MS.family == 'F1')]; m3 = MS[(MS.margin == 0.03)]
v = lambda d: d.verdict.str.contains('difference|non-inferior')
base = MS[MS.margin == 0.02].set_index(['family', 'contrast']).verdict
key = lambda t: (('higher' in t), ('lower' in t), ('non-inferior' in t))
chg = sum(key(r.verdict) != key(base[(r.family, r.contrast)]) for _, r in MS.iterrows())
claim('results', 'margin 0.01: no H1 equivalence on BUSI; margins 0.01/0.03 change no test of difference or noninferiority', f"BUSI H1 equivalent at 0.01: {int(m1.verdict.str.contains('equivalent').sum())}; changed non-equivalence verdicts: {chg}", '0; 0',
      m1.verdict.str.contains('equivalent').sum() == 0 and chg == 0)
dev = max(abs(LO.loso_min - LO['diff']).max(), abs(LO.loso_max - LO['diff']).max())
claim('results', 'leaving out one seed moved each H1 estimate by at most 0.007; no H1 contrast significant within benign or malignant', f'max shift {dev:.4f}; min Holm p by class {BC.p_holm.min():.3f}', '<= 0.007; >= 0.05', round(dev, 3) <= 0.007 and BC.p_holm.min() >= 0.05)
T = pd.DataFrame(rows)
T.to_csv(R + 'rev7/claim_table.csv', index=False)
pd.set_option('display.width', 250, 'display.max_colwidth', 90)
print(T.to_string(index=False))
assert T.holds.all(), 'a claim does not hold'
print('ALL CLAIMS HOLD')
