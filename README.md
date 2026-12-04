# busi-quantum-bottleneck

Protocol, code and results for the study **"Does a Quantum Bottleneck Help Breast Ultrasound Segmentation? A Prespecified Comparison With Classical Layers in a Low-Information U-Net Slot"** (S. Parii, A. Tujammal, A. Iqbal, R. Ashraf, F. Aadil).

A simulated circuit with four qubits in the bottleneck slot of a U-Net is compared, in the same slot and from the same initial weights, with five controls: the same circuit without CNOT gates (Qp), a layer that spans the full Fourier series of the circuit (S), a trigonometric layer (Tr), a dense layer (Cl) and an identity mapping (Id). The analysis plan was fixed before the first main run (`protocols/PROTOCOL_busi_prespecified.txt`); later deviations and analyses outside the protocol are listed in `protocols/ADDENDUM_2026-11-27.txt`, `protocols/ADDENDUM_2026-11-28.txt` and `protocols/ADDENDUM_2026-12-02.txt`; the second and third addenda fixed the analysis of the runs of notebooks 08 and 09 before they started.

Archived on Zenodo (all versions): https://doi.org/10.5281/zenodo.24536630; version 1.0.0: https://doi.org/10.5281/zenodo.24536631; version 1.3.0: https://doi.org/10.5281/zenodo.24726681; version 1.3.1: https://doi.org/10.5281/zenodo.24728239; version 1.4.0: https://doi.org/10.5281/zenodo.24779779; version 1.5.0: https://doi.org/10.5281/zenodo.24845884. Version 1.6.0 adds post hoc analyses of the stored runs (`analysis/review_d1.py`, `analysis/make_supp_d1.py`, `results/stats/review_d1`: margin sensitivity, leave-one-seed-out and by-class estimates of F1, and F2 with Dice over detected lesions and aggregate Dice; Supplementary Tables S34 to S36) and matches the submitted article. Version 1.5.0 added the runs of notebook 10 (host without the deepest skip connection; `results/noskip`, `results/stats/noskip`, analysis fixed in `protocols/ADDENDUM_2026-12-03.txt` before the runs) 

No image data are stored in this repository. BUSI, BUS-BRA and BrEaST are downloaded from their original sources (protocol, Section 2; manuscript, Data availability).

## Contents

| Folder | Content |
|---|---|
| `protocols/` | The prespecified protocol (data cleaning, folds, models, training, run plans, metrics, statistics, claims) and three dated addenda with deviations and exploratory analyses |
| `src/` | `qsim.py` state-vector simulator; `qbus.py` models, blocks, training and bottleneck audit; `prep.py` data preparation; `runner.py` run list and Drive lock files; `analysis.py` statistics of protocol Section 7; `qnoise.py` density-matrix noise model; `noise_run.py` noise test; `qual_run.py` qualitative examples |
| `tests/` | Checks of the simulator and of the noise model against an independent implementation |
| `notebooks/` | Google Colab notebooks: `00_data_prep`, `01_train` and `01_train_B` (training, two sessions), `02_collect`, `02b_split_busbra`, `03_noise` (exploratory noise test), `04_qualitative` (examples of Fig. 6), `05_equal_k` (exploratory rerun of Qp4 and Q8 with k = 100, run in two sessions), `06_min_epochs` (retraining of the 23 plan C runs that stopped before epoch 30), `07_rev2_equal_k_positive_control` (Tr4 and Tr8 with k = 100, zero slot Z4), `08_rev3_graded_control_factor_reselection` (slots keeping 3, 2 or 1 code values; factor reselection over three seeds and two folds) |
| `analysis/` | Scripts that turn the result files into the tables and figures of the manuscript |
| `results/data/` | Files written by `02_collect`: split of every BUSI image (`busi_manifest.csv`), summary of every run (`summaries.csv`), Dice of every test image in every run (`test_busi`, `test_busbra`, `test_breast`), normal images, code replacement, finite shots, selected learning rate factors (`plan_decision.json`) |
| `results/stats/` | Statistics computed from `results/data/` |
| `results/noise/` | Exploratory noise test: Dice of every BUSI image for every run, noise level and number of shots |
| `results/qualitative/` | Check of the seven retrained models used for Fig. 6 |
| `results/min30/` | Output of notebook 06: the 23 plan C runs retrained with the protocol minimum of 30 epochs (these runs are also merged into `results/data/` and used in every result) |
| `results/original23/` | The original versions of these 23 runs, which stopped after 21 to 28 epochs, kept for Supplementary Table S12 |
| `results/k100/` | Exploratory rerun with equal factors: per-run summaries and per-image Dice of Qp4 and Q8 with k = 100 |

## Reproducing the tables and figures

```
python src/analysis.py results/data results/stats            # model levels, all contrasts, audit, costs (protocol Section 7)
python analysis/gap.py results/data results/stats/gap_contrasts.csv          # exploratory gap contrasts
python analysis/noise.py results/noise/noise_q4.csv.gz results/stats/noise_contrasts.csv   # exploratory noise test
python analysis/equal_k.py results/data results/k100 results/stats/equal_k_contrasts.csv   # exploratory rerun with equal factors
python analysis/rev2.py results/data results/k100 results/rev2 results/stats/rev2            # Table S21
python analysis/rev3_existing.py results/data results/rev2 results/stats/rev3              # Tables S19, S22 and the 500-pixel column of S15
python analysis/min_epochs.py results/data results/original23 results/stats/min30   # Supplementary Table S12
python analysis/rev7_posthoc.py results/stats results/stats/rev7                 # Supplementary Tables S26 (reselection runs) and S27 (design effect)
python analysis/claim_check_p3.py                                                  # claim table of the abstract and conclusion
RESULTS=results/stats/ DECISION=results/data/plan_decision.json OUT=out python analysis/tabs2.py
RESULTS=results/stats/ OUT=out python analysis/figs2.py
```

| Manuscript | Source |
|---|---|
| Table 3 (model levels), Supplementary Table S1 | `results/stats/model_levels.csv`, `analysis/tabs2.py` |
| Table 4 (F1 and F2 contrasts), Fig. 4, Supplementary Table S2 | `results/stats/contrasts.csv`, `analysis/tabs2.py`, `analysis/figs2.py` |
| Fig. 5 (seeds), Supplementary Fig. S1 (training fractions) | `results/stats/contrasts.csv`, `analysis/figs2.py` |
| Table 5 (bottleneck audit), Supplementary Table S3 | `results/stats/audit.csv`, `analysis/tabs2.py` |
| Fig. 6 (qualitative examples) | `notebooks/04_qualitative.ipynb`, `analysis/fig_qual.py` (needs the prepared images, which are not redistributed) |
| Supplementary Table S4 (gap contrasts) | `results/stats/gap_contrasts.csv`, `analysis/gap.py` |
| Supplementary Table S5 (noise test) | `results/stats/noise_contrasts.csv`, `analysis/noise.py` |
| Supplementary Tables S6 to S10 | `analysis/tabs2.py` from `results/stats/` and `results/data/` |
| Supplementary Table S11 (equal factors) | `results/stats/equal_k_contrasts.csv`, `results/stats/equal_k_levels.csv`, `analysis/equal_k.py` |
| Supplementary Table S12 (reported F3 against the original 23 runs) | `results/stats/min30/`, `results/original23/`, `analysis/min_epochs.py` |
| Normal images, costs, classes, sensitivity analysis | `normals_fp.csv`, `costs.csv`, `by_class_planA.csv`, `contrasts_no_annotated.csv` in `results/stats/` |

| Supplementary Tables S26 and S27, claim table | `results/stats/rev7/`, `analysis/rev7_posthoc.py`, `analysis/claim_check_p3.py` |

Running `src/analysis.py` on `results/data` reproduces every file in `results/stats/` exactly.

Names: the code and the protocol call the families of contrasts F1 to F4 and the network without the slot `full`; the manuscript calls them H1 to H4 and No-slot. `results/stats/rev7/reselection_runs.csv` holds the validation losses of the 90 reselection runs of notebook 08.

## Environment

Python 3.13, TensorFlow 2.21, Keras 3.13 and NumPy 2.4 on Google Colab with NVIDIA T4 GPUs. The statistics need only NumPy and pandas.

## Citation

See `CITATION.cff`. License: MIT (`LICENSE`).
