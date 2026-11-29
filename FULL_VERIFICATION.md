# FULL Run Verification — 29 Nov 2026

Source zip: `browser_downloads/sess-903371085/browser-download-20261129T130345.444353295Z-0-TPNN_results.zip`
(12,390,539 bytes), extracted to `eclsk-audit/full-results/` — 140 files: 5 figures,
15 Section 13 table CSVs, all JSONs, per-seed .pt weights (seeds 0–9), predictions_test.npz.
Run: PUBv2 FULL, QUICK_MODE=False, 10 seeds, 12 tuning configs, 300 epochs,
20,000 bootstrap iters, CPU (T4 GPU unavailable), no Drive, 1h46m compute.
All 26 code cells ran, no errors. Notebook: https://colab.research.google.com/drive/1GIEqEa0qEgfrlTnOSOwG3LfYk4fmd37r

## Verified against the browser report — all match exactly
- table_main_regression.csv (standard, test n=1,649, 10 seeds): TPNN lam0 best on all
  three targets — Cog R² 0.6865±0.0029, Phy R² 0.7047±0.0024, Imb R² 0.6709±0.0025
  (MSE 0.3092 / 0.2957 / 0.6155). TPNN full lam2: 0.6736 / 0.6993 / 0.6632.
  Ridge best non-NN on Phy (0.7089). OLS/Ridge Imb R² 0.6561 / 0.6574.
- table_hard_regression.csv (8 rows): lam0 best Cog (R² 0.5596), TPNN full best Imb
  (R² 0.2987), HGB best Phy (R² 0.0533). Physical R² collapses to ~0.04–0.05 as designed.
- 5-fold school-grouped CV (15 fold-seeds): lam0 best Cog R² 0.6532 and Macro-F1
  0.6826; Plain MLP best Imb MSE 0.6709 (lam0 0.6732); Ridge/HGB best Phy MSE.
- test_evaluation_count.json: 15 held-out + 5 CV = 20 sites — the Cell 43 guard
  worked; NOT overwritten to 0 (the QUICK-run resume bug is fixed).
- Lambda tuning: grid [0, 0.5, 1, 2, 4], best lambda 0.0 standard (val Cog+Phy MSE
  0.6594, Imb MSE 0.6648), 0.5 hard; diagnostic only, benchmark kept lam=2.0.
- Platt calibration primary, validation-fitted; ECE (10 bins) 0.0098, Brier 0.3188.
- Subgroups (TPNN, sex): female n=806 Cog MSE 0.2671 / Imb 0.5738; male n=843 Cog
  MSE 0.3542 / Imb 0.6521. Sex gap persists in FULL run — report it, do not hide it.
- Sanity checks passed. Young Lives skipped cleanly (Safeguarded, not supplied).

## Overfitting / underfitting (train-vs-test MSE gaps, test minus train)
- TPNN lam0: Cog +0.0084, Phy −0.0077, Imb +0.0122 — no overfitting.
- TPNN full lam2: Cog +0.0017, Phy −0.0145, Imb +0.0299 — no overfitting.
- HGB: Cog +0.0760, Phy +0.0573, Imb +0.1517 — mild overfitting on imbalance,
  largest gap of any model (same pattern as QUICK, now 10 seeds).
- Plain MLP Imb +0.0653, shared trunk Imb +0.0616 — mild.
- OLS/Ridge: negative gaps (test better than train) — no overfitting; lower
  capacity, expected.

## Significance — the honest limit (must be in the paper)
- Per-table Holm (24 comparisons, TPNN full vs others, imbalance): TPNN full beats
  Mean + Persistence (p 0.0024); NOT vs OLS / Ridge / HGB (p 1.0); lam0 beats
  lam2 (diff +0.01445, p 0.0098).
- Whole-family Holm (138 comparisons, holm_all.json, standard imbalance):
  TPNN full vs Mean/Persistence still significant (0.0138); vs OLS/Ridge/HGB/MLP/
  shared NOT significant; vs lam0 raw p 0.0007 but whole-family Holm p 0.0609 —
  NOT significant after full multiplicity correction.
- Paper claim must therefore be: TPNN lam0 has the best point estimates on all
  three standard targets and wins CV, but its imbalance lead over the linear and
  gradient-boosting baselines is NOT statistically significant after Holm
  correction. Do not claim a significant imbalance win over OLS/Ridge/HGB.
  Cognitive lead is the stronger story (check standard-cognitive Holm rows when
  drafting).

## What remains before submission
- Write paper #2 draft (IEEE, MIAC 2027, deadline 15 Jan 2027) from FULL numbers only.
- Reconcile primary-outcome tension (CFG primary_outcome = imbalance MSE vs R5
  cog/phy-first presentation) explicitly in the paper.
- Verify W9C19P_20 and X12 composite definitions against NCES 2019-050 User's Manual.
- 15-point checklist in paper2_readiness.md §3C; deposit notebook + README on
  GitHub/Zenodo for a citable code link; agree author contributions with Rafid Haque.
