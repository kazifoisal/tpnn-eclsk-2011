# Longitudinal Forecasting of Cognitive–Physical Growth Imbalance from Kindergarten to Fifth Grade with a Twin-Pathway Neural Network: Evidence from ECLS-K:2011

## Code and results deposit — README

**Authors:** Kazi Md. Foisal, Rafid Haque — Department of Computer Science and Engineering, Atish Dipankar University of Science and Technology (ADUST), Dhaka, Bangladesh.
**Corresponding author:** kazimdfoisal2236@gmail.com
**Target venue:** IEEE MIAC 2027 (submission deadline 15 January 2027). The accompanying paper is 6 pages, IEEE two-column format.
**Status:** results are from the verified full run (29 November 2026). This README was prepared 29 November 2026 so the deposit is ready to upload; see "To do before depositing" below.

**Citation / DOI:** 10.5281/zenodo.24788431 — https://doi.org/10.5281/zenodo.24788431 (Zenodo archive of GitHub release v1.1, 3 December 2026; code at https://github.com/kazifoisal/tpnn-eclsk-2011). A bare Google Colab / Drive link is not a citable code reference.

## What this deposit contains

| File | What it is |
|---|---|
| `TPNN_research_colab_PUBv2_FULL.ipynb` | The full analysis notebook (49 cells, `QUICK_MODE=False`). Run this to reproduce every result. |
| `paper2_draft.md` / `TPNN_ECLSK_IEEE_Paper.pdf` | The 6-page IEEE paper draft built only from the full-run numbers. |
| `results/` (full results archive) | All JSON result files, the 15 Section 13 table CSVs, 5 figures, per-seed model weights (seeds 0–9, `.pt`), and `predictions_test.npz`, as produced by the full run. |
| `results/requirements_pub.txt` | Full environment package list from the run. |
| `results/env_info.json` | Environment, configuration fingerprint and split definition. |
| `FULL_VERIFICATION.md` | Independent check of the full-run zip against the run report (29 November 2026): every table value verified. |

## Data (not included — download it; the notebook does this in Section 1)

The study uses the NCES ECLS-K:2011 Kindergarten–5th Grade public-use file, a de-identified federal dataset. The data file itself is **not** bundled in this deposit; download it from the official source:

- **Main file:** `ChildK5p.zip` (482,830,462 bytes, SHA-256 `5ea3967415752fa6c94a5faae5961608b6de117435c3aa6114a319d277a5ddc6`), from https://nces.ed.gov/ecls/data/2019/ChildK5p.zip (NCES 2019-050)
- **Layout file:** `ECLSK2011_K5PUF.dct`, from the same NCES directory
- **CDC growth reference:** CDC stature-for-age LMS table `statage.csv`, from https://www.cdc.gov/growthcharts/data/zscore/statage.csv

Accessed 29 November 2026. Cohort: 18,174 children in the file; analytic n = 11,074 (60.9%) after complete-case filtering. Inputs come strictly from kindergarten, Waves 1–2; targets are 5th-grade (Wave 9) reading/mathematics IRT scores and CDC-2000 height-for-age z-scores, and their difference (growth imbalance). Evaluation is school-grouped (70/15/15 train/val/test, test n = 1,649; no school in more than one split). Twenty-five twin pairs were grouped via `TWIN_ID` so twins never split across splits.

## How to reproduce

1. Open `TPNN_research_colab_PUBv2_FULL.ipynb` in Google Colab (or Jupyter with the environment below).
2. Run all cells with `QUICK_MODE=False`. The notebook downloads the data files above, builds the cohort, runs the leakage/determinism audits, trains 9 models over 10 seeds with equal 12-configuration tuning budgets (300 epochs), and writes every result to `results/`.
3. Section 13 reads every reported number from the saved JSON files — no number in the paper is typed by hand. The number-to-file provenance map is in `results/provenance.json`.

**Environment of the verified full run:** Python 3.13.18, torch 2.14.1+cpu, numpy 2.4.6, pandas 2.2.3, scipy 1.16.3, scikit-learn 1.6.1, on CPU (T4 GPU unavailable for that run), 2 CPUs, ~1h 46m compute. The full `pip freeze` is in `results/requirements_pub.txt`. The quick smoke-test mode (`QUICK_MODE=True`, 3 seeds) is for checking the notebook runs — its numbers must not be cited in a paper.

## Verified headline results (full run, 10 seeds, test n = 1,649)

TPNN without a disparity loss (λ = 0) has the best point estimates on all three standard targets:

| Target | TPNN λ = 0 (R²) | Ridge (R²) | Gradient boosting (R²) |
|---|---|---|---|
| Cognitive | **0.6865 ± 0.0029** | 0.647* | 0.680* |
| Physical | **0.7047 ± 0.0024** | 0.7089† | 0.699* |
| Imbalance | **0.6709 ± 0.0025** | 0.6574 | 0.661* |

\* Ridge / HGB values as reported in the paper draft; † Ridge is the best non-neural model on physical. Full tables (standard, hard variant, 5-fold school-grouped CV, subgroups, calibration) are in the Section 13 CSVs in `results/`.

**Honest limit — read before citing:** the imbalance lead over the linear and gradient-boosting baselines is **not** statistically significant after whole-family Holm correction across all 138 comparisons (p = 1.0 vs OLS/Ridge/HGB; p = 0.061 vs TPNN λ = 2). The cognitive lead over the linear baselines **is** significant under the same correction (p = 0.014). The disparity loss (λ = 2) hurts rather than helps, and tuning itself selects λ = 0. In the hard variant (all earlier achievement and body measures removed) imbalance R² falls to 0.30, and on gain targets that remove persistence entirely it is 0.23 — most of the level skill is persistence. The paper states all of this plainly.

**Overfitting check:** TPNN λ = 0 train–test MSE gaps are +0.008 (cognitive), −0.008 (physical), +0.012 (imbalance) — no overfitting. HGB shows mild overfitting on imbalance (+0.152). Calibration: Platt ECE 0.0098, Brier 0.3188. Subgroup note: cognitive error is lower for girls than boys (female MSE 0.2671, n = 806; male MSE 0.3542, n = 843) — reported, not hidden.

## Ethics and intended use

Secondary analysis of a de-identified public-use dataset; no contact with children. Predictions are for population screening triage only, never individual diagnosis.

## Author contributions

K. M. Foisal — conceptualisation, data curation, software, formal analysis, writing (original draft). R. Haque — supervision, methodology, writing (review and editing). Both authors approved the final manuscript. _Confirm the contribution split with R. Haque before depositing — it is as written in the paper draft, not yet separately confirmed with him._

## To do before depositing

1. ~~Confirm the licence with both authors (suggested: MIT for code, CC BY 4.0 for text — not yet decided)~~ — DECIDED 30 Nov 2026: MIT for code (`LICENSE`), CC BY 4.0 for text (`LICENSE-CC-BY-4.0.txt`).
2. ~~Choose the deposit route: GitHub release, Zenodo, or both (Zenodo gives the citable DOI)~~ — DECIDED 30 Nov 2026: both — GitHub release + Zenodo (Zenodo archives the GitHub release and mints the DOI). Deposit bundle ready: `eclsk-deposit.zip` (13 MB: notebook, README, paper, verification, both licences, results + figures).
3. ~~Upload the notebook + this README + the `results/` archive; paste the DOI at the top of this file and into the paper's Code Availability statement.~~ — DONE 30 Nov 2026: v1.0 released on GitHub, archived on Zenodo as DOI 10.5281/zenodo.24662407; DOI pasted here and in the paper's Code Availability statement.
4. ~~Still open from the paper checklist: verify the W9C19P_20 survey weight and X12 composite definitions against the NCES 2019-051 User's Manual~~ — VERIFIED 30 Nov 2026 (see note in `TPNN_research_colab_PUBv2_FULL.ipynb`, M20 cell): W9C19P_20 is a fifth-grade full-sample weight, Manual ch. 4 Exhibit 4-3 and Table 4-19, codebook label "W9 (C1C2C9)(P1_P2) FS WGT" — nonresponse adjustments for child assessments C1, C2, C9 and parent interviews P1, P2, exactly the sources used. X12 composites are base-year (rounds 1–2) composites: SES from five components — both parents' education, both parents' occupational prestige, household income (Manual ch. 7, §7.5.2, p. 7-50, documented for X9SESL_I; same construction for X12SESL); X12LANGST is the base-year home-language composite (§7.5.1.9); X12PAR1ED_I is the imputed parent-1 education composite (`_I` = NCES-imputed, flag IFX12PAR1ED). Note: the Manual is NCES 2019-051; 2019-050 is the data file.

## v1.1 (released 3 Dec 2026 as GitHub release v1.1; Zenodo DOI 10.5281/zenodo.24788431)

External-audit fixes applied after the v1.0 deposit: placeholder rule narrowed to the 7 NCES designated non-school IDs (9100, 9993, 9994, 9995, 9997, 9998, 9999); determinism (cell 15) and random-label (cell 19) checks moved from test to validation; "pre-registered" → "fixed analysis plan" (plan fixed after FIXED/v1/QUICK runs, not externally registered); primary outcomes are cognitive and physical MSE, imbalance derived/secondary; "parameter-matched" → "width-matched"; early-stopping, CV grouping and test-evaluation-count text corrected; AI disclosure (Antigravity, Muse AI) added to the paper. S9-grouped full benchmark ran 1 Dec 2026 (all 49 cells, T4, 10 seeds); the run's `results_s9/*.json` files were lost when Colab reclaimed the runtime, so v1.1 ships the recovered executed notebook and the verified primary-vs-S9 comparison JSON in `results_s9/` (see its README for provenance). Paper pass 2 adds §V.F (S9 sensitivity) and pass 3 is a light humanising edit with no numbers changed; one ablation sentence (§V.C) was corrected to match Table I (on physical, Ridge leads outright and only TPNN λ = 0 clearly beats gradient boosting, 0.705 vs 0.699). `.zenodo.json` names both authors (Kazi Md. Foisal, Rafid Haque) with the correct affiliation (Atish Dipankar University of Science and Technology) so the v1.1 Zenodo record credits both.
