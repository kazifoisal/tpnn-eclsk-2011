# Audit response — TPNN / ECLS-K:2011 (30 Nov 2026)

Reviewer audit received 30 Nov 2026, checked line-by-line against the current
files (FULL notebook `TPNN_research_colab_PUBv2_FULL.ipynb`, FULL results in
`eclsk-audit/full-results/results/`, draft `paper2_draft.md`, NCES User's Manual
2019-051 in `manual-check/`). No numbers below are typed from memory: every
result value is copied from a saved JSON. No paper rewrite has been made —
the paper is on hold until the user approves the results (Step 5).

## 0. Verdict in one paragraph

The audit is largely right, and most of what it flags was already known and
already disclosed in the paper — but three of its findings are new and real,
one of its "unverified" items is now verified, and one item needs a new
compute run to close. New: (1) the early-stopping text says cog+phy but the
code stops on cog+phy+imb; (2) the test-evaluation text says 13 sites but the
file lists 15; (3) the winning λ=0 model is 2.4× larger than the λ=2 model
(12,546 vs 5,250 params), so the λ comparison is confounded by size.
Already verified since the audit was written: W9C19P_20 and the X12
composites against the NCES manual (30 Nov 2026). Needs a new run: the
S9-grouped split was never re-run with models — only component counts were
logged, and the S9-overlap diagnostic shows 117 fifth-grade schools in both
train and test.

## 1. Leakage and dataset — what checks out (all confirmed)

- Targets are Wave 9 (`X9RSCALK5`, `X9MSCALK5`, `X9HEIGHT`); standard inputs
  are kindergarten Waves 1–2 only. Horizon analyses add Waves 4 and 7 as
  inputs (later waves, earlier than the Wave 9 target — legitimate).
  `S9_ID`, `PSUID`, `CHILDID` are never features.
- Preprocessing (target standardisation, imputation, scaling) is fit on
  train only — verified in code: `SimpleImputer(...).fit(X_df.loc[tr_mask])`,
  `StandardScaler().fit(X_imp[tr_mask])`, persistence imputers fit on
  `tr_mask`. CV folds refit all of it per fold (see §2b).
- Split is school-grouped (union–find over S1/S2), zero overlap on child and
  school IDs asserted in code; `dataset_build.json`:
  `union_find_components = 891`, train 7,752 / val 1,673 / test 1,649.
- Leakage gates (`data_audit.json`, `leakage_check`, `passed: true`):
  `forbidden_name_hits: []`; max |r| input–target 0.73 (X2MSCALK5→cog,
  X2HEIGHT→phy), 0.49 (imbalance); no violations. OLS R² on targets 0.62–0.71,
  not near 1.0.
- Old Kaggle files are diagnostics only (`pitfalls_audit.json`); not used.

### Weak spots that are not true leakage — status

- **Test peeks (CONFIRMED).** `test_evaluation_count.json` lists
  `cell15_ols_determinism_check_test_R2` and `cell19_sanity_random_label_test_R2`
  as held-out-test evaluation sites. The determinism/random-label assertions
  do score the test split. They only raise errors (they change no decision),
  but the audit is right that they are test peeks. Cannot be undone without a
  re-run; must be disclosed as a limitation.
- **CV hyperparameters (CONFIRMED, already disclosed).** CV reuses
  hyperparameters tuned on the single split's validation set. The CV JSON
  itself says: "NOT fully nested and is slightly optimistic."
- **Platt mismatch (CONFIRMED as a caveat).** Platt is fitted on the
  validation TPNN seed-0 imbalance score and applied to the test ensemble
  mean — the code documents this itself. Fit is validation-only (see §2c),
  so it is not leakage; the seed-0-vs-ensemble distribution difference is a
  real wrinkle to disclose.
- **S9 overlap (CONFIRMED, by design).** `s9_overlap_diagnostic`:
  train∩val 100, train∩test 117, val∩test 22 fifth-grade schools shared
  across splits. Children in the same 5th-grade school can sit in train and
  test — by design under S1/S2-only grouping. Only component counts were
  logged (891 vs 497); no model was re-run on S9 grouping.
  `s9_split_sensitivity.json` does NOT exist in results/.
- **Twins/siblings (CONFIRMED).** `dataset_build.json`:
  `twin_pairs_grouped = 25`, `twin_ids_grouped = 25`,
  `twin_ids_not_in_analytic_sample = 1` (one twin whose pair member was
  excluded), `siblings_not_grouped = true` (no family ID exists in the file).
  The reviewer's check passes: the figure is 25 pairs, 1 twin outside the
  analytic sample.

## 2. Step 2 — code audit (code shown, not asserted)

### (a) Categorical reference level — NOT confirmed as asked

There is no reference level: the code uses `pd.get_dummies(...)` with no
`drop_first`, full-rank dummies, `<NA>` kept as an explicit category
(`categorical_missing_kept_as_NA_dummy: true`). But the dummy column set is
derived from the whole analytic sample (`pd.get_dummies(df_ana[cat]...)` in
the main build and again for the CV build), NOT from training rows only.
Practical impact is negligible (category membership carries no target
information; a test-only category is an all-zero column in training), but
under the strict "train-only" rule this item FAILS as written.

### (b) Preprocessing refit inside S9 split and CV folds — CONFIRMED for CV

- CV (cell 38): `groups_all = df_ana["group"].values` (S1/S2-only groups);
  per fold, `SimpleImputer(...).fit(x_df_cv.iloc[in_tr_idx])`,
  `StandardScaler().fit(x_imp_f[in_tr_idx])`, persistence imputers fit on
  `in_tr_idx`; fold-internal group-disjoint validation split for early
  stopping; group-overlap asserted per fold. CV JSON states refit explicitly.
- S9 split: there is no S9-split model run to refit inside — only the
  grouping sensitivity (component counts). Nothing to confirm there.
- Main split: imputer/scaler fit on `tr_mask` only (see §1).

### (c) Platt / isotonic / conformal — CONFIRMED fit on validation only

- Platt (primary): `_platt.fit(pva0[:, 2].reshape(-1, 1), _yval_tier)` —
  validation TPNN seed-0 imbalance score → tier; applied to the test
  ensemble mean. `tier_calibration.fitted_on = "validation split only
  (pva0, TPNN seed-0); never test"`.
- Isotonic: fit per tier on validation Gaussian probs, applied to test.
- Split-conformal: validation residuals of seed-0 TPNN
  (`_val_resid_imb = DATA["val"]["y"][:, 2] - pva0[:, 2]`).
- Caveat stands: seed-0 single-model validation output vs test ensemble
  mean are different distributions.

### (d) test_evaluation_count.json vs notebook text — MISMATCH (new)

- File: `n_held_out_test_sites = 15`, `n_cv_fold_held_out_sites = 5`,
  total 20 sites. The Cell 43 guard worked (not overwritten to 0).
- Notebook text (cell 47, Limitations): "13 held-out-test evaluation sites
  in a full run". The JSON's own note also says "13 expected".
- The 2 extra sites are the matched-dimension K-only horizon benchmarks
  (d141, d181). Text and note are stale; the file count (15) is the true
  count. Fix the text to 15.

### (e) Early stopping — PARTLY mismatched (new)

- Code (`train_nn`): training loss `(((pred - Y) ** 2).mean(0) * w).sum()`
  with `w = loss_weights(kind, lam)` — λ is in the training loss only.
  Validation: `vmse = ((pv - Yva) ** 2).mean(0)` (3 targets);
  `sel = float(vmse.sum())` — early stopping uses the UNWEIGHTED sum of
  cog + phy + imb MSE.
- Notebook text says early stopping uses MSE_cog + MSE_phy. That is wrong:
  the stopping sum includes imbalance MSE (which double-counts the branches,
  as the notebook itself notes elsewhere). Tuning selection across configs
  does use cog+phy validation MSE (per the tune code comment), so the
  text is right about tuning but wrong about early stopping.
- λ shapes only the training loss (and the logged `val_loss`); it does not
  enter the early-stopping criterion. That half of the task's statement is
  correct.

## 3. Problems that block submission — status of each

### Notebook file carries no results (TRUE, not blocking for the paper)

The local FULL notebook file has zero executed outputs in any code cell.
(The reviewer saw outputs in cells 29/33 — that is the Drive copy, which
kept some outputs before disconnects; the local file has none.) Results live
only in `results/` (140 files, verified against the run report in
`FULL_VERIFICATION.md`). The GitHub/Zenodo deposit (DOI
10.5281/zenodo.24662407) therefore contains code without outputs plus the
full results archive — acceptable as a code deposit. A GPU re-run would not
change the numbers' validity; CPU was used because the T4 GPU was
unavailable, runtime 1 h 46 min, 2 cores, local runtime fallback after the
Drive mount failed. Results were downloaded as a zip and verified file by
file. No re-run is needed on this ground alone.

### The validation evidence does not support a "TPNN wins" story (TRUE)

FULL run, test n = 1,649, 10 seeds (from `model_results.json` — see §4):
TPNN λ=0 is best on point estimates (Cog R² 0.6865, Imb R² 0.6709) and
Ridge wins physical (R² 0.7089). But the imbalance lead over OLS/Ridge/HGB
is NOT significant after Holm (per-setting p = 1.0; whole-family p = 1.0 vs
OLS/Ridge/HGB, p = 0.061 vs λ=2). The cognitive lead over linear baselines
IS significant (whole-family p = 0.014). The paper already says this
plainly. NEW wrinkle found in this audit: the λ=0 model has 12,546
parameters vs 5,250 for λ=2 (`complexity.json`) — tuning selected different
architectures per variant, so the λ=0-vs-λ=2 comparison is confounded by
size. The paper must disclose this; the "disparity loss hurts" claim cannot
rest on a same-size comparison.

### "Parameter-matched" is false (TRUE)

`complexity.json`: TPNN 5,250; shared trunk 33,199; plain MLP 33,289
(+532% vs TPNN). The paper already carries the caveat ("the size control is
not exact at the operating point") but still calls the MLP
"parameter-matched" in the Related Work paragraph. Per the task, rename it
"width-matched MLP" everywhere (the MLP's hidden width matches the
twin pathways' combined width; its parameter count does not).

### "Pre-registered" is not accurate (TRUE)

Nothing was registered. `CFG["primary_outcome"]` was written after the
FIXED/v1/QUICK runs on the same data, and the split rule changed after
those runs (M01: S1/S2-only). The notebook (cells 0, 1, 4, 21, 41, 42, 43)
and the paper draft ("four pre-registered ablations", Limitations item 7)
both use "pre-registered". Per Step 6: call it a "fixed analysis plan",
disclose it was fixed after earlier exploratory runs on the same data, and
set the primary outcomes to cognitive and physical MSE, with imbalance
derived and secondary. Cog–phy correlation is only 0.05 (train 0.0515, test 0.0593, from
`data_audit.json`), so imbalance error is mostly the sum of the two branch
errors — the paper already states this.

### Stale text (CONFIRMED — three items, all text-only fixes)

1. CV grouping string (`cv5_school_grouped.json`, `grouping`): says
   "GroupKFold on disjoint union-find school clusters (S1_ID, S2_ID, S9_ID;
   excluding 9xxx)" — but the CV code uses `df_ana["group"]`, built with
   S1/S2 only. Fix the string to S1/S2 only.
2. Limitations cell 47 opens "within six explicit boundaries" but lists 16
   numbered items. Fix the number to 16. (The paper draft's "Seven
   limitations" is its own count and is correct within the paper.)
3. Test-evaluation text says 13 sites; the file has 15 (see §2d). Fix to 15.
4. Early-stopping text says cog+phy; code uses cog+phy+imb (see §2e).

### Statistics need care (TRUE — mostly already disclosed)

- Wilcoxon over seeds on one fixed test set is in `stats.json`
  (`p_seed_wilcoxon`, e.g. 0.00195 for TPNN vs Mean on cognitive). It does
  not test generalisation (deterministic baselines have 0 seed variance).
  The paper's primary inference is the cluster bootstrap; the Wilcoxon
  should be dropped or labelled as seed-stability only.
- Holm runs over 24 comparisons per setting including MeanPredictor
  (`stats.json`, `n_comparisons = 24`); whole-family Holm covers 138
  (`holm_all.json`). Scope is stated in the JSON (`holm_scope`) — the paper
  must keep that scope statement.
- Ten seeds vary only initialisation, not the split. CV (5 folds × 3 seeds)
  varies the split and agrees with the hold-out ranking on cognitive.
- Tiers: threshold ±1.0 SD on true-label spread; predictions shrink toward
  zero. Ensemble per-class recall for the minority tier
  (physical>cognitive) is 0.536 (`ensemble_results.json`); macro-F1 0.697.
  No AUC/PR was computed. The paper states tiers are statistical, not
  clinical — keep that, and do not oversell tier classification.

## 4. Step 4 — raw results (no interpretation)

### model_results.json — standard, per-seed mean, test n = 1,649

| Model | Cog MSE / R² | Phy MSE / R² | Imb MSE / R² |
|---|---|---|---|
| Mean Predictor | 0.9866 / -0.0001 | 1.0019 / -0.0003 | 1.8710 / -0.0005 |
| Persistence Baseline | 0.4637 / 0.5299 | 0.4310 / 0.5697 | 0.7814 / 0.5822 |
| Linear Regression (OLS) | 0.3538 / 0.6413 | 0.2920 / 0.7085 | 0.6431 / 0.6561 |
| Ridge Regression | 0.3484 / 0.6468 | 0.2916 / 0.7089 | 0.6406 / 0.6574 |
| Gradient Boosting (HGB) | 0.3153 / 0.6804 | 0.3020 / 0.6985 | 0.6335 / 0.6612 |
| TPNN (full, λ=2) | 0.3219 / 0.6736 | 0.3011 / 0.6993 | 0.6299 / 0.6632 |
| TPNN (λ=0) | 0.3092 / 0.6865 | 0.2957 / 0.7047 | 0.6155 / 0.6709 |
| TPNN (shared trunk) | 0.3140 / 0.6816 | 0.3012 / 0.6992 | 0.6218 / 0.6675 |
| Plain MLP | 0.3121 / 0.6836 | 0.3018 / 0.6987 | 0.6221 / 0.6673 |

Train–test Imb MSE gaps (test − train): TPNN λ=0 +0.0122; TPNN full
+0.0299; HGB +0.1517 (largest); shared +0.0616; MLP +0.0653; OLS −0.0591;
Ridge −0.0622.

### stats.json — primary Holm family (cluster bootstrap, 20,000 iters, 144 test school clusters, 24 comparisons)

TPNN full vs others on imbalance (MSE diff, 95% CI, Holm p):
Mean −1.24104 [−1.3824,−1.1079] p=0.0024 sig; Persistence −0.15142
[−0.1963,−0.1077] p=0.0024 sig; OLS −0.01319 [−0.0356,+0.0082] p=1.0
not sig; Ridge −0.01068 [−0.0319,+0.0096] p=1.0 not sig; HGB −0.00362
[−0.0220,+0.0149] p=1.0 not sig; λ=0 +0.01445 [+0.0061,+0.0227] p=0.0098
sig (λ=0 beats full); shared +0.00809 p=0.5643 not sig; MLP +0.00781
p=0.6552 not sig. `holm_scope`: Holm applied separately per setting and
per inference family; NOT corrected across settings or extended analyses.
`test_reuse_note`: same held-out test schools in standard + hard + every
extended analysis — not independent confirmations. Whole-family Holm
(`holm_all.json`, 138 comparisons): imbalance lead of λ=0 over OLS/Ridge/HGB
p=1.0; vs λ=2 p=0.061; cognitive lead over linear baselines p=0.014.

### ensemble_results.json (10-seed means)

| Model | Cog R² | Phy R² | Imb R² | Macro-F1 |
|---|---|---|---|---|
| TPNN λ=0 | 0.6933 | 0.7087 | 0.6763 | 0.6973 |
| TPNN full | 0.6841 | 0.7051 | 0.6718 | 0.6924 |
| Shared trunk | 0.6882 | 0.7054 | 0.6738 | 0.6929 |
| Plain MLP | 0.6909 | 0.7048 | 0.6736 | 0.6924 |
| HGB | 0.6860 | 0.7023 | 0.6668 | 0.6921 |

### s9_split_sensitivity.json — MISSING

No such file exists in results/. The S9-grouped split was never re-run with
models. Only counts: 891 components (S1/S2) vs 497 (with S9); largest 40 vs
407 children; S9 overlap train∩test 117 schools.

### cv5_school_grouped.json (5-fold school-grouped CV, 15 fold-seeds)

Cog R²: λ=0 0.6532 best; MLP 0.6516; shared 0.6514; HGB 0.6476; Ridge
0.6188. Imb MSE: MLP 0.6709 best; λ=0 0.6732; HGB ~0.67; TPNN full
0.6823. Phy MSE: Ridge/HGB ~0.3247–0.3248 best. (Full per-fold values in
the JSON; Table III in the paper matches `table_cv5_school_grouped.csv`.)

### complexity.json (CPU, torch 2.14.1+cpu)

Params: Mean 3; Persistence 5; OLS/Ridge 288; TPNN (λ=2) 5,250 (10,304
FLOPs/sample); TPNN λ=0 12,546 (24,704 FLOPs); shared 33,199; MLP 33,289.
TPNN inference ~1.0 ms/1,000 on CPU. Note: λ=0 and λ=2 differ in size
because tuning selected different architectures per variant.

### dataset_build.json (key fields)

n_raw 18,174 (from file; field `n_raw` is null in this JSON — count from
`attrition_analysis.json`); n_analysis 11,074; train 7,752 / val 1,673 /
test 1,649; 95 features; split groups train 616 / val 131 / test 144
schools; zero CHILDID/S1/S2 overlaps; 891 components; S9 sensitivity 497;
twin_pairs_grouped 25; twin_ids_not_in_analytic_sample 1;
siblings_not_grouped true; ignored_placeholder_distinct_ids
['9100','9995','9997'] (23 children); s9_overlap_diagnostic train_test
117. BIV: primary modified-z rule flagged 0; LMS-z +3 would flag 40.

### test_evaluation_count.json

15 held-out-test sites + 5 CV fold-held-out sites = 20. Sites: cell15 OLS
determinism check; cell19 random-label check; cell21 standard + hard
benchmarks; cell23 learning curves; cell25 robustness/calibration; cell33
horizon W4/W7 (OLS checks + benchmarks), matched-K d141/d181, gain
benchmark, extra-physical (OLS check + benchmark); cell36 CV folds 0–4.
(Note text saying "13 expected" is stale — see §2d.)

## 5. Section 3 — unverified items, resolved or not

- **Survey weight W9C19P_20 — VERIFIED 30 Nov 2026.** NCES User's Manual
  2019-051, ch. 4, Exhibit 4-3 and Table 4-19: fifth-grade full-sample
  weight; codebook label "W9 (C1C2C9)(P1_P2) FS WGT" — nonresponse
  adjustments for child assessments C1, C2, C9 and parent interviews P1,
  P2, exactly the sources this analysis uses. Valid for 8,888 of 11,074
  analytic children (80.26%); used as a sensitivity only. The audit's
  "can't confirm from memory" is superseded.
- **X12 composites — VERIFIED 30 Nov 2026.** Manual ch. 7 (§7.5.2): SES
  from five components (both parents' education, both parents'
  occupational prestige, household income — documented for X9SESL_I, same
  construction for base-year X12SESL); X12LANGST is the base-year
  home-language composite (§7.5.1.9); X12PAR1ED_I is the imputed parent-1
  education composite (`_I` = NCES-imputed, flag IFX12PAR1ED). The Manual
  is NCES 2019-051; 2019-050 is the data file (the notebook's M20 note had
  this backwards; the paper's ref [1] is correct).
- **Placeholder IDs 9000–9999 — VERIFIED against the manual, RULE IS WRONG
  AS WRITTEN but HARMLESS in this run.** Manual ch. 7: the designated
  non-school IDs are exactly 9100 (homeschoolers), 9993 (moved outside US),
  9994 (deceased), 9995 (unlocatable), 9997 (moved to nonsampled county),
  9998 (movers not subsampled), 9999 (removed at parents' request). The
  notebook excludes the whole 9000–9999 range, which would wrongly exclude a
  real school such as 9123. In this run only ['9100','9995','9997'] ever
  occurred (23 children), all designated placeholders — so the grouping and
  all results are unaffected. The rule must be narrowed to the 7 designated
  IDs before any re-run.
- **Ethics wording — CONSISTENT with NCES terms.** Manual: public-use file,
  de-identified, data suppressed for confidentiality (code −2), disclosure
  risk analysis performed. Paper's ethics line (secondary analysis of a
  de-identified public-use federal dataset; no contact with children;
  screening triage only) matches. UK Data Service terms apply only to Young
  Lives, which was not used — no wording needed for it beyond the existing
  feasibility note.
- **Reading "below basic" cut-off — NOT DEFINED, and NOT CLAIMED.** No
  such cut-off exists in the notebook or the paper (grep: no matches in the
  draft). Nothing to fix; do not invent one.
- **Attrition and shift — NUMBERS CONFIRMED, partly reported.** 39.07%
  excluded (7,100 of 18,174); included children score higher on
  kindergarten math (SMD 0.146 X1MSCALK5, 0.138 X2MSCALK5). Paper
  Limitations report the 39.1% and SMDs 0.10–0.15. Test-vs-train SMDs
  (parent education −0.11, language −0.12) are in `attrition_analysis.json`
  / the split audit and are NOT in the paper text — add them if the paper
  is revised.

## 6. Step 6 — disclosures to include (prepared, NOT yet inserted)

- Analysis plan was fixed after earlier exploratory runs on the same data
  (FIXED, v1, QUICK), not externally pre-registered. (OSF registration now
  would post-date the runs; say "fixed analysis plan", not "pre-registered".)
- Primary outcomes are cognitive and physical MSE. Imbalance is derived
  and secondary.
- Complete-case sample with attrition (39.1%, SMDs above); unweighted
  analysis; non-twin siblings ungrouped; test set reused across analyses
  (20 evaluation sites); CV not fully nested.
- "Width-matched MLP", not "parameter-matched".
- AI tools: Antigravity and Muse AI were used in analysis and writing;
  include the venue's required disclosure wording (MIAC's wording not yet
  checked — the paper currently contains no AI disclosure).
- Additional disclosures this audit adds: test-set assertions in cells 15
  and 19 (determinism/random-label checks scored test); Platt fitted on
  seed-0 validation, applied to test ensemble mean; λ=0 vs λ=2 confounded
  by tuned architecture size (12,546 vs 5,250 params); S9-grouped split not
  re-run (117 schools overlap train/test by design).

## 7. Step 7 — final checklist (status 30 Nov 2026)

- [x] Full run finished, results/ backed up, version string and pip freeze
  saved (`requirements_pub.txt`, `env_info.json` in results/)
- [x] Every table and number traced to a JSON file
  (`table_number_provenance.csv`); paper tables read from FULL CSVs only
- [ ] S9-grouped split actually re-run, with results reported — NOT DONE.
  Needs a new run (models on S9-grouped splits). ~2 h on CPU, less on GPU.
- [ ] Wording fixed on "fixed analysis plan", "width-matched" and the
  primary outcome — PREPARED, not applied (paper on hold)
- [ ] Stale grouping strings corrected (CV JSON string; "six boundaries" →
  16; test-eval 13 → 15; early-stopping text) — PREPARED, not applied
- [x] Verification items resolved: weight ✓, X12 ✓, placeholder IDs ✓
  (harmless in this run; rule to narrow), ethics ✓, reading cut-off n/a
- [x] Code and README in a citable repository (DOI 10.5281/zenodo.24662407;
  GitHub kazifoisal/tpnn-eclsk-2011, v1.0)
- [ ] Journal's AI-tool disclosure completed — NOT YET (no disclosure in
  the paper; MIAC wording unchecked)
- [ ] Author roles agreed with Rafid Haque — NOT YET
- [ ] Every reference verified — DONE for the 13 in the paper (all checked
  against real sources 29 Nov 2026)
- [ ] MIAC page limit confirmed — NOT YET (not published on public pages;
  portal login-gated; paper is 6 pages = IEEE standard)

## 8. Decisions needed from the user (Step 5 — waiting)

1. **S9 re-run?** Launch a new run with S9-grouped splits (and the
   narrowed 7-ID placeholder rule, test assertions moved to train/val, and
   the corrected strings)? It is the only item that needs new compute. Cost:
   ~2 h on CPU in Colab, or less on a T4 GPU if one is available.
   Alternatively, submit with the S9 analysis as a disclosed limitation
   (counts + overlap diagnostic only, no model results).
2. **Framing:** approve the benchmark/null framing — primary outcomes
   cog/phy MSE, imbalance secondary, TPNN λ=0 best on point estimates but
   not significantly better than Ridge/HGB on imbalance — and the wording
   fixes in §6? The current draft already leans this way but still says
   "pre-registered" and "parameter-matched" and lists imbalance as the
   pre-registered primary outcome.
3. **AI disclosure:** confirm Antigravity and Muse AI were the tools used,
   and approve adding a disclosure statement (wording to match MIAC's
   requirement once checked).
4. **Rafid:** confirm author contributions with him (also needed for the
   Zenodo record, which currently names only Kazi Foisal as creator).

No paper changes have been made in this pass. The draft, the notebook and
the deposited v1.0 are untouched; the fixes above are listed here so they
can be applied in one pass once the user decides.
