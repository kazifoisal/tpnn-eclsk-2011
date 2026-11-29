"""Apply v1.1 external-audit fixes to TPNN_research_colab_PUBv2_FULL.ipynb.

Text/code fixes only. No result is changed: the v1.0 run is untouched and
its saved JSONs are NOT edited. Every replacement asserts its expected count.
"""
import json, re, sys

P = 'TPNN_research_colab_PUBv2_FULL.ipynb'
nb = json.load(open(P))
cells = nb['cells']

def cell_src(i):
    return ''.join(cells[i].get('source', []))

def set_src(i, s):
    # keep nbformat line structure: store as list of lines
    cells[i]['source'] = s.splitlines(keepends=True)

def rep_cell(i, old, new, count=1):
    s = cell_src(i)
    n = s.count(old)
    assert n == count, f"cell {i}: EXPECTED {count}x {old[:70]!r} but found {n}x"
    set_src(i, s.replace(old, new))

# ---------- 1. Placeholder rule: 7 designated IDs (manual 2019-051 ch.7) ----------
old_fn = '''def _is_nces_placeholder(sv):
    # PUB M02: only IDs in exactly 9000-9999 are NCES placeholders.
    # The old startswith("9") discarded EVERY id starting with 9, including
    # real schools such as 9123. Verify 9000-9999 against the NCES manual
    # before submission; if the manual gives a different range, change it here.
    return sv.isdigit() and 9000 <= int(sv) <= 9999'''
new_fn = '''def _is_nces_placeholder(sv):
    # PUB M02 (v1.1, verified vs NCES User's Manual 2019-051, ch. 7,
    # 30 Nov 2026): the ONLY designated non-school IDs are 9100
    # (homeschoolers), 9993 (moved outside US), 9994 (deceased), 9995
    # (unlocatable), 9997 (moved to nonsampled county), 9998 (movers
    # not subsampled), 9999 (removed at parents' request). The old
    # 9000-9999 range wrongly excluded real schools such as 9123.
    # In the v1.0 run only 9100/9995/9997 occurred (23 children), so
    # v1.0 results are unaffected.
    return isinstance(sv, str) and sv.strip() in {"9100", "9993", "9994", "9995", "9997", "9998", "9999"}'''
rep_cell(15, old_fn, new_fn)

rep_cell(15, 'excluding NCES placeholders 9000-9999',
         'excluding NCES designated non-school IDs 9100/9993/9994/9995/9997/9998/9999', count=2)

# ---------- 2. Cell 14 markdown: M02 + M01 + item 2 + item 4 ----------
rep_cell(14, 'excluding NCES `9xxx` placeholder codes (transfer/homeschool/non-response codes)',
         'excluding the seven NCES designated non-school IDs (9100 homeschoolers, 9993 moved outside the US, 9994 deceased, 9995 unlocatable, 9997 moved to a nonsampled county, 9998 movers not subsampled, 9999 removed at parents\' request)')
rep_cell(14, 'OLS $R^2 \\le 0.99$ on train & test',
         'OLS $R^2 \\le 0.99$ on train & validation')
rep_cell(14, 'NCES placeholder school IDs are exactly **9000–9999** (verified range to confirm against the NCES manual before submission). IDs outside that range are real schools and are never excluded.',
         'NCES designated non-school IDs are exactly **9100, 9993, 9994, 9995, 9997, 9998, 9999** (verified against the NCES User\'s Manual 2019-051, ch. 7, 30 Nov 2026). Every other ID is a real school and is never excluded. (The v1.0 9000–9999 range was wrong but harmless: only 9100/9995/9997 occurred in the v1.0 run.)')
rep_cell(14, 'The S9-grouped split is kept as a **logged sensitivity bundle** (both component counts in `dataset_build.json`: `union_find_components` for the primary S1/S2 grouping, `sensitivity_components_with_S9` for the S9 grouping) - if the two counts differ materially, the paper must report both and discuss which generalisation target the claim rests on.',
         'The S9-grouped split is re-run as a full benchmark in the separate sensitivity notebook `TPNN_research_colab_S9_SENSITIVITY.ipynb` (same code, `CFG["use_s9_grouping"] = True`, results in `results_s9/`); component counts are also logged in `dataset_build.json`. The paper reports both groupings and discusses which generalisation target the claim rests on.')

# ---------- 3. CFG: S9 flag, fixed-plan primary, selection criterion, M20 ----------
rep_cell(4, '    "split_fracs": {"train": 0.70, "val": 0.15, "test": 0.15},',
         '    "split_fracs": {"train": 0.70, "val": 0.15, "test": 0.15},\n    "use_s9_grouping": False,  # v1.1: True ONLY in the S9 sensitivity notebook (full benchmark on S1/S2/S9 grouping; results in results_s9/).')
rep_cell(4, '# PUB M18 (pre-registration): primary outcome, fixed BEFORE any benchmark.',
         '# PUB M18 (v1.1 fixed analysis plan): the analysis plan was fixed BEFORE any benchmark ran, but AFTER earlier exploratory runs (FIXED, v1, QUICK) on the same data. It is NOT externally pre-registered.')
rep_cell(4, '"target": "imbalance MSE on the held-out test schools",',
         '"target": "cognitive MSE and physical MSE on the held-out test schools (primary); imbalance MSE is derived and secondary",')
rep_cell(4, '"secondary_targets": ["cognitive MSE", "physical MSE", "tier macro-F1"],',
         '"secondary_targets": ["imbalance MSE", "tier macro-F1"],')
rep_cell(4, '"selection_criterion": "MSE_cog + MSE_phy on validation (primary); MSE_cog + MSE_phy + MSE_imb kept as secondary",',
         '"selection_criterion": "Tuning selection: MSE_cog + MSE_phy on validation. Early stopping (train_nn sel): unweighted sum of MSE_cog + MSE_phy + MSE_imb on validation; lambda shapes only the training loss.",')
old_m20 = '''    # PUB v2 M20 (patch D): X12 composites (X12SESL, X12PAR1ED_I, X12LANGST)
    # are NCES composite variables. Cite their definitions from the
    # ECLS-K:2011 User's Manual, NCES 2019-050 (Kindergarten-Fifth Grade
    # manual) and, for the codebook value labels, NCES 2019-051 (Electronic
    # Codebook). AUTHOR TODO: verify against NCES 2019-050 User's Manual
    # before submission - no section/chapter number is asserted here, do not
    # cite one from memory. No component list for any X12 composite is stated'''
new_m20 = '''    # PUB v2 M20 (patch D, VERIFIED 30 Nov 2026): X12 composites (X12SESL,
    # X12PAR1ED_I, X12LANGST) are NCES composite variables. Definitions from
    # the ECLS-K:2011 User's Manual, NCES 2019-051 (ch. 7, section 7.5.2 for
    # SES, section 7.5.1.9 for home language; 2019-050 is the data file, not
    # the manual). SES is built from 5 components (both parents' education,
    # both parents' occupational prestige, household income); X12PAR1ED_I is
    # imputed (flag IFX12PAR1ED).'''
rep_cell(4, old_m20, new_m20)

# ---------- 4. Cell 15: S9 flag in split + determinism check to validation ----------
rep_cell(15, 'df_ana["group"] = build_school_groups(df_ana, build_log, use_s9=False).values',
         'df_ana["group"] = build_school_groups(df_ana, build_log, use_s9=bool(CFG.get("use_s9_grouping", False))).values')
rep_cell(15, '# Patch A M01: PRIMARY split is now S1_ID/S2_ID ONLY (use_s9=False).',
         '# Patch A M01 (v1.1): PRIMARY split is S1_ID/S2_ID ONLY unless CFG["use_s9_grouping"] is True (S9 sensitivity notebook).')
rep_cell(15, '    r2_te = float(lr.score(DATA["test"]["X"], DATA["test"]["y"][:, j]))',
         '    r2_va = float(lr.score(DATA["val"]["X"], DATA["val"]["y"][:, j]))  # v1.1: validation, not test (was a test peek)')
rep_cell(15, '    flag = bool(max(r2_tr, r2_te) > CFG["ols_determinism_r2_max"])',
         '    flag = bool(max(r2_tr, r2_va) > CFG["ols_determinism_r2_max"])')
rep_cell(15, '    ols_chk[t] = {"ols_r2_train": r2_tr, "ols_r2_test": r2_te, "deterministic_flag(r2>0.99)": flag}',
         '    ols_chk[t] = {"ols_r2_train": r2_tr, "ols_r2_val": r2_va, "deterministic_flag(r2>0.99)": flag}')
rep_cell(15, '    assert not flag, f"DETERMINISTIC TARGET CHECK FAILED on {t}: train R^2={r2_tr:.6f}, test R^2={r2_te:.6f}"',
         '    assert not flag, f"DETERMINISTIC TARGET CHECK FAILED on {t}: train R^2={r2_tr:.6f}, val R^2={r2_va:.6f}"')
rep_cell(15, 'register_test_evaluation("cell15_ols_determinism_check_test_R2")',
         '# v1.1: determinism check now scores validation, not test - no test-evaluation registration.')

# ---------- 5. Cell 19: random-label sanity to validation ----------
rep_cell(19, 'register_test_evaluation("cell19_sanity_random_label_test_R2")',
         '# v1.1: random-label check now scores validation, not test - no test-evaluation registration.')
rep_cell(19, 'p_rl = predict_nn(m_rl, DATA["test"]["X"])',
         'p_rl = predict_nn(m_rl, DATA["val"]["X"])  # v1.1: validation, not test (was a test peek)')
rep_cell(19, 'sanity["random_labels_test_R2"] = {',
         'sanity["random_labels_val_R2"] = {')
rep_cell(19, '    t: float(r2_score(DATA["test"]["y"][:, j], p_rl[:, j])) for j, t in enumerate(TARGETS)\n}',
         '    t: float(r2_score(DATA["val"]["y"][:, j], p_rl[:, j])) for j, t in enumerate(TARGETS)\n}')
rep_cell(19, 'for t, r2v in sanity["random_labels_test_R2"].items():',
         'for t, r2v in sanity["random_labels_val_R2"].items():')
rep_cell(19, 'print(f"[warn] Random-label test R^2 on {t} is {r2v:.4f} (>= 0.10)',
         'print(f"[warn] Random-label val R^2 on {t} is {r2v:.4f} (>= 0.10)')
rep_cell(19, '    assert r2v < 0.25, f"Random-label test unexpectedly high R^2 on {t}: {r2v:.4f}"',
         '    assert r2v < 0.25, f"Random-label val unexpectedly high R^2 on {t}: {r2v:.4f}"')

# ---------- 6. Cell 43: test-evaluation note (13, without cells 15/19) ----------
rep_cell(43, '(13 expected in a full run: cell15 OLS determinism check; cell19 sanity random-label; cell21 standard + hard benchmarks; cell23 learning curves; cell25 robustness/calibration; cell33 horizon W4/W7 bundle OLS checks + extended benchmarks; cell34 gain benchmark; cell35 extra-physical bundle OLS check + benchmark)',
         '(13 expected in a full run: cell21 standard + hard benchmarks; cell23 learning curves; cell25 robustness/calibration; cell33 horizon W4/W7 bundle OLS checks + extended benchmarks, matched-K d141/d181 benchmarks, gain benchmark, extra-physical bundle OLS check + benchmark). From v1.1 the cell15 OLS determinism check and the cell19 random-label sanity check score validation, not test, so they are no longer test-evaluation sites (the v1.0 run registered 15)')
rep_cell(43, '# not a replacement for the pre-registered per-setting Holm.',
         '# not a replacement for the fixed-plan per-setting Holm.')

# ---------- 7. Cell 47 Limitations: 16 boundaries + test-eval sentence ----------
rep_cell(47, 'within six explicit boundaries:',
         'within sixteen explicit boundaries:')
rep_cell(47, 'The notebook now counts test-evaluation sites in code (Patch C, M11): 13 held-out-test evaluation sites in a full run (cell 15 OLS determinism check; cell 19 sanity random-label; cell 21 standard + hard benchmarks; cell 23 learning curves; cell 25 robustness/calibration; cell 33 horizon W4/W7 bundle OLS checks + extended benchmarks; cell 34 gain benchmark; cell 35 extra-physical bundle OLS check + benchmark) plus 5 five-fold-CV fold-held-out evaluations; several sites evaluate the test set repeatedly (per model/seed/fraction), so the number of individual test predictions is far larger than 13.',
         'The notebook counts test-evaluation sites in code (Patch C, M11): 15 held-out-test evaluation sites in the v1.0 full run. From v1.1 the determinism (cell 15) and random-label (cell 19) checks score validation instead of test, so new runs register 13 held-out-test sites (cell 21 standard + hard benchmarks; cell 23 learning curves; cell 25 robustness/calibration; cell 33 horizon W4/W7 bundle OLS checks + extended benchmarks, matched-K d141/d181 benchmarks, gain benchmark, extra-physical bundle OLS check + benchmark) plus 5 five-fold-CV fold-held-out evaluations; several sites evaluate the test set repeatedly (per model/seed/fraction), so the number of individual test predictions is far larger than the site count.')

# ---------- 8. CV grouping string (cell 38) ----------
rep_cell(38, 'GroupKFold on disjoint union-find school clusters (S1_ID, S2_ID, S9_ID; excluding 9xxx); train-only target standardization, imputation, and scaling refit inside every fold.',
         'GroupKFold on disjoint union-find school clusters (S1_ID, S2_ID; excluding NCES designated non-school IDs); train-only target standardization, imputation, and scaling refit inside every fold.')

# ---------- 9. "pre-registered" / "parameter-matched" wording ----------
rep_cell(0, 'parameter-matched shared trunk', 'width-matched shared trunk')
rep_cell(0, 'pre-registered primary outcome unchanged', 'fixed-plan primary outcome unchanged')
rep_cell(0, 'composites cited to NCES 2019-050 / 2019-051 with an explicit author TODO to verify against the NCES 2019-050 User\'s Manual',
         'composites verified against the NCES 2019-051 User\'s Manual (ch. 7, 30 Nov 2026); 2019-050 is the data file, not the manual')
# v1.1 changelog line at the top of the "What changed" list
rep_cell(0, '- Survey weights (R3): weighted-evaluation sensitivity status — see Limitations item 16.',
         '- v1.1 (30 Nov 2026, external-audit fixes): placeholder rule narrowed to the 7 NCES designated non-school IDs; S9-grouped full benchmark added as a separate sensitivity notebook; determinism (cell 15) and random-label (cell 19) checks moved from test to validation; "pre-registered" → "fixed analysis plan" (plan fixed after FIXED/v1/QUICK runs, not externally registered); primary outcomes are cognitive and physical MSE, imbalance derived/secondary; "parameter-matched" → "width-matched"; early-stopping text corrected (unweighted sum of all three MSEs); "six boundaries" → sixteen; test-evaluation count text corrected.\n- Survey weights (R3): weighted-evaluation sensitivity status — see Limitations item 16.')

# cell 1: primary comparison sentence
s1 = cell_src(1)
assert 'test imbalance MSE, with cognitive/physical MSE reported alongside' in s1
set_src(1, s1.replace(
    'the pre-registered primary comparison (see CFG `primary_outcome` and Section 12C) is TPNN vs Persistence and vs HGB on test imbalance MSE, with cognitive/physical MSE reported alongside',
    'the fixed-plan primary comparison (see CFG `primary_outcome` and Section 12C) is TPNN vs Persistence and vs HGB on test cognitive and physical MSE, with imbalance MSE reported alongside as a derived secondary target'))
# remaining "pre-registered" occurrences -> "fixed-plan"
for i, c in enumerate(cells):
    s = cell_src(i)
    if 'pre-registered' in s:
        set_src(i, s.replace('pre-registered', 'fixed-plan'))
    s = cell_src(i)
    if 'Pre-registration' in s:
        set_src(i, s.replace('Pre-registration', 'Fixed analysis plan'))
    s = cell_src(i)
    if 'Plain MLP (param-matched)' in s:
        set_src(i, s.replace('Plain MLP (param-matched)', 'Plain MLP (width-matched)'))

# ---------- 10. Cell 41: rewrite the fixed-plan block ----------
new41 = '''### Fixed analysis plan (M18)

The analysis plan was fixed in `CFG["primary_outcome"]` in Section 0, **before** any benchmark ran — but **after** earlier exploratory runs (FIXED, v1, QUICK) on the same data. It is **not externally pre-registered** (nothing was registered on OSF or elsewhere).

- **Primary comparison:** TPNN vs PersistenceBaseline **and** vs HistGradientBoosting.
- **Primary targets:** test **cognitive MSE and physical MSE** on the held-out test schools.
- **Primary inference:** school-cluster bootstrap 95% CI + Holm correction; per-seed Wilcoxon + Holm is secondary.
- **Secondary:** imbalance MSE (derived from the two branch forecasts), tier macro-F1; ensembles, hard variant, horizons, gain targets, extra inputs, CV and subgroup analyses are all secondary/exploratory.

Nothing in this notebook changes the primary outcome after seeing results. If the primary comparison is null, the paper reports a null — it does not promote a secondary analysis to primary.
'''
set_src(41, new41)

# ---------- 11. Cell 21 residual wording (the global loop already turned
# "pre-registered" into "fixed-plan" in cells 21/42; fix the target only) ----------
rep_cell(21, 'imbalance MSE). Both use ensemble-mean',
         'cognitive and physical MSE; imbalance is secondary). Both use ensemble-mean')

json.dump(nb, open(P, 'w'), indent=1, ensure_ascii=False)
print("OK: all replacements applied to", P)

# sanity: no remaining forbidden strings (except model key + historical notes)
nb2 = json.load(open(P))
alltext = '\n'.join(''.join(c.get('source', [])) for c in nb2['cells'])
for bad in ['pre-registered', 'Pre-registration', '9000-9999', 'six explicit boundaries',
            'parameter-matched', 'Plain MLP (param-matched)', '13 expected in a full run: cell15',
            'NCES 2019-050 (Kindergarten', 'AUTHOR TODO: verify against NCES 2019-050']:
    print(f"{'STILL PRESENT' if bad in alltext else 'gone'}: {bad}")
print("model key intact:", 'PlainMLP_param_matched' in alltext)
print("cells:", len(nb2['cells']))
