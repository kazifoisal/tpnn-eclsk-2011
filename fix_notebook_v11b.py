"""v1.1 second pass: finish the test-peek removal.

The first pass renamed the cell-15 determinism key (ols_r2_test -> ols_r2_val)
and the cell-19 random-label key, but three downstream readers still used the
old keys, and the audit also flagged the bundle OLS checks in cell 33/35
(the notebook's Section 33 numbering; 0-indexed cell 35), which score test.
This pass:
  - cell 33 (pitfalls audit): read ols_r2_val, not ols_r2_test.
  - cell 35 (build_feature_bundle): bundle OLS determinism check scores
    validation, not test; no longer registers a test-evaluation site.
  - cell 45 (Section 13 provenance): read ols_r2_val; update key-list string.
  - cell 19 comment: rename the key in the comment.
  - cell 43 note + cell 47 Limitations text: expected held-out sites 13 -> 10
    (v1.0 had 15: cells 15, 19 and 3 bundle OLS checks are now validation).
  - cell 0 v1.1 changelog line: mention the bundle checks.
Applies to the master FULL notebook; the S9 copy is regenerated from it.
"""
import json

P = 'TPNN_research_colab_PUBv2_FULL.ipynb'
nb = json.load(open(P))
cells = nb['cells']

def src(i):
    return ''.join(cells[i].get('source', []))

def set_src(i, s):
    cells[i]['source'] = s.splitlines(keepends=True)

def rep_cell(i, old, new, count=1):
    s = src(i)
    n = s.count(old)
    assert n == count, f"cell {i}: EXPECTED {count}x {old[:70]!r} but found {n}x"
    set_src(i, s.replace(old, new))

# ---------- cell 33: pitfalls contrast reads the renamed key ----------
rep_cell(33, '"ols_r2_test": {t: da_saved["deterministic_target_check"][t]["ols_r2_test"] for t in TARGETS},',
         '"ols_r2_val": {t: da_saved["deterministic_target_check"][t]["ols_r2_val"] for t in TARGETS},')

# ---------- cell 35: bundle OLS check -> validation ----------
rep_cell(35, '    register_test_evaluation(f"cell33_build_feature_bundle_ols_check[{label}]")',
         '    # v1.1: bundle OLS determinism check now scores validation, not test - no test-evaluation registration.')
rep_cell(35, '        r2_te = float(lr_chk.score(data_h["test"]["X"], data_h["test"]["y"][:, j]))',
         '        r2_va = float(lr_chk.score(data_h["val"]["X"], data_h["val"]["y"][:, j]))  # v1.1: validation, not test (was a test peek)')
rep_cell(35, '        flag = bool(max(r2_tr, r2_te) > CFG["ols_determinism_r2_max"])',
         '        flag = bool(max(r2_tr, r2_va) > CFG["ols_determinism_r2_max"])')
rep_cell(35, '        ols_chk_h[t] = {"ols_r2_train": r2_tr, "ols_r2_test": r2_te, "deterministic_flag(r2>0.99)": flag}',
         '        ols_chk_h[t] = {"ols_r2_train": r2_tr, "ols_r2_val": r2_va, "deterministic_flag(r2>0.99)": flag}')
rep_cell(35, '        assert not flag, f"DETERMINISTIC TARGET CHECK FAILED [{label}] on {t}: train={r2_tr:.6f}, test={r2_te:.6f}"',
         '        assert not flag, f"DETERMINISTIC TARGET CHECK FAILED [{label}] on {t}: train={r2_tr:.6f}, val={r2_va:.6f}"')

# ---------- cell 45: provenance reads the renamed keys ----------
s45 = src(45)
assert s45.count("['ols_r2_test']") == 3
s45 = s45.replace("['ols_r2_test']", "['ols_r2_val']")
assert 'OLS determinism check test R^2' in s45
s45 = s45.replace('OLS determinism check test R^2', 'OLS determinism check val R^2')
assert s45.count('random_labels_test_R2') == 1
s45 = s45.replace('random_labels_test_R2', 'random_labels_val_R2')
set_src(45, s45)

# ---------- cell 19 comment ----------
rep_cell(19, 'sanity["random_labels_test_R2"]', 'sanity["random_labels_val_R2"]')

# ---------- cell 43 note: 13 -> 10 ----------
rep_cell(43, '(13 expected in a full run: cell21 standard + hard benchmarks; cell23 learning curves; cell25 robustness/calibration; cell33 horizon W4/W7 bundle OLS checks + extended benchmarks, matched-K d141/d181 benchmarks, gain benchmark, extra-physical bundle OLS check + benchmark). From v1.1 the cell15 OLS determinism check and the cell19 random-label sanity check score validation, not test, so they are no longer test-evaluation sites (the v1.0 run registered 15)',
         '(10 expected in a full run: cell21 standard + hard benchmarks; cell23 learning curves; cell25 robustness/calibration; cell33 horizon W4/W7 extended benchmarks, matched-K d141/d181 benchmarks, gain benchmark, extra-physical extended benchmark). From v1.1 the cell15 OLS determinism check, the cell19 random-label sanity check and the cell33 bundle OLS checks score validation, not test, so they are no longer test-evaluation sites (the v1.0 run registered 15)')

# ---------- cell 47 Limitations text: 13 -> 10 ----------
rep_cell(47, 'so new runs register 13 held-out-test sites (cell 21 standard + hard benchmarks; cell 23 learning curves; cell 25 robustness/calibration; cell 33 horizon W4/W7 bundle OLS checks + extended benchmarks, matched-K d141/d181 benchmarks, gain benchmark, extra-physical bundle OLS check + benchmark) plus 5 five-fold-CV fold-held-out evaluations',
         'so new runs register 10 held-out-test sites (cell 21 standard + hard benchmarks; cell 23 learning curves; cell 25 robustness/calibration; cell 33 horizon W4/W7 extended benchmarks, matched-K d141/d181 benchmarks, gain benchmark, extra-physical extended benchmark) plus 5 five-fold-CV fold-held-out evaluations')
rep_cell(47, 'From v1.1 the determinism (cell 15) and random-label (cell 19) checks score validation instead of test,',
         'From v1.1 the determinism (cell 15), random-label (cell 19) and bundle OLS (cell 33) checks score validation instead of test,')

# ---------- cell 0 changelog ----------
rep_cell(0, 'determinism (cell 15) and random-label (cell 19) checks moved from test to validation;',
         'determinism (cell 15), random-label (cell 19) and bundle OLS (cell 33) checks moved from test to validation (held-out test sites 15 -> 10);')

json.dump(nb, open(P, 'w'), indent=1, ensure_ascii=False)
print("OK: v1.1 second pass applied to", P)

# sanity: no remaining references to the old keys anywhere except the
# historical v1.0 count note ("the v1.0 run registered 15" is fine) and
# the model key PlainMLP_param_matched (unrelated).
nb2 = json.load(open(P))
alltext = '\n'.join(''.join(c.get('source', [])) for c in nb2['cells'])
import re
for bad in ['ols_r2_test', 'random_labels_test_R2']:
    hits = [f"cell {i}" for i, c in enumerate(nb2['cells']) if bad in ''.join(c.get('source', []))]
    print(f"{bad}: {'STILL PRESENT in ' + ','.join(hits) if hits else 'gone'}")
print("13 expected gone:", '13 expected in a full run' not in alltext)
print("10 expected present:", '10 expected in a full run' in alltext)
import ast
bad_cells = []
for i, c in enumerate(nb2['cells']):
    if c['cell_type'] == 'code':
        try:
            ast.parse(''.join(c['source']))
        except SyntaxError as e:
            bad_cells.append((i, str(e)))
print("syntax errors:", bad_cells if bad_cells else "none")
import nbformat
nbformat.validate(nb2)
print("nbformat VALID")
