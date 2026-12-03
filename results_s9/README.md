# results_s9/ — S9 school-grouped sensitivity run (v1.1)

The S9 run re-groups the split on fifth-grade schools as well as
kindergarten/first-grade schools (497 school groups, largest 407 children;
test n = 1,652), making the split uniformly harder (all R² ~0.05 lower).

## Files

- `TPNN_research_colab_S9_SENSITIVITY_recovered.ipynb` — the executed S9
  notebook (49 cells, all ran clean, Tesla T4, 10 seeds, 1 Dec 2026),
  downloaded from Colab with its saved outputs.
- `s9_split_sensitivity.json` — primary-vs-S9 comparison built from the
  recovered notebook's Section 13 Table 1A and the primary full-run JSONs
  (`build_s9_comparison_from_notebook.py`). Table 1A MSEs were cross-checked
  against the notebook's cell 21 benchmark printout for all 9 models.

## Provenance / honesty note

The run's `results_s9/*.json` output files were LOST: Colab reclaimed the
T4 runtime before the results zip could be downloaded, and Drive was never
mounted, so the files existed only on the reclaimed runtime. What survives
is the executed notebook itself (saved outputs) and the comparison JSON
derived from it. A fresh GPU re-run is still needed to rebuild the lost
`results_s9/*.json` files and figures; the numbers in the paper's §V.F
come from the recovered notebook and are verified against it.

## Verdict (from the recovered numbers)

- Cognitive: TPNN λ = 0 best on BOTH splits (primary R² 0.687 → S9 0.636).
- Physical: Ridge best on BOTH splits (0.709 → 0.647).
- Imbalance: TPNN λ = 0 best on the primary split (0.671) but RIDGE best
  on the S9 split (0.615 vs λ = 0 0.609) — the imbalance lead is NOT robust
  to the S9 grouping. After Holm correction, no TPNN-vs-baseline gap is
  significant on S9.
