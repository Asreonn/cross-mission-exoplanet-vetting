# Status — case-30 "ours" values are superseded

The real-world values in this directory come from **earlier evaluations** and are not the
manuscript's reported numbers. Kept here as a record (see `case_studies/README.md`); do not
quote them as current.

| File | Generation | "ours" values |
|---|---|---|
| `results/comparison_matrix.csv` | pre-lock pipeline_2 run (2026-08-17 generation) | pooled R@P0.99 0.7191, ROC-AUC 0.9911, Kepler 0.9268, TESS 0.0876 |
| `results/positioning_summary.json`, `results/positioning_checks.csv` | `2026-09-17_catalog_v2` nested evaluation | pooled R@P0.99 0.5305 [0.4271, 0.6026], Kepler 0.5055 [0.4213, 0.6411], ROC-AUC 0.9806 |

The manuscript reports a different, later evaluation (Table 7, physical-host nested folds,
`runs/2026-12-07_catalog_v4_physical_host`):

- pooled ROC-AUC 0.9817, PR-AUC 0.9740, R@P0.99 0.5044 (2,311 TP / 23 FP);
- Kepler 0.9870 / 0.9767 / 0.5375, K2 0.9977 / 0.9990 / 0.9824, TESS 0.9436 / 0.9408 / 0.2147.

Source: `manuscript/numbers.json`; see `docs/provenance.md`. The literature values in
`literature_reference.csv` are unaffected. Re-derive the "ours" rows from `numbers.json`
before any external use.
