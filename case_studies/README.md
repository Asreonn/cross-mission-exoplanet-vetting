# Case studies

Supplementary and development-stage analyses. The reported evaluation of the paper is
`runs/2026-12-07_catalog_v4_physical_host` (see `docs/provenance.md`).

Each folder has a `scripts/` directory with the code and a `results/` directory with its output.
Cases dated 2026-09-17 were rerun on the `2026-09-17_catalog_v2` run; the others were last run on
earlier runs and are kept as they were. Large intermediate files (over 20 MB) are not included.

| Case | Topic | Last run |
|---|---|---|
| 01 | Tabular architecture benchmark | 2026-09-17 |
| 02 | Threshold calibration | 2026-09-17 |
| 03 | Meta ensemble | 2026-09-17 |
| 04 | Neural / CNN extension | 2026-05-08 |
| 05 | Leakage audit | 2026-05-08 |
| 06 | Mission generalisation | 2026-09-17 |
| 07 | Agent and feature-group ablation | 2026-09-17 |
| 08 | Transit-diagnostic agent (light curves; download bookkeeping not included) | 2026-05-14 |
| 09 | Explainability reasoning graph | 2026-05-08 |
| 10 | Agent hyper-parameter tuning | 2026-09-17 |
| 11 | Meta-model hyper-parameter tuning | 2026-09-17 |
| 12 | Final threshold selection | 2026-09-17 |
| 13 | External diagnostic availability | 2026-05-15 |
| 15 | Centroid / TPF agent | 2026-05-15 |
| 16 | ExoMiner-style reproduction (scripts only) | 2026-05-16 |
| 17 | Mission-specific meta models | 2026-09-17 |
| 18 | Statistical uncertainty and significance tests | 2026-09-17 |
| 19 | Mission-wise calibration | 2026-05-17 |
| 20 | Error taxonomy | 2026-09-17 |
| 21 | Kepler DV boundary | 2026-05-17 |
| 22 | Explainability | 2026-09-17 |
| 23 | Domain adaptation and leave-one-mission-out | 2026-09-17 |
| 24 | External candidate ranking | 2026-05-17 |
| 25 | Reproducibility and resource profile | 2026-09-17 |
| 26 | Flat baseline with and without label-adjacent flags | 2026-09-17 |
| 27 | Prospective triage of unlabelled candidates | 2026-09-17 |
| 28 | Decision traces and agent dissent | 2026-09-17 |
| 29 | Mission-aware thresholds | 2026-09-17 |
| 30 | Literature positioning and input cost ("ours" rows in `results/comparison_matrix.csv` are superseded; see `results/STATUS.md`) | 2026-09-17 |
| 31 | Temporal validation (98 later-adjudicated candidates) | 2026-09-16 |
| 32 | TCE-level evaluation and cascade | 2026-09-17 |
| 33 | Meta-model improvement search | 2026-09-17 |
| 34 | Contribution of light-curve and pixel agents (Full-A10) | 2026-08-18 |

`run_all_case_studies.sh` and `run_case_studies_parallel.sh` run them in order.
