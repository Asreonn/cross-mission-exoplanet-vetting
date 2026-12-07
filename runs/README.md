# Runs

One folder per full model run. Use a disposable checkout to regenerate reports from the
archived score vectors.

| Run | Date | Agents | Meta input | Folds | Agent layer | Seeds |
|---|---|---|---|---|---|---|
| `2026-07-19_full_A10` | 2026-07-19 | A1–A10 (A9 light curve, A10 pixel/centroid) | 145 | GroupKFold(5), `host_star_id` | OOF on the full sample | – |
| `2026-08-17_catalog_A8` | 2026-08-17 | A1–A8, catalog only | 78 | GroupKFold(5), `host_star_id` | OOF on the full sample | – |
| `2026-09-17_catalog_v2` | 2026-09-17 | A1–A8, A8 rebuilt on physical evidence, flags removed | 110 | GroupKFold(5), `host_star_id` | OOF on the full sample | – |
| `2026-09-18_catalog_v3_rankblend` (development) | 2026-09-18 | as v2 | 110 (+5 depth) | GroupKFold(5), `host_star_id` | OOF on the full sample (v2 columns) | 8 |
| `2026-09-19_catalog_v3_nested` (development) | 2026-09-19 | A1–A8, highest-weight learner for each ensemble | 110 (+5 depth) | GroupKFold(5), `host_star_id` | rebuilt inside each outer fold | 1 (42) |
| `2026-09-19_catalog_v3_physical_host` (development) | 2026-09-19 | A1–A8, highest-weight learner for each ensemble | 110 (+5 depth) | GroupKFold(5), `physical_host_group_id` (9,537 groups) | rebuilt inside each outer fold | 8 |
| `2026-12-07_catalog_v3_physical_host_full` (development) | 2026-12-07 | A1–A8, configured ensembles (Table 4) | 110 (+5 depth) | GroupKFold(5), `physical_host_group_id` (9,537 groups) | rebuilt inside each outer fold | 8 |
| **`2026-12-07_catalog_v4_physical_host` (reported)** | 2026-12-07 | A1–A8, configured ensembles (Table 4) | 110 (+5 depth) | GroupKFold(5), `physical_host_group_id` (9,537 groups) | rebuilt inside each outer fold | 8 |

"OOF on the full sample" means the agent scores were produced once with out-of-fold predictions on all
10,976 rows and then used as fixed columns in the meta cross-validation. "Rebuilt inside each outer
fold" means the agents are refit on the outer-train hosts only for every outer fold.

The reported run differs from `2026-12-07_catalog_v3_physical_host_full` in four respects: the
blend percentiles are referenced to outer-train scores (not ranked within the outer-test fold),
the Branch B hard-false-negative mask comes from an inner model on the non-agent columns, the
sibling counts are taken from the full candidate catalog, and the 10 K2 planets discovered by
other methods are excluded (10,966 rows). The fifth Branch B depth column is
`depth/(100·rp_rs²)` (depth in per cent), the depth-to-(Rp/R*)² ratio of Table 2; the earlier run
used `depth/rp_rs`.

## Manuscript evaluation

The manuscript reports `2026-12-07_catalog_v4_physical_host`
(`experiments/physical_host_full.py`, driver `experiments/run_physical_host_full.sh`).
`manuscript/numbers.json` is built from its `results/summary.json`, `search_summary.json` and
`leakage_audit.csv` by `manuscript/build_numbers.py`.

Pooled rank-blend results, eight-seed mean vector:

| Run | Role | ROC-AUC | PR-AUC | R@P0.98 | R@P0.99 | TP / FP at P ≥ 0.99 |
|---|---|---|---|---|---|---|
| `2026-12-07_catalog_v4_physical_host` | reported | 0.9817 | 0.9740 | 0.6853 | 0.5044 | 2,311 / 23 |
| `2026-12-07_catalog_v3_physical_host_full` | development (before the corrections above) | 0.9812 | 0.9736 | 0.6786 | 0.5523 | 2,536 / 25 |
| `2026-09-19_catalog_v3_physical_host` | development (single-learner agents) | 0.9810 | 0.9731 | 0.6559 | 0.5394 | 2,477 / 25 |
| `2026-09-18_catalog_v3_rankblend` | development (mission-ID folds, full-sample agent columns) | 0.9816 | 0.9741 | 0.6786 | 0.5560 | 2,553 / 25 |

The development runs fold on mission-native host IDs and/or represent each agent ensemble by
its highest-weight learner; they record how the recipe was selected and are not quoted as
results.
