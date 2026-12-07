# Development search reports (W1–W9)

Reports of the model-development search that selected the rank-blend recipe. These runs use
`GroupKFold(5)` on mission-native `host_star_id` with the agent columns of
`runs/2026-09-17_catalog_v2`; they record how the recipe was chosen and are not the reported
evaluation. The families listed in Section 4.4 of the paper were re-evaluated under the
physical-host nested protocol in `runs/2026-12-07_catalog_v4_physical_host`
(`results/search_summary.json`).

| Report | Topic |
|---|---|
| `w1_hard_negatives.md` | Hard-negative mining and hard false negatives |
| `w2_objective_weighting.md` | Class weights, focal weights |
| `w3_mission_specific.md` | Mission interactions, per-mission models and calibrators |
| `w4_feature_engineering.md` | Engineered feature batches and permutation pruning |
| `w5_diverse_ensemble.md` | Diverse tabular ensemble (Branch A) |
| `w6_specialists.md` | Restricted specialists |
| `w7_hyperparameter.md` | Optuna search |
| `w8_calibration.md` | Platt / isotonic calibration and mission thresholds |
| `w9_verify_combine.md` | Eight-seed verification and combination |
| `mission_id_numbers.json` | Development-stage metrics (`experiments/verify_mission_id_metrics.py`) |
