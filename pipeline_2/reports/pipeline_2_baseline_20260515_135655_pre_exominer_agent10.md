# Pipeline 2 Baseline

- Timestamp: `20260515_135655`
- Metrics: `<project>/pipeline_2/results/meta_model_metrics.csv`
- Schema: `<project>/pipeline_2/results/meta_dataset_schema.json`

## Best By ROC-AUC

- model: `mean_tree_meta`
- threshold: `0.450664`
- accuracy: `0.958728`
- precision: `0.934495`
- recall: `0.969294`
- f1: `0.951577`
- roc_auc: `0.992787`
- avg_precision: `0.989993`

## Top Models

| model              | threshold | accuracy | precision | recall   | f1       | roc_auc  | avg_precision | brier    | tn   | fp  | fn  | tp   |
| ------------------ | --------- | -------- | --------- | -------- | -------- | -------- | ------------- | -------- | ---- | --- | --- | ---- |
| mean_tree_meta     | 0.450664  | 0.958728 | 0.934495  | 0.969294 | 0.951577 | 0.992787 | 0.989993      | 0.031047 | 6072 | 312 | 141 | 4451 |
| mean_tree_meta     | 0.500000  | 0.958181 | 0.939962  | 0.961455 | 0.950587 | 0.992787 | 0.989993      | 0.031047 | 6102 | 282 | 177 | 4415 |
| stacked_meta_blend | 0.464268  | 0.958910 | 0.938016  | 0.965592 | 0.951604 | 0.992553 | 0.989565      | 0.031168 | 6091 | 293 | 158 | 4434 |
| stacked_meta_blend | 0.500000  | 0.958181 | 0.939774  | 0.961672 | 0.950597 | 0.992553 | 0.989565      | 0.031168 | 6101 | 283 | 176 | 4416 |
| auc_weighted_meta  | 0.500000  | 0.957544 | 0.939123  | 0.960801 | 0.949839 | 0.992517 | 0.989641      | 0.031725 | 6098 | 286 | 180 | 4412 |
| auc_weighted_meta  | 0.494077  | 0.957726 | 0.938589  | 0.961890 | 0.950097 | 0.992517 | 0.989641      | 0.031725 | 6095 | 289 | 175 | 4417 |
| rank_mean_meta     | 0.573524  | 0.958181 | 0.941654  | 0.959495 | 0.950491 | 0.992434 | 0.989394      | 0.091541 | 6111 | 273 | 186 | 4406 |
| rank_mean_meta     | 0.500000  | 0.918550 | 0.841018  | 0.993031 | 0.910725 | 0.992434 | 0.989394      | 0.091541 | 5522 | 862 | 32  | 4560 |
| lightgbm_meta      | 0.500000  | 0.957179 | 0.940950  | 0.957753 | 0.949277 | 0.992224 | 0.988777      | 0.031358 | 6108 | 276 | 194 | 4398 |
| lightgbm_meta      | 0.435586  | 0.958273 | 0.936076  | 0.966246 | 0.950922 | 0.992224 | 0.988777      | 0.031358 | 6081 | 303 | 155 | 4437 |
| extra_trees_meta   | 0.529282  | 0.956906 | 0.943189  | 0.954486 | 0.948804 | 0.992020 | 0.988947      | 0.034804 | 6120 | 264 | 209 | 4383 |
| extra_trees_meta   | 0.500000  | 0.955722 | 0.934958  | 0.961019 | 0.947809 | 0.992020 | 0.988947      | 0.034804 | 6077 | 307 | 179 | 4413 |

## Dataset Schema

- Agents: `agent_1_orbital_periodicity, agent_2_transit_photometry, agent_3_host_star, agent_4_planet_plausibility, agent_5_contamination, agent_6_multi_system, agent_7_signal_quality, agent_8_false_positive, agent_9_transit_diagnostic`
- Skipped optional agents: ``
- Engineered features: `38`
- System context features: `18`
- Domain evidence features: `6`
- External prediction features: `33`
- Prediction evidence features: `7`

## Note

This file freezes the current OOF/CV state before ExoMiner-style diagnostic expansion.
