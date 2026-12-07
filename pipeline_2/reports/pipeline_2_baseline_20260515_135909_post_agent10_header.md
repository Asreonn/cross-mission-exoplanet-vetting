# Pipeline 2 Baseline

- Timestamp: `20260515_135909`
- Metrics: `<project>/pipeline_2/results/meta_model_metrics.csv`
- Schema: `<project>/pipeline_2/results/meta_dataset_schema.json`

## Best By ROC-AUC

- model: `mean_tree_meta`
- threshold: `0.484558`
- accuracy: `0.958455`
- precision: `0.939252`
- recall: `0.962979`
- f1: `0.950968`
- roc_auc: `0.992865`
- avg_precision: `0.990171`

## Top Models

| model              | threshold | accuracy | precision | recall   | f1       | roc_auc  | avg_precision | brier    | tn   | fp  | fn  | tp   |
| ------------------ | --------- | -------- | --------- | -------- | -------- | -------- | ------------- | -------- | ---- | --- | --- | ---- |
| mean_tree_meta     | 0.484558  | 0.958455 | 0.939252  | 0.962979 | 0.950968 | 0.992865 | 0.990171      | 0.031145 | 6098 | 286 | 170 | 4422 |
| mean_tree_meta     | 0.500000  | 0.958364 | 0.941302  | 0.960366 | 0.950738 | 0.992865 | 0.990171      | 0.031145 | 6109 | 275 | 182 | 4410 |
| stacked_meta_blend | 0.561072  | 0.958455 | 0.945690  | 0.955575 | 0.950607 | 0.992697 | 0.989885      | 0.031267 | 6132 | 252 | 204 | 4388 |
| stacked_meta_blend | 0.500000  | 0.957453 | 0.939672  | 0.959930 | 0.949693 | 0.992697 | 0.989885      | 0.031267 | 6101 | 283 | 184 | 4408 |
| auc_weighted_meta  | 0.500000  | 0.956906 | 0.937912  | 0.960584 | 0.949112 | 0.992635 | 0.989855      | 0.031720 | 6092 | 292 | 181 | 4411 |
| auc_weighted_meta  | 0.549437  | 0.958181 | 0.945847  | 0.954704 | 0.950255 | 0.992635 | 0.989855      | 0.031720 | 6133 | 251 | 208 | 4384 |
| rank_mean_meta     | 0.570001  | 0.957544 | 0.937447  | 0.962761 | 0.949936 | 0.992609 | 0.989746      | 0.091486 | 6089 | 295 | 171 | 4421 |
| rank_mean_meta     | 0.500000  | 0.919187 | 0.841601  | 0.993902 | 0.911433 | 0.992609 | 0.989746      | 0.091486 | 5525 | 859 | 28  | 4564 |
| lightgbm_meta      | 0.500000  | 0.958273 | 0.940537  | 0.961019 | 0.950668 | 0.992394 | 0.989006      | 0.031232 | 6105 | 279 | 179 | 4413 |
| lightgbm_meta      | 0.436010  | 0.958546 | 0.936669  | 0.966246 | 0.951227 | 0.992394 | 0.989006      | 0.031232 | 6084 | 300 | 155 | 4437 |
| extra_trees_meta   | 0.497226  | 0.955175 | 0.935614  | 0.958841 | 0.947085 | 0.991968 | 0.988966      | 0.035154 | 6081 | 303 | 189 | 4403 |
| extra_trees_meta   | 0.500000  | 0.954902 | 0.935944  | 0.957753 | 0.946723 | 0.991968 | 0.988966      | 0.035154 | 6083 | 301 | 194 | 4398 |

## Dataset Schema

- Agents: `agent_1_orbital_periodicity, agent_2_transit_photometry, agent_3_host_star, agent_4_planet_plausibility, agent_5_contamination, agent_6_multi_system, agent_7_signal_quality, agent_8_false_positive, agent_9_transit_diagnostic, agent_10_centroid_pixel_contamination`
- Skipped optional agents: ``
- Engineered features: `38`
- System context features: `18`
- Domain evidence features: `6`
- External prediction features: `47`
- Prediction evidence features: `12`

## Note

This file freezes the current OOF/CV state before ExoMiner-style diagnostic expansion.
