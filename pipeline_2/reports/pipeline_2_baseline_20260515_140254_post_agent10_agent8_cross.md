# Pipeline 2 Baseline

- Timestamp: `20260515_140254`
- Metrics: `<project>/pipeline_2/results/meta_model_metrics.csv`
- Schema: `<project>/pipeline_2/results/meta_dataset_schema.json`

## Best By ROC-AUC

- model: `mean_tree_meta`
- threshold: `0.492494`
- accuracy: `0.958637`
- precision: `0.940775`
- recall: `0.961672`
- f1: `0.951109`
- roc_auc: `0.992846`
- avg_precision: `0.990179`

## Top Models

| model              | threshold | accuracy | precision | recall   | f1       | roc_auc  | avg_precision | brier    | tn   | fp  | fn  | tp   |
| ------------------ | --------- | -------- | --------- | -------- | -------- | -------- | ------------- | -------- | ---- | --- | --- | ---- |
| mean_tree_meta     | 0.492494  | 0.958637 | 0.940775  | 0.961672 | 0.951109 | 0.992846 | 0.990179      | 0.031215 | 6106 | 278 | 176 | 4416 |
| mean_tree_meta     | 0.500000  | 0.958273 | 0.941289  | 0.960148 | 0.950625 | 0.992846 | 0.990179      | 0.031215 | 6109 | 275 | 183 | 4409 |
| stacked_meta_blend | 0.526951  | 0.958728 | 0.943433  | 0.958841 | 0.951075 | 0.992669 | 0.989861      | 0.031332 | 6120 | 264 | 189 | 4403 |
| stacked_meta_blend | 0.500000  | 0.957817 | 0.940286  | 0.960148 | 0.950113 | 0.992669 | 0.989861      | 0.031332 | 6104 | 280 | 183 | 4409 |
| auc_weighted_meta  | 0.500000  | 0.956724 | 0.937886  | 0.960148 | 0.948886 | 0.992619 | 0.989867      | 0.031787 | 6092 | 292 | 183 | 4409 |
| auc_weighted_meta  | 0.466166  | 0.957817 | 0.934540  | 0.966899 | 0.950444 | 0.992619 | 0.989867      | 0.031787 | 6073 | 311 | 152 | 4440 |
| rank_mean_meta     | 0.567815  | 0.957362 | 0.935205  | 0.964939 | 0.949839 | 0.992566 | 0.989700      | 0.091417 | 6077 | 307 | 161 | 4431 |
| rank_mean_meta     | 0.500000  | 0.919825 | 0.843068  | 0.993249 | 0.912018 | 0.992566 | 0.989700      | 0.091417 | 5535 | 849 | 31  | 4561 |
| lightgbm_meta      | 0.500000  | 0.957544 | 0.940812  | 0.958841 | 0.949741 | 0.992290 | 0.988837      | 0.031395 | 6107 | 277 | 189 | 4403 |
| lightgbm_meta      | 0.559000  | 0.959001 | 0.947881  | 0.954486 | 0.951172 | 0.992290 | 0.988837      | 0.031395 | 6143 | 241 | 209 | 4383 |
| extra_trees_meta   | 0.472928  | 0.954993 | 0.928482  | 0.966899 | 0.947301 | 0.991961 | 0.988977      | 0.035193 | 6042 | 342 | 152 | 4440 |
| extra_trees_meta   | 0.500000  | 0.953353 | 0.933305  | 0.956882 | 0.944946 | 0.991961 | 0.988977      | 0.035193 | 6070 | 314 | 198 | 4394 |

## Dataset Schema

- Agents: `agent_1_orbital_periodicity, agent_2_transit_photometry, agent_3_host_star, agent_4_planet_plausibility, agent_5_contamination, agent_6_multi_system, agent_7_signal_quality, agent_8_false_positive, agent_9_transit_diagnostic, agent_10_centroid_pixel_contamination`
- Skipped optional agents: ``
- Engineered features: `38`
- System context features: `18`
- Domain evidence features: `6`
- External prediction features: `47`
- Prediction evidence features: `14`

## Note

This file freezes the current OOF/CV state before ExoMiner-style diagnostic expansion.
