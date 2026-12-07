# Pipeline 2 Baseline

- Timestamp: `20260516_140243`
- Metrics: `<project>/pipeline_2/results/meta_model_metrics.csv`
- Schema: `<project>/pipeline_2/results/meta_dataset_schema.json`

## Best By ROC-AUC

- model: `mean_tree_meta`
- threshold: `0.285299`
- accuracy: `0.951986`
- precision: `0.907723`
- recall: `0.985409`
- f1: `0.944972`
- roc_auc: `0.993532`
- avg_precision: `0.991095`

## Recommended By Selection Objective

- strategy: `precision_guard_oof`
- model: `mean_tree_meta`
- threshold: `0.901895`
- accuracy: `0.919916`
- precision: `0.990230`
- recall: `0.816638`
- f1: `0.895095`
- roc_auc: `0.993532`
- avg_precision: `0.991095`
- tn: `6347`
- fp: `37`
- fn: `842`
- tp: `3750`

## Top Models

| model              | threshold | accuracy | precision | recall   | f1       | roc_auc  | avg_precision | brier    | tn   | fp  | fn  | tp   |
| ------------------ | --------- | -------- | --------- | -------- | -------- | -------- | ------------- | -------- | ---- | --- | --- | ---- |
| mean_tree_meta     | 0.285299  | 0.951986 | 0.907723  | 0.985409 | 0.944972 | 0.993532 | 0.991095      | 0.029598 | 5924 | 460 | 67  | 4525 |
| mean_tree_meta     | 0.530943  | 0.961097 | 0.948332  | 0.959277 | 0.953773 | 0.993532 | 0.991095      | 0.029598 | 6144 | 240 | 187 | 4405 |
| mean_tree_meta     | 0.500000  | 0.960550 | 0.943485  | 0.963415 | 0.953346 | 0.993532 | 0.991095      | 0.029598 | 6119 | 265 | 168 | 4424 |
| mean_tree_meta     | 0.901895  | 0.919916 | 0.990230  | 0.816638 | 0.895095 | 0.993532 | 0.991095      | 0.029598 | 6347 | 37  | 842 | 3750 |
| mean_tree_meta     | 0.443445  | 0.959275 | 0.935308  | 0.969730 | 0.952208 | 0.993532 | 0.991095      | 0.029598 | 6076 | 308 | 139 | 4453 |
| stacked_meta_blend | 0.231938  | 0.953079 | 0.911071  | 0.983885 | 0.946079 | 0.993350 | 0.990752      | 0.029712 | 5943 | 441 | 74  | 4518 |
| stacked_meta_blend | 0.523627  | 0.960641 | 0.945396  | 0.961455 | 0.953358 | 0.993350 | 0.990752      | 0.029712 | 6129 | 255 | 177 | 4415 |
| stacked_meta_blend | 0.500000  | 0.959913 | 0.942078  | 0.963415 | 0.952627 | 0.993350 | 0.990752      | 0.029712 | 6112 | 272 | 168 | 4424 |
| stacked_meta_blend | 0.954995  | 0.914085 | 0.990062  | 0.802700 | 0.886590 | 0.993350 | 0.990752      | 0.029712 | 6347 | 37  | 906 | 3686 |
| stacked_meta_blend | 0.369849  | 0.959001 | 0.931099  | 0.974085 | 0.952107 | 0.993350 | 0.990752      | 0.029712 | 6053 | 331 | 119 | 4473 |
| auc_weighted_meta  | 0.500000  | 0.958181 | 0.940337  | 0.961019 | 0.950565 | 0.993304 | 0.990773      | 0.030178 | 6104 | 280 | 179 | 4413 |
| auc_weighted_meta  | 0.434718  | 0.958181 | 0.931330  | 0.971690 | 0.951082 | 0.993304 | 0.990773      | 0.030178 | 6055 | 329 | 130 | 4462 |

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
