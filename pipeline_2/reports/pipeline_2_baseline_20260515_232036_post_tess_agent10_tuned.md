# Pipeline 2 Baseline

- Timestamp: `20260515_232036`
- Metrics: `<project>/pipeline_2/results/meta_model_metrics.csv`
- Schema: `<project>/pipeline_2/results/meta_dataset_schema.json`

## Best By ROC-AUC

- model: `mean_tree_meta`
- threshold: `0.530943`
- accuracy: `0.961097`
- precision: `0.948332`
- recall: `0.959277`
- f1: `0.953773`
- roc_auc: `0.993532`
- avg_precision: `0.991095`

## Top Models

| model              | threshold | accuracy | precision | recall   | f1       | roc_auc  | avg_precision | brier    | tn   | fp  | fn  | tp   |
| ------------------ | --------- | -------- | --------- | -------- | -------- | -------- | ------------- | -------- | ---- | --- | --- | ---- |
| mean_tree_meta     | 0.530943  | 0.961097 | 0.948332  | 0.959277 | 0.953773 | 0.993532 | 0.991095      | 0.029598 | 6144 | 240 | 187 | 4405 |
| mean_tree_meta     | 0.500000  | 0.960550 | 0.943485  | 0.963415 | 0.953346 | 0.993532 | 0.991095      | 0.029598 | 6119 | 265 | 168 | 4424 |
| stacked_meta_blend | 0.523627  | 0.960641 | 0.945396  | 0.961455 | 0.953358 | 0.993350 | 0.990752      | 0.029712 | 6129 | 255 | 177 | 4415 |
| stacked_meta_blend | 0.500000  | 0.959913 | 0.942078  | 0.963415 | 0.952627 | 0.993350 | 0.990752      | 0.029712 | 6112 | 272 | 168 | 4424 |
| auc_weighted_meta  | 0.500000  | 0.958181 | 0.940337  | 0.961019 | 0.950565 | 0.993304 | 0.990773      | 0.030178 | 6104 | 280 | 179 | 4413 |
| auc_weighted_meta  | 0.550921  | 0.960550 | 0.949816  | 0.956228 | 0.953011 | 0.993304 | 0.990773      | 0.030178 | 6152 | 232 | 201 | 4391 |
| lightgbm_meta      | 0.500000  | 0.960277 | 0.945159  | 0.960801 | 0.952916 | 0.993277 | 0.990277      | 0.029528 | 6128 | 256 | 180 | 4412 |
| lightgbm_meta      | 0.462434  | 0.961188 | 0.943758  | 0.964721 | 0.954124 | 0.993277 | 0.990277      | 0.029528 | 6120 | 264 | 162 | 4430 |
| rank_mean_meta     | 0.578474  | 0.959639 | 0.948541  | 0.955357 | 0.951937 | 0.993235 | 0.990580      | 0.091040 | 6146 | 238 | 205 | 4387 |
| rank_mean_meta     | 0.500000  | 0.921192 | 0.844137  | 0.995427 | 0.913561 | 0.993235 | 0.990580      | 0.091040 | 5540 | 844 | 21  | 4571 |
| extra_trees_meta   | 0.457767  | 0.955813 | 0.925420  | 0.972779 | 0.948508 | 0.992568 | 0.989810      | 0.033851 | 6024 | 360 | 125 | 4467 |
| extra_trees_meta   | 0.500000  | 0.955722 | 0.933855  | 0.962326 | 0.947876 | 0.992568 | 0.989810      | 0.033851 | 6071 | 313 | 173 | 4419 |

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
