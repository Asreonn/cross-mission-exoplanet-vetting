# Pipeline 2 Baseline

- Timestamp: `20260516_140334`
- Metrics: `<project>/pipeline_2/results/meta_model_metrics.csv`
- Schema: `<project>/pipeline_2/results/meta_dataset_schema.json`

## Best By ROC-AUC

- model: `mean_tree_meta`
- threshold: `0.303239`
- accuracy: `0.952624`
- precision: `0.909823`
- recall: `0.984321`
- f1: `0.945607`
- roc_auc: `0.993275`
- avg_precision: `0.990683`

## Recommended By Selection Objective

- strategy: `precision_guard_oof`
- model: `mean_tree_meta`
- threshold: `0.909002`
- accuracy: `0.914723`
- precision: `0.990080`
- recall: `0.804225`
- f1: `0.887527`
- roc_auc: `0.993275`
- avg_precision: `0.990683`
- tn: `6347`
- fp: `37`
- fn: `899`
- tp: `3693`

## Top Models

| model              | threshold | accuracy | precision | recall   | f1       | roc_auc  | avg_precision | brier    | tn   | fp  | fn  | tp   |
| ------------------ | --------- | -------- | --------- | -------- | -------- | -------- | ------------- | -------- | ---- | --- | --- | ---- |
| mean_tree_meta     | 0.303239  | 0.952624 | 0.909823  | 0.984321 | 0.945607 | 0.993275 | 0.990683      | 0.030053 | 5936 | 448 | 72  | 4520 |
| mean_tree_meta     | 0.497308  | 0.960368 | 0.942516  | 0.964068 | 0.953170 | 0.993275 | 0.990683      | 0.030053 | 6114 | 270 | 165 | 4427 |
| mean_tree_meta     | 0.500000  | 0.960277 | 0.942693  | 0.963632 | 0.953048 | 0.993275 | 0.990683      | 0.030053 | 6115 | 269 | 167 | 4425 |
| mean_tree_meta     | 0.909002  | 0.914723 | 0.990080  | 0.804225 | 0.887527 | 0.993275 | 0.990683      | 0.030053 | 6347 | 37  | 899 | 3693 |
| mean_tree_meta     | 0.447413  | 0.959639 | 0.935545  | 0.970383 | 0.952646 | 0.993275 | 0.990683      | 0.030053 | 6077 | 307 | 136 | 4456 |
| stacked_meta_blend | 0.233514  | 0.952168 | 0.909237  | 0.983885 | 0.945089 | 0.993119 | 0.990423      | 0.030072 | 5933 | 451 | 74  | 4518 |
| stacked_meta_blend | 0.505154  | 0.960095 | 0.943046  | 0.962761 | 0.952802 | 0.993119 | 0.990423      | 0.030072 | 6117 | 267 | 171 | 4421 |
| stacked_meta_blend | 0.500000  | 0.960004 | 0.942468  | 0.963197 | 0.952719 | 0.993119 | 0.990423      | 0.030072 | 6114 | 270 | 169 | 4423 |
| stacked_meta_blend | 0.955897  | 0.912263 | 0.990008  | 0.798345 | 0.883906 | 0.993119 | 0.990423      | 0.030072 | 6347 | 37  | 926 | 3666 |
| stacked_meta_blend | 0.424009  | 0.959275 | 0.935857  | 0.969077 | 0.952177 | 0.993119 | 0.990423      | 0.030072 | 6079 | 305 | 142 | 4450 |
| auc_weighted_meta  | 0.500000  | 0.958273 | 0.940162  | 0.961455 | 0.950689 | 0.993096 | 0.990436      | 0.030555 | 6103 | 281 | 177 | 4415 |
| auc_weighted_meta  | 0.448170  | 0.957908 | 0.932008  | 0.970166 | 0.950704 | 0.993096 | 0.990436      | 0.030555 | 6059 | 325 | 137 | 4455 |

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
