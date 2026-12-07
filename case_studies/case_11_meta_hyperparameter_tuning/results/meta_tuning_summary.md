# Case 11 Meta-Model Hyperparameter Tuning Summary

This study tunes the selected final-layer families: LightGBM and ExtraTrees.

Dataset: `<project>/case_studies/case_10_selected_agent_hyperparameter_tuning/results/tuned_agent_oof_predictions.csv`
Grid: `paper`
Folds: `5`
Optimization metric: `f1`

## Best Rows

| model | feature_set | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm_meta | all | 0.5457 | 0.9309 | 0.8839 | 0.9414 | 0.9117 | 0.9772 | 0.9573 | 0.0540 |
| extra_trees_meta | all | 0.5376 | 0.9302 | 0.8894 | 0.9317 | 0.9101 | 0.9784 | 0.9572 | 0.0530 |
| lightgbm_meta | all_derived | 0.4769 | 0.9284 | 0.8695 | 0.9546 | 0.9100 | 0.9769 | 0.9548 | 0.0544 |
| lightgbm_meta | no5 | 0.5600 | 0.9294 | 0.8802 | 0.9419 | 0.9100 | 0.9767 | 0.9557 | 0.0556 |
| extra_trees_meta | all_derived | 0.4977 | 0.9285 | 0.8747 | 0.9473 | 0.9095 | 0.9774 | 0.9563 | 0.0538 |
| extra_trees_meta | no5 | 0.5463 | 0.9285 | 0.8752 | 0.9465 | 0.9095 | 0.9767 | 0.9535 | 0.0577 |
| lightgbm_meta | no5_derived | 0.5383 | 0.9284 | 0.8756 | 0.9457 | 0.9093 | 0.9763 | 0.9539 | 0.0554 |
| extra_trees_meta | no5_derived | 0.5225 | 0.9281 | 0.8740 | 0.9470 | 0.9090 | 0.9769 | 0.9546 | 0.0549 |

The final threshold is selected in Case 12 from the OOF scores saved here.
