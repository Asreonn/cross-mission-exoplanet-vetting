# Case 12 Final Threshold and Architecture Selection Summary

This report selects the tuned Pipeline 2 decision threshold from OOF predictions.

## Final Selection

| score_column | strategy | threshold_policy | threshold | accuracy | precision | recall | f1 | roc_auc | brier | ece | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm_meta_all_oof | best_f1 | global | 0.5457 | 0.9309 | 0.8839 | 0.9414 | 0.9117 | 0.9772 | 0.0540 | 0.0200 | 460 | 218 |

## Top Threshold Rows

| score_column | strategy | threshold_policy | threshold | accuracy | precision | recall | f1 | roc_auc | brier | ece | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm_meta_all_oof | mission_best_f1 | per_mission | nan | 0.9310 | 0.8839 | 0.9417 | 0.9119 | 0.9772 | 0.0540 | 0.0200 | 460 | 217 |
| mean_best_meta_oof | mission_best_f1 | per_mission | nan | 0.9303 | 0.8765 | 0.9500 | 0.9118 | 0.9786 | 0.0526 | 0.0155 | 498 | 186 |
| lightgbm_meta_all_oof | best_f1 | global | 0.5457 | 0.9309 | 0.8839 | 0.9414 | 0.9117 | 0.9772 | 0.0540 | 0.0200 | 460 | 218 |
| lightgbm_meta_all_oof | youden_j | global | 0.5457 | 0.9309 | 0.8839 | 0.9414 | 0.9117 | 0.9772 | 0.0540 | 0.0200 | 460 | 218 |
| mean_best_meta_oof | best_f1 | global | 0.5154 | 0.9306 | 0.8815 | 0.9438 | 0.9116 | 0.9786 | 0.0526 | 0.0155 | 472 | 209 |
| mean_best_meta_oof | youden_j | global | 0.4762 | 0.9298 | 0.8741 | 0.9519 | 0.9113 | 0.9786 | 0.0526 | 0.0155 | 510 | 179 |
| mean_best_meta_oof | default_0_5 | global | 0.5000 | 0.9300 | 0.8781 | 0.9468 | 0.9111 | 0.9786 | 0.0526 | 0.0155 | 489 | 198 |
| mean_best_meta_oof | recall_floor_0.95 | global | 0.4859 | 0.9297 | 0.8752 | 0.9500 | 0.9111 | 0.9786 | 0.0526 | 0.0155 | 504 | 186 |
| extra_trees_meta_all_oof | mission_best_f1 | per_mission | nan | 0.9308 | 0.8890 | 0.9341 | 0.9110 | 0.9784 | 0.0530 | 0.0177 | 434 | 245 |
| lightgbm_meta_all_derived_oof | mission_best_f1 | per_mission | nan | 0.9292 | 0.8730 | 0.9519 | 0.9108 | 0.9769 | 0.0544 | 0.0203 | 515 | 179 |

## Per-Mission Final Metrics

| source_mission | n | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | ece | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Kepler | 7366 | 0.5457 | 0.9669 | 0.9387 | 0.9645 | 0.9514 | 0.9879 | 0.9712 | 0.0289 | 0.0114 | 4733 | 156 | 88 | 2389 |
| TESS | 2443 | 0.5457 | 0.8223 | 0.7855 | 0.8954 | 0.8368 | 0.9024 | 0.9002 | 0.1297 | 0.0562 | 896 | 304 | 130 | 1113 |

## Baseline Comparison

| system | model | strategy | accuracy | precision | recall | f1 | roc_auc | brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| case_12_tuned_final | lightgbm_meta_all_oof | best_f1 | 0.9309 | 0.8839 | 0.9414 | 0.9117 | 0.9772 | 0.0540 |
| pipeline_2_current | lightgbm_meta | best_f1_oof | 0.9306 | 0.9074 | 0.9288 | 0.9180 | 0.9806 | 0.0524 |

## Bootstrap Confidence Intervals

| metric | mean | std | ci_low_2_5 | ci_high_97_5 | iterations |
| --- | --- | --- | --- | --- | --- |
| accuracy | 0.9308 | 0.0025 | 0.9259 | 0.9357 | 1000 |
| precision | 0.8838 | 0.0050 | 0.8736 | 0.8934 | 1000 |
| recall | 0.9414 | 0.0040 | 0.9334 | 0.9493 | 1000 |
| f1 | 0.9116 | 0.0033 | 0.9053 | 0.9184 | 1000 |
| roc_auc | 0.9772 | 0.0013 | 0.9747 | 0.9796 | 1000 |
| avg_precision | 0.9573 | 0.0030 | 0.9511 | 0.9630 | 1000 |
| brier | 0.0541 | 0.0017 | 0.0508 | 0.0573 | 1000 |
| ece | 0.0209 | 0.0021 | 0.0168 | 0.0252 | 1000 |

Per-mission thresholds are calibration policies, not new predictive features. Report them separately if selected.

Use this result as the tuned OOF validation claim. Full-fit results remain an optimistic upper-bound only.
