# Mission-Specific Meta Model Results

Separate OOF meta-models were trained for `ALL`, `Kepler`, `K2`, and `TESS`.

## Dataset Split

| scope | path | rows | positives | negatives | positive_rate |
| --- | --- | --- | --- | --- | --- |
| ALL | case_studies/case_17_mission_specific_meta/results_comprehensive/datasets/meta_dataset_ALL.csv | 10976 | 4592 | 6384 | 0.418367 |
| Kepler | case_studies/case_17_mission_specific_meta/results_comprehensive/datasets/meta_dataset_Kepler.csv | 7585 | 2746 | 4839 | 0.362030 |
| K2 | case_studies/case_17_mission_specific_meta/results_comprehensive/datasets/meta_dataset_K2.csv | 829 | 579 | 250 | 0.698432 |
| TESS | case_studies/case_17_mission_specific_meta/results_comprehensive/datasets/meta_dataset_TESS.csv | 2562 | 1267 | 1295 | 0.494536 |

## Applied Overrides

```json
[
  {
    "label": "agent9_baseline_signal",
    "path": "<project>/case_studies/case_16_exominer_reproduction/results/agent9_cuda/agent9_baseline_signal/agent9_oof_predictions.csv",
    "applied": true,
    "rows": 10971,
    "updated_columns": [
      "agent_9_transit_diagnostic_oof_probability"
    ],
    "added_columns": []
  },
  {
    "label": "agent10_timeseries",
    "path": "<project>/case_studies/case_16_exominer_reproduction/results/fast2/agent10_timeseries/oof_predictions.csv",
    "applied": true,
    "rows": 10976,
    "updated_columns": [
      "agent_10_centroid_pixel_contamination_oof_probability",
      "agent_10_has_local_centroid",
      "agent_10_local_raw_fits_count",
      "agent_10_crowdsap_mean",
      "agent_10_flfrcsap_mean",
      "agent_10_quality_bad_fraction",
      "agent_10_in_transit_points",
      "agent_10_centroid_shift_px",
      "agent_10_centroid_shift_sigma",
      "agent_10_centroid_scatter_px",
      "agent_10_off_target_risk",
      "agent_10_pixel_contamination_score",
      "agent_10_centroid_consistency_score",
      "agent_10_difference_image_confidence",
      "agent_10_missing_raw_fits_flag"
    ],
    "added_columns": []
  }
]
```

## Best Rows Per Scope

| scope | selection | model | strategy | constraint_met | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALL | validation_precision_guard | lightgbm_deeper_meta | precision_guard_oof | True | 0.997780 | 0.919278 | 0.990212 | 0.815113 | 0.894171 | 0.993837 | 0.991065 | 37 | 849 |
| ALL | discovery_f2 | mean_tree_meta | best_f2_oof | True | 0.246140 | 0.956268 | 0.918908 | 0.982143 | 0.949474 | 0.993537 | 0.990950 | 398 | 82 |
| Kepler | validation_precision_guard | lightgbm_wide_meta | precision_guard_oof | True | 0.992958 | 0.974291 | 0.990012 | 0.938456 | 0.963545 | 0.997577 | 0.995704 | 26 | 169 |
| Kepler | discovery_f2 | auc_weighted_meta | best_f2_oof | True | 0.279396 | 0.982070 | 0.962438 | 0.989075 | 0.975575 | 0.997671 | 0.996170 | 106 | 30 |
| K2 | validation_precision_guard | auc_weighted_meta | precision_guard_oof | True | 0.843979 | 0.968637 | 0.991119 | 0.963731 | 0.977233 | 0.995634 | 0.997748 | 5 | 21 |
| K2 | discovery_f2 | extra_trees_meta | best_f2_oof | True | 0.594178 | 0.983112 | 0.978003 | 0.998273 | 0.988034 | 0.995959 | 0.998063 | 13 | 1 |
| TESS | validation_precision_guard | lightgbm_meta | precision_guard_oof | True | 0.989832 | 0.752537 | 0.990698 | 0.504341 | 0.668410 | 0.966287 | 0.965545 | 6 | 628 |
| TESS | discovery_f2 | auc_weighted_meta | best_f2_oof | True | 0.265126 | 0.887588 | 0.839224 | 0.955801 | 0.893727 | 0.965470 | 0.964210 | 232 | 56 |

## Routed Combined Results

| selection | threshold_policy | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| router_validation_precision_guard | mission_specific | 0.922103 | 0.990291 | 0.821864 | 0.898251 | 0.992975 | 0.989555 | 0.028252 | 6347 | 37 | 818 | 3774 |
| router_discovery_f2 | mission_specific | 0.960095 | 0.927718 | 0.981054 | 0.953641 | 0.993849 | 0.991316 | 0.027086 | 6033 | 351 | 87 | 4505 |

## Validation Candidates

| scope | model | strategy | constraint_met | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALL | lightgbm_deeper_meta | precision_guard_oof | True | 0.997780 | 0.919278 | 0.990212 | 0.815113 | 0.894171 | 0.993837 | 0.991065 | 37 | 849 |
| ALL | lightgbm_wide_meta | precision_guard_oof | True | 0.998896 | 0.918003 | 0.990175 | 0.812064 | 0.892319 | 0.993690 | 0.990737 | 37 | 863 |
| ALL | lightgbm_meta | precision_guard_oof | True | 0.967482 | 0.917183 | 0.990152 | 0.810105 | 0.891125 | 0.993444 | 0.990471 | 37 | 872 |
| ALL | lightgbm_regularized_meta | precision_guard_oof | True | 0.986165 | 0.916910 | 0.990144 | 0.809451 | 0.890726 | 0.993788 | 0.991056 | 37 | 875 |
| ALL | mean_tree_meta | precision_guard_oof | True | 0.926562 | 0.916090 | 0.990120 | 0.807491 | 0.889529 | 0.993537 | 0.990950 | 37 | 884 |
| ALL | auc_weighted_meta | precision_guard_oof | True | 0.928548 | 0.915725 | 0.990110 | 0.806620 | 0.888996 | 0.993508 | 0.990935 | 37 | 888 |
| ALL | extra_trees_precise_meta | precision_guard_oof | True | 0.889348 | 0.914541 | 0.990075 | 0.803789 | 0.887260 | 0.992726 | 0.989733 | 37 | 901 |
| ALL | random_forest_large_meta | precision_guard_oof | True | 0.879317 | 0.908163 | 0.990153 | 0.788328 | 0.877789 | 0.992221 | 0.988939 | 36 | 972 |
| ALL | extra_trees_large_meta | precision_guard_oof | True | 0.891875 | 0.906979 | 0.990118 | 0.785497 | 0.876017 | 0.992787 | 0.989814 | 36 | 985 |
| ALL | logistic_meta_low_c | precision_guard_oof | True | 0.957749 | 0.898597 | 0.990138 | 0.765244 | 0.863285 | 0.991179 | 0.987716 | 35 | 1078 |
| ALL | extra_trees_meta | precision_guard_oof | True | 0.899402 | 0.898141 | 0.990124 | 0.764155 | 0.862586 | 0.992055 | 0.989042 | 35 | 1083 |
| ALL | logistic_meta | precision_guard_oof | True | 0.961588 | 0.897959 | 0.990119 | 0.763720 | 0.862306 | 0.990888 | 0.987268 | 35 | 1085 |
| ALL | logistic_meta_high_c | precision_guard_oof | True | 0.964311 | 0.895773 | 0.990051 | 0.758493 | 0.858940 | 0.990645 | 0.987015 | 35 | 1109 |
| K2 | auc_weighted_meta | precision_guard_oof | True | 0.843979 | 0.968637 | 0.991119 | 0.963731 | 0.977233 | 0.995634 | 0.997748 | 5 | 21 |
| K2 | extra_trees_meta | precision_guard_oof | True | 0.784535 | 0.967431 | 0.991103 | 0.962003 | 0.976337 | 0.995959 | 0.998063 | 5 | 22 |
| K2 | logistic_meta | precision_guard_oof | True | 0.827942 | 0.965018 | 0.991071 | 0.958549 | 0.974539 | 0.993347 | 0.997144 | 5 | 24 |
| K2 | logistic_meta_high_c | precision_guard_oof | True | 0.829209 | 0.965018 | 0.991071 | 0.958549 | 0.974539 | 0.992428 | 0.996802 | 5 | 24 |
| K2 | lightgbm_deeper_meta | precision_guard_oof | True | 0.989393 | 0.958987 | 0.990991 | 0.949914 | 0.970018 | 0.994121 | 0.996887 | 5 | 29 |
| K2 | lightgbm_regularized_meta | precision_guard_oof | True | 0.969116 | 0.957780 | 0.990975 | 0.948187 | 0.969109 | 0.995530 | 0.997837 | 5 | 30 |
| K2 | logistic_meta_low_c | precision_guard_oof | True | 0.837162 | 0.956574 | 0.990958 | 0.946459 | 0.968198 | 0.993699 | 0.997324 | 5 | 31 |
| K2 | mean_tree_meta | precision_guard_oof | True | 0.900603 | 0.956574 | 0.990958 | 0.946459 | 0.968198 | 0.994998 | 0.997451 | 5 | 31 |
| K2 | lightgbm_meta | precision_guard_oof | True | 0.990010 | 0.954162 | 0.990926 | 0.943005 | 0.966372 | 0.994363 | 0.997095 | 5 | 33 |
| K2 | lightgbm_wide_meta | precision_guard_oof | True | 0.994092 | 0.951749 | 0.990893 | 0.939551 | 0.964539 | 0.994114 | 0.996699 | 5 | 35 |
| K2 | extra_trees_large_meta | precision_guard_oof | True | 0.883125 | 0.938480 | 0.990706 | 0.920553 | 0.954342 | 0.994580 | 0.997287 | 5 | 46 |
| K2 | extra_trees_precise_meta | precision_guard_oof | True | 0.878658 | 0.926417 | 0.990530 | 0.903282 | 0.944896 | 0.993423 | 0.996464 | 5 | 56 |
| K2 | random_forest_large_meta | precision_guard_oof | True | 0.885012 | 0.908323 | 0.990253 | 0.877375 | 0.930403 | 0.992504 | 0.995461 | 5 | 71 |
| Kepler | lightgbm_wide_meta | precision_guard_oof | True | 0.992958 | 0.974291 | 0.990012 | 0.938456 | 0.963545 | 0.997577 | 0.995704 | 26 | 169 |
| Kepler | lightgbm_deeper_meta | precision_guard_oof | True | 0.995355 | 0.972577 | 0.990340 | 0.933358 | 0.961005 | 0.997468 | 0.995420 | 25 | 183 |
| Kepler | lightgbm_regularized_meta | precision_guard_oof | True | 0.983786 | 0.972577 | 0.990340 | 0.933358 | 0.961005 | 0.997314 | 0.995141 | 25 | 183 |
| Kepler | logistic_meta_low_c | precision_guard_oof | True | 0.923638 | 0.970468 | 0.990280 | 0.927531 | 0.957879 | 0.997077 | 0.995186 | 25 | 199 |

## Discovery Candidates

| scope | model | strategy | constraint_met | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALL | mean_tree_meta | best_f2_oof | True | 0.246140 | 0.956268 | 0.918908 | 0.982143 | 0.949474 | 0.993537 | 0.990950 | 398 | 82 |
| ALL | lightgbm_regularized_meta | best_f2_oof | True | 0.108304 | 0.954355 | 0.911818 | 0.986280 | 0.947589 | 0.993788 | 0.991056 | 438 | 63 |
| ALL | lightgbm_deeper_meta | best_f2_oof | True | 0.035937 | 0.954173 | 0.910955 | 0.986934 | 0.947423 | 0.993837 | 0.991065 | 443 | 60 |
| ALL | lightgbm_wide_meta | best_f2_oof | True | 0.024438 | 0.952897 | 0.908726 | 0.986498 | 0.946016 | 0.993690 | 0.990737 | 455 | 62 |
| ALL | auc_weighted_meta | best_f2_oof | True | 0.232969 | 0.951075 | 0.906394 | 0.984756 | 0.943952 | 0.993508 | 0.990935 | 467 | 70 |
| ALL | logistic_meta_low_c | best_f2_oof | True | 0.346466 | 0.950073 | 0.910809 | 0.976263 | 0.942401 | 0.991179 | 0.987716 | 439 | 109 |
| ALL | lightgbm_meta | best_f2_oof | True | 0.138623 | 0.947977 | 0.898355 | 0.987369 | 0.940761 | 0.993444 | 0.990471 | 513 | 58 |
| ALL | extra_trees_precise_meta | best_f2_oof | True | 0.233867 | 0.945973 | 0.894924 | 0.986716 | 0.938581 | 0.992726 | 0.989733 | 532 | 61 |
| ALL | extra_trees_large_meta | best_f2_oof | True | 0.235000 | 0.945882 | 0.895059 | 0.986280 | 0.938458 | 0.992787 | 0.989814 | 531 | 63 |
| ALL | extra_trees_meta | best_f2_oof | True | 0.304463 | 0.942875 | 0.889719 | 0.985627 | 0.935221 | 0.992055 | 0.989042 | 561 | 66 |
| ALL | random_forest_large_meta | best_f2_oof | True | 0.239241 | 0.941691 | 0.886239 | 0.987369 | 0.934075 | 0.992221 | 0.988939 | 582 | 58 |
| ALL | logistic_meta_high_c | best_f2_oof | True | 0.179270 | 0.936862 | 0.878470 | 0.985409 | 0.928872 | 0.990645 | 0.987015 | 626 | 67 |
| ALL | logistic_meta | best_f2_oof | True | 0.164948 | 0.935131 | 0.874084 | 0.987152 | 0.927183 | 0.990888 | 0.987268 | 653 | 59 |
| K2 | extra_trees_meta | best_f2_oof | True | 0.594178 | 0.983112 | 0.978003 | 0.998273 | 0.988034 | 0.995959 | 0.998063 | 13 | 1 |
| K2 | auc_weighted_meta | best_f2_oof | True | 0.388567 | 0.981906 | 0.974747 | 1.000000 | 0.987212 | 0.995634 | 0.997748 | 15 | 0 |
| K2 | logistic_meta | best_f2_oof | True | 0.192534 | 0.977081 | 0.974576 | 0.993092 | 0.983747 | 0.993347 | 0.997144 | 15 | 4 |
| K2 | extra_trees_large_meta | best_f2_oof | True | 0.444375 | 0.975875 | 0.968174 | 0.998273 | 0.982993 | 0.994580 | 0.997287 | 19 | 1 |
| K2 | lightgbm_regularized_meta | best_f2_oof | True | 0.217652 | 0.975875 | 0.969748 | 0.996546 | 0.982964 | 0.995530 | 0.997837 | 18 | 2 |
| K2 | logistic_meta_high_c | best_f2_oof | True | 0.099335 | 0.975875 | 0.972927 | 0.993092 | 0.982906 | 0.992428 | 0.996802 | 16 | 4 |
| K2 | extra_trees_precise_meta | best_f2_oof | True | 0.274045 | 0.973462 | 0.964942 | 0.998273 | 0.981324 | 0.993423 | 0.996464 | 21 | 1 |
| K2 | random_forest_large_meta | best_f2_oof | True | 0.443987 | 0.971049 | 0.960199 | 1.000000 | 0.979695 | 0.992504 | 0.995461 | 24 | 0 |
| K2 | mean_tree_meta | best_f2_oof | True | 0.254184 | 0.971049 | 0.960199 | 1.000000 | 0.979695 | 0.994998 | 0.997451 | 24 | 0 |
| K2 | lightgbm_meta | best_f2_oof | True | 0.025103 | 0.971049 | 0.961730 | 0.998273 | 0.979661 | 0.994363 | 0.997095 | 23 | 1 |
| K2 | logistic_meta_low_c | best_f2_oof | True | 0.098183 | 0.971049 | 0.964824 | 0.994819 | 0.979592 | 0.993699 | 0.997324 | 21 | 3 |
| K2 | lightgbm_deeper_meta | best_f2_oof | True | 0.018474 | 0.969843 | 0.960133 | 0.998273 | 0.978831 | 0.994121 | 0.996887 | 24 | 1 |
| K2 | lightgbm_wide_meta | best_f2_oof | True | 0.005306 | 0.968637 | 0.957025 | 1.000000 | 0.978041 | 0.994114 | 0.996699 | 26 | 0 |
| Kepler | auc_weighted_meta | best_f2_oof | True | 0.279396 | 0.982070 | 0.962438 | 0.989075 | 0.975575 | 0.997671 | 0.996170 | 106 | 30 |
| Kepler | extra_trees_large_meta | best_f2_oof | True | 0.323125 | 0.982070 | 0.962766 | 0.988711 | 0.975566 | 0.997422 | 0.995204 | 105 | 31 |
| Kepler | lightgbm_regularized_meta | best_f2_oof | True | 0.142031 | 0.982070 | 0.964083 | 0.987254 | 0.975531 | 0.997314 | 0.995141 | 101 | 35 |
| Kepler | logistic_meta | best_f2_oof | True | 0.440023 | 0.981015 | 0.963980 | 0.984341 | 0.974054 | 0.996914 | 0.994940 | 101 | 43 |
