# Mission-Specific Meta Model Results

Separate OOF meta-models were trained for `ALL`, `Kepler`, `K2`, and `TESS`.

## Dataset Split

| scope | path | rows | positives | negatives | positive_rate |
| --- | --- | --- | --- | --- | --- |
| ALL | <project>/case_studies/case_17_mission_specific_meta/results/datasets/meta_dataset_ALL.csv | 10976 | 4592 | 6384 | 0.418367 |
| Kepler | <project>/case_studies/case_17_mission_specific_meta/results/datasets/meta_dataset_Kepler.csv | 7585 | 2746 | 4839 | 0.362030 |
| K2 | <project>/case_studies/case_17_mission_specific_meta/results/datasets/meta_dataset_K2.csv | 829 | 579 | 250 | 0.698432 |
| TESS | <project>/case_studies/case_17_mission_specific_meta/results/datasets/meta_dataset_TESS.csv | 2562 | 1267 | 1295 | 0.494536 |

## Applied Overrides

```json
[
  {
    "label": "agent9_baseline_signal",
    "path": "<project>/case_studies/case_16_exominer_reproduction/results/agent9_cuda/agent9_baseline_signal/agent9_oof_predictions.csv",
    "applied": true,
    "rows": 10971,
    "updated_columns": [],
    "added_columns": [
      "agent_9_transit_diagnostic_oof_probability"
    ]
  },
  {
    "label": "agent10_timeseries",
    "path": "<project>/case_studies/case_16_exominer_reproduction/results/fast2/agent10_timeseries/oof_predictions.csv",
    "applied": true,
    "rows": 10976,
    "updated_columns": [],
    "added_columns": [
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
    ]
  }
]
```

## Best Rows Per Scope

| scope | selection | model | strategy | constraint_met | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALL | validation_precision_guard | lightgbm_meta | precision_guard_oof | True | 0.971541 | 0.865343 | 0.990239 | 0.684887 | 0.809732 | 0.985518 | 0.980316 | 31 | 1447 |
| ALL | discovery_f2 | lightgbm_meta | best_f2_oof | True | 0.162437 | 0.920190 | 0.853366 | 0.977134 | 0.911066 | 0.985518 | 0.980316 | 771 | 105 |
| Kepler | validation_precision_guard | lightgbm_meta | precision_guard_oof | True | 0.989609 | 0.876994 | 0.990265 | 0.666788 | 0.796953 | 0.988096 | 0.979519 | 18 | 915 |
| Kepler | discovery_f2 | lightgbm_meta | best_f2_oof | True | 0.199896 | 0.942386 | 0.881149 | 0.971959 | 0.924329 | 0.988096 | 0.979519 | 360 | 77 |
| K2 | validation_precision_guard | extra_trees_meta | precision_guard_oof | True | 0.599095 | 0.992762 | 0.991424 | 0.998273 | 0.994836 | 0.998238 | 0.999107 | 5 | 1 |
| K2 | discovery_f2 | extra_trees_meta | best_f2_oof | True | 0.599095 | 0.992762 | 0.991424 | 0.998273 | 0.994836 | 0.998238 | 0.999107 | 5 | 1 |
| TESS | validation_precision_guard | lightgbm_meta | precision_guard_oof | True | 0.996803 | 0.737705 | 0.990115 | 0.474349 | 0.641409 | 0.966444 | 0.966536 | 6 | 666 |
| TESS | discovery_f2 | mean_tree_meta | best_f2_oof | True | 0.279793 | 0.881733 | 0.830137 | 0.956590 | 0.888889 | 0.964185 | 0.963871 | 248 | 55 |

## Routed Combined Results

| selection | threshold_policy | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| router_validation_precision_guard | mission_specific | 0.853225 | 0.990457 | 0.655488 | 0.788887 | 0.984874 | 0.978809 | 0.046095 | 6355 | 29 | 1582 | 3010 |
| router_discovery_f2 | mission_specific | 0.932034 | 0.879140 | 0.971037 | 0.922806 | 0.983285 | 0.975945 | 0.045582 | 5771 | 613 | 133 | 4459 |

## Validation Candidates

| scope | model | strategy | constraint_met | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALL | lightgbm_meta | precision_guard_oof | True | 0.971541 | 0.865343 | 0.990239 | 0.684887 | 0.809732 | 0.985518 | 0.980316 | 31 | 1447 |
| ALL | auc_weighted_meta | precision_guard_oof | True | 0.938129 | 0.841563 | 0.990038 | 0.627613 | 0.768226 | 0.983974 | 0.977994 | 29 | 1710 |
| ALL | mean_tree_meta | precision_guard_oof | True | 0.936259 | 0.837281 | 0.990217 | 0.617160 | 0.760397 | 0.984535 | 0.978773 | 28 | 1758 |
| ALL | extra_trees_meta | precision_guard_oof | True | 0.912959 | 0.816964 | 0.990133 | 0.568162 | 0.722015 | 0.980829 | 0.973693 | 26 | 1983 |
| ALL | logistic_meta | precision_guard_oof | True | 0.970763 | 0.809767 | 0.990211 | 0.550740 | 0.707809 | 0.978905 | 0.970601 | 25 | 2063 |
| K2 | extra_trees_meta | precision_guard_oof | True | 0.599095 | 0.992762 | 0.991424 | 0.998273 | 0.994836 | 0.998238 | 0.999107 | 5 | 1 |
| K2 | mean_tree_meta | precision_guard_oof | True | 0.798177 | 0.983112 | 0.991304 | 0.984456 | 0.987868 | 0.997914 | 0.998967 | 5 | 9 |
| K2 | auc_weighted_meta | precision_guard_oof | True | 0.679343 | 0.978287 | 0.991243 | 0.977547 | 0.984348 | 0.997561 | 0.998792 | 5 | 13 |
| K2 | lightgbm_meta | precision_guard_oof | True | 0.962616 | 0.972256 | 0.991166 | 0.968912 | 0.979913 | 0.997803 | 0.998983 | 5 | 18 |
| K2 | logistic_meta | precision_guard_oof | True | 0.724207 | 0.968637 | 0.991119 | 0.963731 | 0.977233 | 0.995337 | 0.997712 | 5 | 21 |
| Kepler | lightgbm_meta | precision_guard_oof | True | 0.989609 | 0.876994 | 0.990265 | 0.666788 | 0.796953 | 0.988096 | 0.979519 | 18 | 915 |
| Kepler | mean_tree_meta | precision_guard_oof | True | 0.950246 | 0.857614 | 0.990000 | 0.612891 | 0.757085 | 0.987206 | 0.977983 | 17 | 1063 |
| Kepler | auc_weighted_meta | precision_guard_oof | True | 0.959434 | 0.855109 | 0.990471 | 0.605608 | 0.751638 | 0.987276 | 0.977939 | 16 | 1083 |
| Kepler | extra_trees_meta | precision_guard_oof | True | 0.933771 | 0.835465 | 0.990183 | 0.550983 | 0.708002 | 0.984371 | 0.973327 | 15 | 1233 |
| Kepler | logistic_meta | precision_guard_oof | True | 0.983187 | 0.834410 | 0.990132 | 0.548070 | 0.705579 | 0.984479 | 0.970334 | 15 | 1241 |
| TESS | lightgbm_meta | precision_guard_oof | True | 0.996803 | 0.737705 | 0.990115 | 0.474349 | 0.641409 | 0.966444 | 0.966536 | 6 | 666 |
| TESS | auc_weighted_meta | precision_guard_oof | True | 0.941898 | 0.719750 | 0.991055 | 0.437253 | 0.606791 | 0.964657 | 0.963509 | 5 | 713 |
| TESS | mean_tree_meta | precision_guard_oof | True | 0.938182 | 0.713115 | 0.990775 | 0.423836 | 0.593698 | 0.964185 | 0.963871 | 5 | 730 |
| TESS | extra_trees_meta | precision_guard_oof | True | 0.917476 | 0.647541 | 0.991892 | 0.289661 | 0.448381 | 0.955392 | 0.954546 | 3 | 900 |
| TESS | logistic_meta | precision_guard_oof | False | 0.507880 | 0.894223 | 0.884853 | 0.903710 | 0.894182 | 0.955407 | 0.940827 | 149 | 122 |

## Discovery Candidates

| scope | model | strategy | constraint_met | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALL | lightgbm_meta | best_f2_oof | True | 0.162437 | 0.920190 | 0.853366 | 0.977134 | 0.911066 | 0.985518 | 0.980316 | 771 | 105 |
| ALL | mean_tree_meta | best_f2_oof | True | 0.221709 | 0.910805 | 0.834971 | 0.980618 | 0.901953 | 0.984535 | 0.978773 | 890 | 89 |
| ALL | auc_weighted_meta | best_f2_oof | True | 0.232970 | 0.909348 | 0.833735 | 0.978441 | 0.900311 | 0.983974 | 0.977994 | 896 | 99 |
| ALL | extra_trees_meta | best_f2_oof | True | 0.340250 | 0.909894 | 0.839585 | 0.969948 | 0.900071 | 0.980829 | 0.973693 | 851 | 138 |
| ALL | logistic_meta | best_f2_oof | True | 0.214096 | 0.898324 | 0.817966 | 0.973650 | 0.889044 | 0.978905 | 0.970601 | 995 | 121 |
| K2 | extra_trees_meta | best_f2_oof | True | 0.599095 | 0.992762 | 0.991424 | 0.998273 | 0.994836 | 0.998238 | 0.999107 | 5 | 1 |
| K2 | mean_tree_meta | best_f2_oof | True | 0.346501 | 0.984318 | 0.978041 | 1.000000 | 0.988898 | 0.997914 | 0.998967 | 13 | 0 |
| K2 | lightgbm_meta | best_f2_oof | True | 0.093907 | 0.983112 | 0.976391 | 1.000000 | 0.988055 | 0.997803 | 0.998983 | 14 | 0 |
| K2 | auc_weighted_meta | best_f2_oof | True | 0.273426 | 0.983112 | 0.976391 | 1.000000 | 0.988055 | 0.997561 | 0.998792 | 14 | 0 |
| K2 | logistic_meta | best_f2_oof | True | 0.000877 | 0.957780 | 0.942997 | 1.000000 | 0.970662 | 0.995337 | 0.997712 | 35 | 0 |
| Kepler | lightgbm_meta | best_f2_oof | True | 0.199896 | 0.942386 | 0.881149 | 0.971959 | 0.924329 | 0.988096 | 0.979519 | 360 | 77 |
| Kepler | mean_tree_meta | best_f2_oof | True | 0.278421 | 0.936717 | 0.867142 | 0.974508 | 0.917695 | 0.987206 | 0.977983 | 410 | 70 |
| Kepler | auc_weighted_meta | best_f2_oof | True | 0.259241 | 0.931707 | 0.854100 | 0.978514 | 0.912084 | 0.987276 | 0.977939 | 459 | 59 |
| Kepler | logistic_meta | best_f2_oof | True | 0.263089 | 0.924324 | 0.842587 | 0.972688 | 0.902975 | 0.984479 | 0.970334 | 499 | 75 |
| Kepler | extra_trees_meta | best_f2_oof | True | 0.330239 | 0.921951 | 0.838679 | 0.971231 | 0.900101 | 0.984371 | 0.973327 | 513 | 79 |
| TESS | mean_tree_meta | best_f2_oof | True | 0.279793 | 0.881733 | 0.830137 | 0.956590 | 0.888889 | 0.964185 | 0.963871 | 248 | 55 |
| TESS | lightgbm_meta | best_f2_oof | True | 0.046614 | 0.857923 | 0.786303 | 0.978690 | 0.872011 | 0.966444 | 0.966536 | 337 | 27 |
| TESS | auc_weighted_meta | best_f2_oof | True | 0.191166 | 0.853630 | 0.781922 | 0.976322 | 0.868375 | 0.964657 | 0.963509 | 345 | 30 |
| TESS | logistic_meta | best_f2_oof | True | 0.133722 | 0.839188 | 0.762754 | 0.979479 | 0.857636 | 0.955407 | 0.940827 | 386 | 26 |
| TESS | extra_trees_meta | best_f2_oof | True | 0.300162 | 0.839578 | 0.767166 | 0.970008 | 0.856745 | 0.955392 | 0.954546 | 373 | 38 |
