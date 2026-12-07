# Pipeline 2 Meta-Model Summary

This report is based on OOF specialist-agent predictions and group-aware validation.

Excluded agents: `none`
Recommended model: `lightgbm_meta`
Recommended threshold: `0.983791`
Selection objective: `exominer_precision_guard`
Recall floor: `0.969000`
Precision floor: `0.990000`

## Features

- `agent_1_orbital_periodicity_oof_probability`
- `agent_2_transit_photometry_oof_probability`
- `agent_3_host_star_oof_probability`
- `agent_4_planet_plausibility_oof_probability`
- `agent_5_contamination_oof_probability`
- `agent_6_multi_system_oof_probability`
- `agent_7_signal_quality_oof_probability`
- `agent_8_false_positive_oof_probability`
- `period`
- `period_error`
- `duration`
- `depth`
- `planet_radius`
- `equilibrium_temp`
- `insolation_flux`
- `semi_major_axis`
- `impact_parameter`
- `rp_rs_ratio`
- `a_rs_ratio`
- `eccentricity`
- `star_temp`
- `star_logg`
- `star_radius`
- `star_mass`
- `star_metallicity`
- `star_density`
- `j_magnitude`
- `h_magnitude`
- `k_magnitude`
- `g_magnitude`
- `r_magnitude`
- `snr`
- `distance`
- `ttv_flag`
- `num_planets_in_system`
- `g_minus_r`
- `j_minus_h`
- `h_minus_k`
- `impact_parameter_available`
- `eccentricity_available`
- `star_mass_available`
- `star_metallicity_available`
- `ttv_flag_available`
- `snr_available`
- `semi_major_axis_available`
- `rp_rs_ratio_available`
- `a_rs_ratio_available`
- `star_density_available`
- `log_period`
- `log_depth`
- `log_snr`
- `transit_duty_cycle`
- `log_transit_duty_cycle`
- `depth_rprs_residual_abs`
- `radius_rprs_residual_abs`
- `impact_grazing_risk`
- `impact_plausibility_margin`
- `a_rs_plausibility_margin`
- `stellar_density_duration_residual_abs`
- `insolation_temp_residual_abs`
- `planet_density_log`
- `planet_density_plausible`
- `g_minus_k`
- `r_minus_k`
- `j_minus_k`
- `optical_ir_color_span`
- `color_curvature_gr_jh`
- `mean_optical_mag`
- `mean_ir_mag`
- `optical_ir_excess`
- `log_distance`
- `abs_g_proxy`
- `abs_k_proxy`
- `faint_distance_risk`
- `log_period_error`
- `relative_period_error_log`
- `period_precision_score`
- `snr_duration_ratio_log`
- `snr_period_error_ratio_log`
- `snr_duty_cycle_ratio_log`
- `depth_snr_interaction_log`
- `sys_sibling_count`
- `sys_is_multi`
- `sys_max_snr`
- `sys_min_radius`
- `sys_period_ratio_min`
- `sys_period_ratio_max`
- `sys_depth_std`
- `sys_radius_range`
- `sys_mean_depth`
- `sys_mean_duration`
- `sys_log_sibling_count`
- `sys_period_ratio_min_log`
- `sys_period_ratio_max_log`
- `sys_snr_to_max`
- `sys_depth_to_mean`
- `sys_duration_to_mean`
- `sys_radius_to_min`
- `sys_period_rank_pct`
- `agent_6_multi_system_count_evidence`
- `agent_6_multi_system_ttv_evidence`
- `agent_6_multi_system_singleton_risk`
- `agent_6_multi_system_oof_centered_evidence`
- `agent_6_multi_system_oof_uncertainty`
- `agent_6_multi_system_oof_gated_evidence`
- `agent_6_multi_system_singleton_oof_veto_risk`
- `agent_8_false_positive_oof_risk`
- `agent_8_false_positive_oof_confidence`
- `agent_8_false_positive_oof_gated_evidence`
- `agent_8_false_positive_oof_veto_risk`

## Metrics

| elapsed_seconds | strategy | split_strategy | model | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 33.0920 | default_0_5 | GroupKFold | logistic_meta | 0.5000 | 0.9160 | 0.8751 | 0.9323 | 0.9028 | 0.9748 | 0.9656 | 0.0615 | 5773 | 611 | 311 | 4281 |
| 33.0920 | best_f1_oof | GroupKFold | logistic_meta | 0.5246 | 0.9172 | 0.8807 | 0.9277 | 0.9036 | 0.9748 | 0.9656 | 0.0615 | 5807 | 577 | 332 | 4260 |
| 33.0920 | best_f2_oof | GroupKFold | logistic_meta | 0.2653 | 0.8949 | 0.8160 | 0.9667 | 0.8850 | 0.9748 | 0.9656 | 0.0615 | 5383 | 1001 | 153 | 4439 |
| 33.0920 | recall_guard_oof | GroupKFold | logistic_meta | 0.2340 | 0.8891 | 0.8054 | 0.9691 | 0.8797 | 0.9748 | 0.9656 | 0.0615 | 5309 | 1075 | 142 | 4450 |
| 33.0920 | precision_guard_oof | GroupKFold | logistic_meta | 0.9766 | 0.7747 | 0.9903 | 0.4660 | 0.6338 | 0.9748 | 0.9656 | 0.0615 | 6363 | 21 | 2452 | 2140 |
| 33.0920 | default_0_5 | GroupKFold | lightgbm_meta | 0.5000 | 0.9280 | 0.9000 | 0.9314 | 0.9155 | 0.9806 | 0.9727 | 0.0524 | 5909 | 475 | 315 | 4277 |
| 33.0920 | best_f1_oof | GroupKFold | lightgbm_meta | 0.5298 | 0.9306 | 0.9074 | 0.9288 | 0.9180 | 0.9806 | 0.9727 | 0.0524 | 5949 | 435 | 327 | 4265 |
| 33.0920 | best_f2_oof | GroupKFold | lightgbm_meta | 0.2258 | 0.9148 | 0.8481 | 0.9702 | 0.9050 | 0.9806 | 0.9727 | 0.0524 | 5586 | 798 | 137 | 4455 |
| 33.0920 | recall_guard_oof | GroupKFold | lightgbm_meta | 0.2317 | 0.9150 | 0.8491 | 0.9691 | 0.9051 | 0.9806 | 0.9727 | 0.0524 | 5593 | 791 | 142 | 4450 |
| 33.0920 | precision_guard_oof | GroupKFold | lightgbm_meta | 0.9838 | 0.8014 | 0.9902 | 0.5305 | 0.6909 | 0.9806 | 0.9727 | 0.0524 | 6360 | 24 | 2156 | 2436 |
| 33.0920 | default_0_5 | GroupKFold | extra_trees_meta | 0.5000 | 0.9213 | 0.8835 | 0.9351 | 0.9086 | 0.9773 | 0.9681 | 0.0605 | 5818 | 566 | 298 | 4294 |
| 33.0920 | best_f1_oof | GroupKFold | extra_trees_meta | 0.4986 | 0.9216 | 0.8836 | 0.9360 | 0.9091 | 0.9773 | 0.9681 | 0.0605 | 5818 | 566 | 294 | 4298 |
| 33.0920 | best_f2_oof | GroupKFold | extra_trees_meta | 0.3488 | 0.9013 | 0.8235 | 0.9726 | 0.8919 | 0.9773 | 0.9681 | 0.0605 | 5427 | 957 | 126 | 4466 |
| 33.0920 | recall_guard_oof | GroupKFold | extra_trees_meta | 0.3679 | 0.9040 | 0.8299 | 0.9691 | 0.8941 | 0.9773 | 0.9681 | 0.0605 | 5472 | 912 | 142 | 4450 |
| 33.0920 | precision_guard_oof | GroupKFold | extra_trees_meta | 0.9290 | 0.7796 | 0.9901 | 0.4780 | 0.6447 | 0.9773 | 0.9681 | 0.0605 | 6362 | 22 | 2397 | 2195 |
| 33.0920 | default_0_5 | Tree OOF average | mean_tree_meta | 0.5000 | 0.9284 | 0.8978 | 0.9353 | 0.9162 | 0.9803 | 0.9722 | 0.0533 | 5895 | 489 | 297 | 4295 |
| 33.0920 | best_f1_oof | Tree OOF average | mean_tree_meta | 0.5038 | 0.9288 | 0.8989 | 0.9351 | 0.9166 | 0.9803 | 0.9722 | 0.0533 | 5901 | 483 | 298 | 4294 |
| 33.0920 | best_f2_oof | Tree OOF average | mean_tree_meta | 0.2939 | 0.9109 | 0.8386 | 0.9745 | 0.9015 | 0.9803 | 0.9722 | 0.0533 | 5523 | 861 | 117 | 4475 |
| 33.0920 | recall_guard_oof | Tree OOF average | mean_tree_meta | 0.3215 | 0.9150 | 0.8491 | 0.9691 | 0.9051 | 0.9803 | 0.9722 | 0.0533 | 5593 | 791 | 142 | 4450 |
| 33.0920 | precision_guard_oof | Tree OOF average | mean_tree_meta | 0.9470 | 0.7963 | 0.9900 | 0.5183 | 0.6804 | 0.9803 | 0.9722 | 0.0533 | 6360 | 24 | 2212 | 2380 |
| 33.0920 | default_0_5 | OOF AUC weighted blend | auc_weighted_meta | 0.5000 | 0.9264 | 0.8937 | 0.9353 | 0.9140 | 0.9795 | 0.9713 | 0.0547 | 5873 | 511 | 297 | 4295 |
| 33.0920 | best_f1_oof | OOF AUC weighted blend | auc_weighted_meta | 0.5067 | 0.9267 | 0.8952 | 0.9342 | 0.9143 | 0.9795 | 0.9713 | 0.0547 | 5882 | 502 | 302 | 4290 |
| 33.0920 | best_f2_oof | OOF AUC weighted blend | auc_weighted_meta | 0.2799 | 0.9071 | 0.8321 | 0.9745 | 0.8977 | 0.9795 | 0.9713 | 0.0547 | 5481 | 903 | 117 | 4475 |
| 33.0920 | recall_guard_oof | OOF AUC weighted blend | auc_weighted_meta | 0.3218 | 0.9123 | 0.8442 | 0.9691 | 0.9024 | 0.9795 | 0.9713 | 0.0547 | 5563 | 821 | 142 | 4450 |
| 33.0920 | precision_guard_oof | OOF AUC weighted blend | auc_weighted_meta | 0.9539 | 0.7940 | 0.9903 | 0.5126 | 0.6756 | 0.9795 | 0.9713 | 0.0547 | 6361 | 23 | 2238 | 2354 |
| 33.0920 | default_0_5 | OOF rank average | rank_mean_meta | 0.5000 | 0.8991 | 0.8184 | 0.9754 | 0.8900 | 0.9795 | 0.9715 | 0.0989 | 5390 | 994 | 113 | 4479 |
| 33.0920 | best_f1_oof | OOF rank average | rank_mean_meta | 0.5660 | 0.9257 | 0.8962 | 0.9303 | 0.9129 | 0.9795 | 0.9715 | 0.0989 | 5889 | 495 | 320 | 4272 |
| 33.0920 | best_f2_oof | OOF rank average | rank_mean_meta | 0.5133 | 0.9090 | 0.8361 | 0.9732 | 0.8995 | 0.9795 | 0.9715 | 0.0989 | 5508 | 876 | 123 | 4469 |
| 33.0920 | recall_guard_oof | OOF rank average | rank_mean_meta | 0.5186 | 0.9113 | 0.8425 | 0.9691 | 0.9014 | 0.9795 | 0.9715 | 0.0989 | 5552 | 832 | 142 | 4450 |
| 33.0920 | precision_guard_oof | OOF rank average | rank_mean_meta | 0.7878 | 0.7900 | 0.9901 | 0.5030 | 0.6671 | 0.9795 | 0.9715 | 0.0989 | 6361 | 23 | 2282 | 2310 |
| 33.0920 | default_0_5 | GroupKFold | stacked_meta_blend | 0.5000 | 0.9290 | 0.8994 | 0.9349 | 0.9168 | 0.9807 | 0.9729 | 0.0525 | 5904 | 480 | 299 | 4293 |
| 33.0920 | best_f1_oof | GroupKFold | stacked_meta_blend | 0.5791 | 0.9304 | 0.9123 | 0.9223 | 0.9173 | 0.9807 | 0.9729 | 0.0525 | 5977 | 407 | 357 | 4235 |
| 33.0920 | best_f2_oof | GroupKFold | stacked_meta_blend | 0.2105 | 0.9099 | 0.8364 | 0.9754 | 0.9006 | 0.9807 | 0.9729 | 0.0525 | 5508 | 876 | 113 | 4479 |
| 33.0920 | recall_guard_oof | GroupKFold | stacked_meta_blend | 0.2621 | 0.9162 | 0.8512 | 0.9691 | 0.9063 | 0.9807 | 0.9729 | 0.0525 | 5606 | 778 | 142 | 4450 |
| 33.0920 | precision_guard_oof | GroupKFold | stacked_meta_blend | 0.9770 | 0.7919 | 0.9902 | 0.5076 | 0.6712 | 0.9807 | 0.9729 | 0.0525 | 6361 | 23 | 2261 | 2331 |
