# Research Results Best Numeric Archive

## Run Config


## Global Best Result Index

| case | item | model | accuracy | precision | recall | f1 | roc_auc | avg_precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| case_17_comprehensive | Kepler:discovery_f2 | auc_weighted_meta | 0.982070 | 0.962438 | 0.989075 | 0.975575 | 0.997671 | 0.996170 |
| case_17_comprehensive | Kepler:validation_precision_guard | lightgbm_wide_meta | 0.974291 | 0.990012 | 0.938456 | 0.963545 | 0.997577 | 0.995704 |
| case_17_comprehensive | K2:discovery_f2 | extra_trees_meta | 0.983112 | 0.978003 | 0.998273 | 0.988034 | 0.995959 | 0.998063 |
| case_17_comprehensive | K2:validation_precision_guard | auc_weighted_meta | 0.968637 | 0.991119 | 0.963731 | 0.977233 | 0.995634 | 0.997748 |
| case_17_comprehensive | ROUTED_ALL:router_discovery_f2 | mission_router | 0.960095 | 0.927718 | 0.981054 | 0.953641 | 0.993849 | 0.991316 |
| case_17_comprehensive | ALL:validation_precision_guard | lightgbm_deeper_meta | 0.919278 | 0.990212 | 0.815113 | 0.894171 | 0.993837 | 0.991065 |
| case_17_comprehensive | ALL:discovery_f2 | mean_tree_meta | 0.956268 | 0.918908 | 0.982143 | 0.949474 | 0.993537 | 0.990950 |
| case_17_comprehensive | ROUTED_ALL:router_validation_precision_guard | mission_router | 0.922103 | 0.990291 | 0.821864 | 0.898251 | 0.992975 | 0.989555 |
| case_03 | lightgbm_meta | lightgbm_meta | 0.918987 | 0.855263 | 0.948276 | 0.899371 | 0.977302 | 0.957116 |
| case_03 | logistic_meta | logistic_meta | 0.910886 | 0.838407 | 0.949602 | 0.890547 | 0.973653 | 0.949640 |
| case_17_comprehensive | TESS:validation_precision_guard | lightgbm_meta | 0.752537 | 0.990698 | 0.504341 | 0.668410 | 0.966287 | 0.965545 |
| case_17_comprehensive | TESS:discovery_f2 | auc_weighted_meta | 0.887588 | 0.839224 | 0.955801 | 0.893727 | 0.965470 | 0.964210 |
| case_03 | mean_probability | mean_probability | 0.885570 | 0.808411 | 0.917772 | 0.859627 | 0.956729 | 0.925434 |
| case_01 | agent_4_planet_plausibility | catboost | 0.812658 | 0.703390 | 0.880637 | 0.782097 | 0.895261 | 0.792735 |
| case_01 | agent_2_transit_photometry | catboost | 0.769620 | 0.642789 | 0.892573 | 0.747363 | 0.887177 | 0.794009 |
| case_04 | agent_2_transit_photometry | mlp | 0.780164 | 0.669388 | 0.860892 | 0.753157 | 0.881824 | 0.808153 |
| case_04 | agent_2_transit_photometry | mlp | 0.749489 | 0.618261 | 0.933071 | 0.743724 | 0.881824 | 0.808153 |
| case_02 | agent_4_planet_plausibility | default_0_5 | 0.811139 | 0.712375 | 0.847480 | 0.774076 | 0.880293 | 0.766240 |
| case_04 | agent_4_planet_plausibility | tabular_1d_cnn | 0.797468 | 0.693654 | 0.840849 | 0.760192 | 0.879633 | 0.789755 |
| case_04 | agent_4_planet_plausibility | tabular_1d_cnn | 0.801013 | 0.716687 | 0.791777 | 0.752363 | 0.879633 | 0.789755 |
| case_04 | agent_1_orbital_periodicity | mlp | 0.783601 | 0.653039 | 0.851585 | 0.739212 | 0.876591 | 0.773036 |
| case_01 | agent_1_orbital_periodicity | catboost | 0.786835 | 0.671827 | 0.863395 | 0.755659 | 0.874987 | 0.767426 |
| case_02 | agent_2_transit_photometry | best_f1_validation | 0.756456 | 0.618593 | 0.944297 | 0.747507 | 0.871051 | 0.771308 |
| case_02 | agent_1_orbital_periodicity | youden_validation | 0.784810 | 0.674814 | 0.842175 | 0.749263 | 0.864486 | 0.752109 |
| case_01 | agent_3_host_star | catboost | 0.759494 | 0.652793 | 0.790451 | 0.715057 | 0.838077 | 0.754264 |
| case_02 | agent_3_host_star | best_f1_validation | 0.710380 | 0.586011 | 0.822281 | 0.684327 | 0.816209 | 0.721319 |
| case_01 | agent_8_false_positive | logistic_regression | 0.715949 | 0.573496 | 0.998674 | 0.728592 | 0.808937 | 0.619435 |
| case_02 | agent_8_false_positive | default_0_5 | 0.715949 | 0.573496 | 0.998674 | 0.728592 | 0.808937 | 0.619435 |
| case_01 | agent_7_signal_quality | catboost | 0.715949 | 0.593057 | 0.815650 | 0.686767 | 0.802279 | 0.662217 |
| case_02 | agent_7_signal_quality | high_recall_validation | 0.655696 | 0.528638 | 0.905836 | 0.667644 | 0.775604 | 0.630306 |
| case_02 | agent_6_multi_system | best_f1_validation | 0.381772 | 0.381772 | 1.000000 | 0.552583 | 0.680867 | 0.595024 |
| case_01 | agent_6_multi_system | random_forest | 0.738228 | 0.811024 | 0.409814 | 0.544493 | 0.680563 | 0.592039 |
| case_01 | agent_5_contamination | xgboost | 0.647089 | 0.587156 | 0.254642 | 0.355227 | 0.656356 | 0.548452 |
| case_02 | agent_5_contamination | high_recall_validation | 0.505823 | 0.430101 | 0.905836 | 0.583262 | 0.634505 | 0.515361 |

| python | cpu_count | cpu_model | memory | cuda_nvidia_smi |
| --- | --- | --- | --- | --- |
| 3.12.12 | 28 | Intel(R) Core(TM) i7-14700HX | 15Gi | unavailable |


## Final Comprehensive Selected Results

| scope | selection | model | strategy | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALL | validation_precision_guard | lightgbm_deeper_meta | precision_guard_oof | 0.9977803039124852 | 0.919278 | 0.990212 | 0.815113 | 0.894171 | 0.993837 | 0.991065 | 37 | 849 |
| ALL | discovery_f2 | mean_tree_meta | best_f2_oof | 0.2461399319035758 | 0.956268 | 0.918908 | 0.982143 | 0.949474 | 0.993537 | 0.990950 | 398 | 82 |
| Kepler | validation_precision_guard | lightgbm_wide_meta | precision_guard_oof | 0.992957636311811 | 0.974291 | 0.990012 | 0.938456 | 0.963545 | 0.997577 | 0.995704 | 26 | 169 |
| Kepler | discovery_f2 | auc_weighted_meta | best_f2_oof | 0.2793962026268664 | 0.982070 | 0.962438 | 0.989075 | 0.975575 | 0.997671 | 0.996170 | 106 | 30 |
| K2 | validation_precision_guard | auc_weighted_meta | precision_guard_oof | 0.843978734460771 | 0.968637 | 0.991119 | 0.963731 | 0.977233 | 0.995634 | 0.997748 | 5 | 21 |
| K2 | discovery_f2 | extra_trees_meta | best_f2_oof | 0.5941775053513649 | 0.983112 | 0.978003 | 0.998273 | 0.988034 | 0.995959 | 0.998063 | 13 | 1 |
| TESS | validation_precision_guard | lightgbm_meta | precision_guard_oof | 0.9898322873284118 | 0.752537 | 0.990698 | 0.504341 | 0.668410 | 0.966287 | 0.965545 | 6 | 628 |
| TESS | discovery_f2 | auc_weighted_meta | best_f2_oof | 0.2651262882511463 | 0.887588 | 0.839224 | 0.955801 | 0.893727 | 0.965470 | 0.964210 | 232 | 56 |
| ROUTED_ALL | router_validation_precision_guard | mission_router | router_validation_precision_guard | mission_specific | 0.922103 | 0.990291 | 0.821864 | 0.898251 | 0.992975 | 0.989555 | 37 | 818 |
| ROUTED_ALL | router_discovery_f2 | mission_router | router_discovery_f2 | mission_specific | 0.960095 | 0.927718 | 0.981054 | 0.953641 | 0.993849 | 0.991316 | 351 | 87 |


## Case 01 Best Tabular Model Per Agent

| agent | agent_display | model | split | n_train | n_test | n_features | train_eval_seconds | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agent_4_planet_plausibility | Planet Plausibility | catboost | group | 7834 | 1975 | 3 | 1.173000 | 0.812658 | 0.703390 | 0.880637 | 0.782097 | 0.895261 | 0.792735 | 0.129577 | 941 | 280 | 90 | 664 |
| agent_2_transit_photometry | Transit Photometry | catboost | group | 7834 | 1975 | 7 | 1.157000 | 0.769620 | 0.642789 | 0.892573 | 0.747363 | 0.887177 | 0.794009 | 0.137640 | 847 | 374 | 81 | 673 |
| agent_1_orbital_periodicity | Orbital Periodicity | catboost | group | 7834 | 1975 | 6 | 1.268000 | 0.786835 | 0.671827 | 0.863395 | 0.755659 | 0.874987 | 0.767426 | 0.145869 | 903 | 318 | 103 | 651 |
| agent_3_host_star | Host Star | catboost | group | 7834 | 1975 | 9 | 1.235000 | 0.759494 | 0.652793 | 0.790451 | 0.715057 | 0.838077 | 0.754264 | 0.164653 | 904 | 317 | 158 | 596 |
| agent_8_false_positive | False-Positive Control | logistic_regression | group | 7834 | 1975 | 5 | 0.028000 | 0.715949 | 0.573496 | 0.998674 | 0.728592 | 0.808937 | 0.619435 | 0.169132 | 661 | 560 | 1 | 753 |
| agent_7_signal_quality | Signal Quality | catboost | group | 7834 | 1975 | 3 | 1.126000 | 0.715949 | 0.593057 | 0.815650 | 0.686767 | 0.802279 | 0.662217 | 0.183006 | 799 | 422 | 139 | 615 |
| agent_6_multi_system | Multi-System | random_forest | group | 7834 | 1975 | 3 | 1.128000 | 0.738228 | 0.811024 | 0.409814 | 0.544493 | 0.680563 | 0.592039 | 0.202675 | 1149 | 72 | 445 | 309 |
| agent_5_contamination | Contamination | xgboost | group | 7834 | 1975 | 9 | 17.175000 | 0.647089 | 0.587156 | 0.254642 | 0.355227 | 0.656356 | 0.548452 | 0.217871 | 1086 | 135 | 562 | 192 |


## Case 01 Top Tabular Models Overall

| agent | agent_display | model | split | n_train | n_test | n_features | train_eval_seconds | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agent_4_planet_plausibility | Planet Plausibility | catboost | group | 7834 | 1975 | 3 | 1.173000 | 0.812658 | 0.703390 | 0.880637 | 0.782097 | 0.895261 | 0.792735 | 0.129577 | 941 | 280 | 90 | 664 |
| agent_4_planet_plausibility | Planet Plausibility | hist_gradient_boosting | group | 7834 | 1975 | 3 | 0.827000 | 0.812152 | 0.733822 | 0.797082 | 0.764145 | 0.888262 | 0.785068 | 0.130340 | 1003 | 218 | 153 | 601 |
| agent_2_transit_photometry | Transit Photometry | catboost | group | 7834 | 1975 | 7 | 1.157000 | 0.769620 | 0.642789 | 0.892573 | 0.747363 | 0.887177 | 0.794009 | 0.137640 | 847 | 374 | 81 | 673 |
| agent_4_planet_plausibility | Planet Plausibility | xgboost | group | 7834 | 1975 | 3 | 19.652000 | 0.811139 | 0.735476 | 0.789125 | 0.761356 | 0.887140 | 0.790856 | 0.130970 | 1007 | 214 | 159 | 595 |
| agent_4_planet_plausibility | Planet Plausibility | random_forest | group | 7834 | 1975 | 3 | 1.157000 | 0.808101 | 0.730627 | 0.787798 | 0.758137 | 0.883932 | 0.782552 | 0.133787 | 1002 | 219 | 160 | 594 |
| agent_2_transit_photometry | Transit Photometry | xgboost | group | 7834 | 1975 | 7 | 18.715000 | 0.797975 | 0.739541 | 0.726790 | 0.733110 | 0.883130 | 0.785638 | 0.134191 | 1028 | 193 | 206 | 548 |
| agent_4_planet_plausibility | Planet Plausibility | lightgbm | group | 7834 | 1975 | 3 | 11.557000 | 0.805063 | 0.707537 | 0.834218 | 0.765673 | 0.879494 | 0.772142 | 0.138065 | 961 | 260 | 125 | 629 |
| agent_2_transit_photometry | Transit Photometry | hist_gradient_boosting | group | 7834 | 1975 | 7 | 0.796000 | 0.800506 | 0.741287 | 0.733422 | 0.737333 | 0.877937 | 0.775250 | 0.138128 | 1028 | 193 | 201 | 553 |
| agent_1_orbital_periodicity | Orbital Periodicity | catboost | group | 7834 | 1975 | 6 | 1.268000 | 0.786835 | 0.671827 | 0.863395 | 0.755659 | 0.874987 | 0.767426 | 0.145869 | 903 | 318 | 103 | 651 |
| agent_1_orbital_periodicity | Orbital Periodicity | random_forest | group | 7834 | 1975 | 6 | 1.342000 | 0.788354 | 0.701923 | 0.774536 | 0.736444 | 0.874486 | 0.776425 | 0.140830 | 973 | 248 | 170 | 584 |
| agent_2_transit_photometry | Transit Photometry | lightgbm | group | 7834 | 1975 | 7 | 13.973000 | 0.776203 | 0.659184 | 0.856764 | 0.745098 | 0.872558 | 0.771703 | 0.148319 | 887 | 334 | 108 | 646 |
| agent_1_orbital_periodicity | Orbital Periodicity | lightgbm | group | 7834 | 1975 | 6 | 11.695000 | 0.784810 | 0.684211 | 0.810345 | 0.741955 | 0.872238 | 0.766782 | 0.148431 | 939 | 282 | 143 | 611 |
| agent_1_orbital_periodicity | Orbital Periodicity | hist_gradient_boosting | group | 7834 | 1975 | 6 | 0.867000 | 0.789873 | 0.701546 | 0.782493 | 0.739812 | 0.871826 | 0.758077 | 0.142205 | 970 | 251 | 164 | 590 |
| agent_1_orbital_periodicity | Orbital Periodicity | xgboost | group | 7834 | 1975 | 6 | 17.016000 | 0.791392 | 0.705036 | 0.779841 | 0.740554 | 0.871276 | 0.761737 | 0.142021 | 975 | 246 | 166 | 588 |
| agent_4_planet_plausibility | Planet Plausibility | extra_trees | group | 7834 | 1975 | 3 | 0.571000 | 0.801519 | 0.699779 | 0.840849 | 0.763855 | 0.870293 | 0.764280 | 0.175915 | 949 | 272 | 120 | 634 |


## Case 02 Best Threshold Per Agent

| agent | agent_display | n_train | n_val | n_test | train_eval_seconds | strategy | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agent_4_planet_plausibility | Planet Plausibility | 5853 | 1981 | 1975 | 32.034000 | default_0_5 | 0.500000 | 0.811139 | 0.712375 | 0.847480 | 0.774076 | 0.880293 | 0.766240 | 0.137648 | 963 | 258 | 115 | 639 |
| agent_1_orbital_periodicity | Orbital Periodicity | 5853 | 1981 | 1975 | 17.208000 | youden_validation | 0.417615 | 0.784810 | 0.674814 | 0.842175 | 0.749263 | 0.864486 | 0.752109 | 0.152474 | 915 | 306 | 119 | 635 |
| agent_2_transit_photometry | Transit Photometry | 5853 | 1981 | 1975 | 29.917000 | best_f1_validation | 0.179617 | 0.756456 | 0.618593 | 0.944297 | 0.747507 | 0.871051 | 0.771308 | 0.150407 | 782 | 439 | 42 | 712 |
| agent_8_false_positive | False-Positive Control | 5853 | 1981 | 1975 | 5.010000 | default_0_5 | 0.500000 | 0.715949 | 0.573496 | 0.998674 | 0.728592 | 0.808937 | 0.619435 | 0.169611 | 661 | 560 | 1 | 753 |
| agent_3_host_star | Host Star | 5853 | 1981 | 1975 | 32.751000 | best_f1_validation | 0.247900 | 0.710380 | 0.586011 | 0.822281 | 0.684327 | 0.816209 | 0.721319 | 0.178134 | 783 | 438 | 134 | 620 |
| agent_7_signal_quality | Signal Quality | 5853 | 1981 | 1975 | 20.516000 | high_recall_validation | 0.249083 | 0.655696 | 0.528638 | 0.905836 | 0.667644 | 0.775604 | 0.630306 | 0.195451 | 612 | 609 | 71 | 683 |
| agent_5_contamination | Contamination | 5853 | 1981 | 1975 | 21.865000 | high_recall_validation | 0.108367 | 0.505823 | 0.430101 | 0.905836 | 0.583262 | 0.634505 | 0.515361 | 0.245980 | 316 | 905 | 71 | 683 |
| agent_6_multi_system | Multi-System | 5853 | 1981 | 1975 | 5.083000 | best_f1_validation | 0.403726 | 0.381772 | 0.381772 | 1.000000 | 0.552583 | 0.680867 | 0.595024 | 0.201905 | 0 | 1221 | 0 | 754 |


## Case 02 Best Domain Rules

| agent | rule | accuracy | precision | recall | f1 | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agent_8_false_positive | positive_if_no_false_positive_flags | 0.715949 | 0.573496 | 0.998674 | 0.728592 | 661 | 560 | 1 | 753 |
| agent_8_false_positive | false_positive_risk_if_any_flag | 0.715949 | 0.998489 | 0.541360 | 0.702071 | 753 | 1 | 560 | 661 |
| agent_6_multi_system | multiplicity_boost_num_planets_gt_1 | 0.738228 | 0.811024 | 0.409814 | 0.544493 | 1149 | 72 | 445 | 309 |
| agent_6_multi_system | high_confidence_multiplicity_num_planets_ge_3 | 0.695696 | 0.952663 | 0.213528 | 0.348862 | 1213 | 8 | 593 | 161 |


## Case 03 Meta Ensemble Metrics

| model | split | n_train | n_test | train_eval_seconds | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mean_probability | group | 7834 | 1975 | 523.832000 | 0.500000 | 0.885570 | 0.808411 | 0.917772 | 0.859627 | 0.956729 | 0.925434 | 0.121449 | 1057 | 164 | 62 | 692 |
| logistic_meta | group | 7834 | 1975 | 523.832000 | 0.500000 | 0.910886 | 0.838407 | 0.949602 | 0.890547 | 0.973653 | 0.949640 | 0.065926 | 1083 | 138 | 38 | 716 |
| lightgbm_meta | group | 7834 | 1975 | 523.832000 | 0.500000 | 0.918987 | 0.855263 | 0.948276 | 0.899371 | 0.977302 | 0.957116 | 0.058549 | 1100 | 121 | 39 | 715 |


## Case 03 Top Meta Feature Importance

| meta_model | agent | importance |
| --- | --- | --- |
| lightgbm_meta | agent_3_host_star | 1187.000000 |
| lightgbm_meta | agent_4_planet_plausibility | 1098.000000 |
| lightgbm_meta | agent_5_contamination | 985.000000 |
| lightgbm_meta | agent_1_orbital_periodicity | 911.000000 |
| lightgbm_meta | agent_2_transit_photometry | 909.000000 |
| lightgbm_meta | agent_7_signal_quality | 837.000000 |
| lightgbm_meta | agent_6_multi_system | 816.000000 |
| lightgbm_meta | agent_8_false_positive | 757.000000 |
| logistic_meta | agent_8_false_positive | 6.447796 |
| logistic_meta | agent_4_planet_plausibility | 2.413897 |
| logistic_meta | agent_6_multi_system | 2.366772 |
| logistic_meta | agent_1_orbital_periodicity | 2.064651 |
| logistic_meta | agent_3_host_star | 2.054516 |
| logistic_meta | agent_2_transit_photometry | 1.258211 |
| logistic_meta | agent_7_signal_quality | 0.889325 |
| logistic_meta | agent_5_contamination | 0.050922 |


## Case 04 Best Neural Baseline Per Agent Architecture

| seed | agent | agent_display | architecture | split | n_train | n_val | n_test | input_dim | epochs_ran | train_eval_seconds | strategy | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026 | agent_2_transit_photometry | Transit Photometry | mlp | group | 5876 | 1977 | 1956 | 7 | 162 | 26.380000 | best_f1_validation | 0.517360 | 0.780164 | 0.669388 | 0.860892 | 0.753157 | 0.881824 | 0.808153 | 0.144375 | 870 | 324 | 106 | 656 |
| 42 | agent_4_planet_plausibility | Planet Plausibility | tabular_1d_cnn | group | 5853 | 1981 | 1975 | 3 | 124 | 25.576000 | best_f1_validation | 0.426192 | 0.797468 | 0.693654 | 0.840849 | 0.760192 | 0.879633 | 0.789755 | 0.136501 | 941 | 280 | 120 | 634 |
| 123 | agent_1_orbital_periodicity | Orbital Periodicity | mlp | group | 5927 | 1955 | 1927 | 6 | 180 | 32.674000 | best_f1_validation | 0.579188 | 0.783601 | 0.653039 | 0.851585 | 0.739212 | 0.876591 | 0.773036 | 0.155326 | 919 | 314 | 103 | 591 |
| 42 | agent_4_planet_plausibility | Planet Plausibility | mlp | group | 5853 | 1981 | 1975 | 3 | 158 | 27.089000 | best_f1_validation | 0.429777 | 0.790886 | 0.675592 | 0.870027 | 0.760580 | 0.876528 | 0.787446 | 0.142612 | 906 | 315 | 98 | 656 |
| 123 | agent_2_transit_photometry | Transit Photometry | tabular_1d_cnn | group | 5927 | 1955 | 1927 | 7 | 158 | 30.917000 | default_0_5 | 0.500000 | 0.781526 | 0.679842 | 0.743516 | 0.710255 | 0.860592 | 0.721248 | 0.147241 | 990 | 243 | 178 | 516 |
| 2026 | agent_3_host_star | Host Star | mlp | group | 5876 | 1977 | 1956 | 9 | 122 | 22.750000 | best_f1_validation | 0.427537 | 0.740798 | 0.625123 | 0.835958 | 0.715328 | 0.832236 | 0.741841 | 0.167880 | 812 | 382 | 125 | 637 |
| 42 | agent_1_orbital_periodicity | Orbital Periodicity | tabular_1d_cnn | group | 5853 | 1981 | 1975 | 6 | 140 | 31.012000 | best_f1_validation | 0.343879 | 0.688608 | 0.555734 | 0.919098 | 0.692654 | 0.814483 | 0.687398 | 0.171769 | 667 | 554 | 61 | 693 |
| 2026 | agent_3_host_star | Host Star | tabular_1d_cnn | group | 5876 | 1977 | 1956 | 9 | 158 | 31.388000 | best_f1_validation | 0.489449 | 0.714724 | 0.598456 | 0.813648 | 0.689655 | 0.810952 | 0.712291 | 0.186944 | 778 | 416 | 142 | 620 |
| 42 | agent_8_false_positive | False-Positive Control | mlp | group | 5853 | 1981 | 1975 | 6 | 26 | 9.416000 | default_0_5 | 0.500000 | 0.715949 | 0.573496 | 0.998674 | 0.728592 | 0.808937 | 0.619435 | 0.162313 | 661 | 560 | 1 | 753 |
| 42 | agent_8_false_positive | False-Positive Control | tabular_1d_cnn | group | 5853 | 1981 | 1975 | 6 | 27 | 9.081000 | default_0_5 | 0.500000 | 0.715949 | 0.573496 | 0.998674 | 0.728592 | 0.808937 | 0.619435 | 0.163417 | 661 | 560 | 1 | 753 |
| 42 | agent_7_signal_quality | Signal Quality | mlp | group | 5853 | 1981 | 1975 | 3 | 162 | 27.322000 | best_f1_validation | 0.457871 | 0.658228 | 0.532088 | 0.868700 | 0.659950 | 0.784273 | 0.656302 | 0.190943 | 645 | 576 | 99 | 655 |
| 42 | agent_7_signal_quality | Signal Quality | tabular_1d_cnn | group | 5853 | 1981 | 1975 | 3 | 68 | 15.590000 | best_f1_validation | 0.566173 | 0.658228 | 0.533732 | 0.828912 | 0.649351 | 0.729520 | 0.574594 | 0.216346 | 675 | 546 | 129 | 625 |
| 2026 | agent_5_contamination | Contamination | mlp | group | 5876 | 1977 | 1956 | 9 | 76 | 16.287000 | best_f1_validation | 0.444489 | 0.572086 | 0.471994 | 0.829396 | 0.601618 | 0.690341 | 0.591419 | 0.219898 | 487 | 707 | 130 | 632 |
| 42 | agent_6_multi_system | Multi-System | mlp | group | 5853 | 1981 | 1975 | 3 | 21 | 7.529000 | best_f1_validation | 0.476399 | 0.381772 | 0.381772 | 1.000000 | 0.552583 | 0.680189 | 0.587544 | 0.232209 | 0 | 1221 | 0 | 754 |
| 42 | agent_6_multi_system | Multi-System | tabular_1d_cnn | group | 5853 | 1981 | 1975 | 3 | 21 | 7.256000 | best_f1_validation | 0.493718 | 0.381772 | 0.381772 | 1.000000 | 0.552583 | 0.680189 | 0.587544 | 0.240976 | 0 | 1221 | 0 | 754 |
| 123 | agent_5_contamination | Contamination | tabular_1d_cnn | group | 5927 | 1955 | 1927 | 9 | 51 | 12.719000 | best_f1_validation | 0.330788 | 0.462377 | 0.396489 | 0.943804 | 0.558397 | 0.656525 | 0.522513 | 0.224035 | 236 | 997 | 39 | 655 |


## Case 04 Top Neural Baselines Overall

| seed | agent | agent_display | architecture | split | n_train | n_val | n_test | input_dim | epochs_ran | train_eval_seconds | strategy | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026 | agent_2_transit_photometry | Transit Photometry | mlp | group | 5876 | 1977 | 1956 | 7 | 162 | 26.380000 | best_f1_validation | 0.517360 | 0.780164 | 0.669388 | 0.860892 | 0.753157 | 0.881824 | 0.808153 | 0.144375 | 870 | 324 | 106 | 656 |
| 2026 | agent_2_transit_photometry | Transit Photometry | mlp | group | 5876 | 1977 | 1956 | 7 | 162 | 26.371000 | default_0_5 | 0.500000 | 0.749489 | 0.618261 | 0.933071 | 0.743724 | 0.881824 | 0.808153 | 0.144375 | 755 | 439 | 51 | 711 |
| 42 | agent_4_planet_plausibility | Planet Plausibility | tabular_1d_cnn | group | 5853 | 1981 | 1975 | 3 | 124 | 25.576000 | best_f1_validation | 0.426192 | 0.797468 | 0.693654 | 0.840849 | 0.760192 | 0.879633 | 0.789755 | 0.136501 | 941 | 280 | 120 | 634 |
| 42 | agent_4_planet_plausibility | Planet Plausibility | tabular_1d_cnn | group | 5853 | 1981 | 1975 | 3 | 124 | 25.571000 | default_0_5 | 0.500000 | 0.801013 | 0.716687 | 0.791777 | 0.752363 | 0.879633 | 0.789755 | 0.136501 | 985 | 236 | 157 | 597 |
| 123 | agent_1_orbital_periodicity | Orbital Periodicity | mlp | group | 5927 | 1955 | 1927 | 6 | 180 | 32.674000 | best_f1_validation | 0.579188 | 0.783601 | 0.653039 | 0.851585 | 0.739212 | 0.876591 | 0.773036 | 0.155326 | 919 | 314 | 103 | 591 |
| 123 | agent_1_orbital_periodicity | Orbital Periodicity | mlp | group | 5927 | 1955 | 1927 | 6 | 180 | 32.668000 | default_0_5 | 0.500000 | 0.754541 | 0.608016 | 0.896254 | 0.724520 | 0.876591 | 0.773036 | 0.155326 | 832 | 401 | 72 | 622 |
| 42 | agent_4_planet_plausibility | Planet Plausibility | mlp | group | 5853 | 1981 | 1975 | 3 | 158 | 27.089000 | best_f1_validation | 0.429777 | 0.790886 | 0.675592 | 0.870027 | 0.760580 | 0.876528 | 0.787446 | 0.142612 | 906 | 315 | 98 | 656 |
| 42 | agent_4_planet_plausibility | Planet Plausibility | mlp | group | 5853 | 1981 | 1975 | 3 | 158 | 27.083000 | default_0_5 | 0.500000 | 0.797975 | 0.696133 | 0.835544 | 0.759494 | 0.876528 | 0.787446 | 0.142612 | 946 | 275 | 124 | 630 |
| 123 | agent_2_transit_photometry | Transit Photometry | mlp | group | 5927 | 1955 | 1927 | 7 | 92 | 18.526000 | best_f1_validation | 0.487370 | 0.761806 | 0.624602 | 0.848703 | 0.719609 | 0.871936 | 0.748438 | 0.147151 | 879 | 354 | 105 | 589 |
| 123 | agent_2_transit_photometry | Transit Photometry | mlp | group | 5927 | 1955 | 1927 | 7 | 92 | 18.520000 | default_0_5 | 0.500000 | 0.772185 | 0.647740 | 0.805476 | 0.718048 | 0.871936 | 0.748438 | 0.147151 | 929 | 304 | 135 | 559 |
| 123 | agent_4_planet_plausibility | Planet Plausibility | mlp | group | 5927 | 1955 | 1927 | 3 | 180 | 32.487000 | default_0_5 | 0.500000 | 0.785158 | 0.660183 | 0.831412 | 0.735969 | 0.870463 | 0.759531 | 0.148458 | 936 | 297 | 117 | 577 |
| 123 | agent_4_planet_plausibility | Planet Plausibility | mlp | group | 5927 | 1955 | 1927 | 3 | 180 | 32.492000 | best_f1_validation | 0.500087 | 0.785158 | 0.660183 | 0.831412 | 0.735969 | 0.870463 | 0.759531 | 0.148458 | 936 | 297 | 117 | 577 |
| 42 | agent_2_transit_photometry | Transit Photometry | mlp | group | 5853 | 1981 | 1975 | 7 | 126 | 23.315000 | best_f1_validation | 0.479956 | 0.778228 | 0.661885 | 0.856764 | 0.746821 | 0.870203 | 0.755715 | 0.145380 | 891 | 330 | 108 | 646 |
| 42 | agent_2_transit_photometry | Transit Photometry | mlp | group | 5853 | 1981 | 1975 | 7 | 126 | 23.309000 | default_0_5 | 0.500000 | 0.788354 | 0.691344 | 0.805040 | 0.743873 | 0.870203 | 0.755715 | 0.145380 | 950 | 271 | 147 | 607 |
| 123 | agent_4_planet_plausibility | Planet Plausibility | tabular_1d_cnn | group | 5927 | 1955 | 1927 | 3 | 127 | 25.908000 | best_f1_validation | 0.575829 | 0.798651 | 0.683453 | 0.821326 | 0.746073 | 0.866180 | 0.750196 | 0.160555 | 969 | 264 | 124 | 570 |
| 123 | agent_4_planet_plausibility | Planet Plausibility | tabular_1d_cnn | group | 5927 | 1955 | 1927 | 3 | 127 | 25.902000 | default_0_5 | 0.500000 | 0.765957 | 0.627492 | 0.861671 | 0.726169 | 0.866180 | 0.750196 | 0.160555 | 878 | 355 | 96 | 598 |
| 2026 | agent_4_planet_plausibility | Planet Plausibility | mlp | group | 5876 | 1977 | 1956 | 3 | 180 | 34.297000 | default_0_5 | 0.500000 | 0.796012 | 0.697497 | 0.841207 | 0.762641 | 0.862693 | 0.779872 | 0.149380 | 916 | 278 | 121 | 641 |
| 2026 | agent_4_planet_plausibility | Planet Plausibility | mlp | group | 5876 | 1977 | 1956 | 3 | 180 | 34.303000 | best_f1_validation | 0.424437 | 0.778630 | 0.665327 | 0.868766 | 0.753557 | 0.862693 | 0.779872 | 0.149380 | 861 | 333 | 100 | 662 |
| 123 | agent_2_transit_photometry | Transit Photometry | tabular_1d_cnn | group | 5927 | 1955 | 1927 | 7 | 158 | 30.917000 | default_0_5 | 0.500000 | 0.781526 | 0.679842 | 0.743516 | 0.710255 | 0.860592 | 0.721248 | 0.147241 | 990 | 243 | 178 | 516 |
| 123 | agent_2_transit_photometry | Transit Photometry | tabular_1d_cnn | group | 5927 | 1955 | 1927 | 7 | 158 | 30.922000 | best_f1_validation | 0.274447 | 0.715101 | 0.561285 | 0.956772 | 0.707512 | 0.860592 | 0.721248 | 0.147241 | 714 | 519 | 30 | 664 |


## Case 05 Highest Feature Label Proximity

| feature | feature_family | label_proximity_auc | mutual_information | missing_rate | unique_values |
| --- | --- | --- | --- | --- | --- |
| star_metallicity | catalog_feature | 0.679077 | 0.062721 | 0.000000 | 116 |
| fp_flag_ss | audit_sensitive | 0.678204 | 0.117553 | 0.000000 | 2 |
| num_planets_in_system | catalog_feature | 0.658241 | 0.079308 | 0.000000 | 7 |
| insolation_flux | catalog_feature | 0.655344 | 0.095275 | 0.000000 | 8705 |
| fp_flag_co | audit_sensitive | 0.653294 | 0.100555 | 0.000000 | 2 |
| equilibrium_temp | physical_or_observational | 0.649874 | 0.096682 | 0.000000 | 3598 |
| star_temp | physical_or_observational | 0.643527 | 0.098294 | 0.000000 | 3433 |
| impact_parameter | catalog_feature | 0.632606 | 0.070959 | 0.000000 | 1986 |
| star_radius | physical_or_observational | 0.610967 | 0.099784 | 0.000000 | 3040 |
| rp_rs_ratio | catalog_feature | 0.610609 | 0.143910 | 0.000000 | 6777 |
| star_mass | physical_or_observational | 0.598672 | 0.058268 | 0.000000 | 1369 |
| star_logg | catalog_feature | 0.595876 | 0.086249 | 0.000000 | 2171 |
| period | physical_or_observational | 0.590461 | 0.110459 | 0.000000 | 9781 |
| distance | catalog_feature | 0.572094 | 0.035188 | 0.000000 | 2267 |
| source_mission | audit_sensitive | 0.568532 | 0.005517 | 0.000000 | 2 |
| fp_flag_co_available | audit_sensitive | 0.568532 | 0.017840 | 0.000000 | 2 |
| fp_flag_ss_available | audit_sensitive | 0.568532 | 0.015999 | 0.000000 | 2 |
| snr | physical_or_observational | 0.559251 | 0.095993 | 0.000000 | 2627 |
| duration | catalog_feature | 0.559064 | 0.025411 | 0.000000 | 8175 |
| g_minus_r | catalog_feature | 0.554913 | 0.055188 | 0.000000 | 1966 |
| star_density_available | audit_sensitive | 0.551930 | 0.004559 | 0.000000 | 2 |
| eccentricity_available | audit_sensitive | 0.548861 | 0.017267 | 0.000000 | 2 |
| rp_rs_ratio_available | audit_sensitive | 0.548861 | 0.010446 | 0.000000 | 2 |
| semi_major_axis_available | audit_sensitive | 0.548861 | 0.009750 | 0.000000 | 2 |
| star_mass_available | audit_sensitive | 0.548861 | 0.007786 | 0.000000 | 2 |
| impact_parameter_available | audit_sensitive | 0.548861 | 0.003176 | 0.000000 | 2 |
| snr_available | audit_sensitive | 0.548861 | 0.002470 | 0.000000 | 2 |
| a_rs_ratio_available | audit_sensitive | 0.548861 | 0.000000 | 0.000000 | 2 |
| star_metallicity_available | audit_sensitive | 0.547219 | 0.001739 | 0.000000 | 2 |
| planet_radius | physical_or_observational | 0.544446 | 0.166737 | 0.000000 | 3392 |


## Case 05 Mission Target Distribution

| source_mission | total | confirmed | false_positive | confirmed_rate |
| --- | --- | --- | --- | --- |
| Kepler | 7366 | 2477 | 4889 | 0.336275 |
| TESS | 2443 | 1243 | 1200 | 0.508801 |


## Case 06 Best Mission Generalization Per Agent Pair

| agent | agent_display | train_mission | test_mission | n_train | n_test | features_used | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agent_4_planet_plausibility | Planet Plausibility | TESS | Kepler | 2443 | 7366 | planet_radius,equilibrium_temp,insolation_flux | 0.691556 | 0.523909 | 0.906742 | 0.664104 | 0.797591 | 0.586427 | 0.248488 | 2848 | 2041 | 231 | 2246 |
| agent_4_planet_plausibility | Planet Plausibility | Kepler | TESS | 7366 | 2443 | planet_radius,equilibrium_temp,insolation_flux | 0.690954 | 0.717857 | 0.646822 | 0.680491 | 0.762376 | 0.747984 | 0.222863 | 884 | 316 | 439 | 804 |
| agent_6_multi_system | Multi-System | TESS | Kepler | 2443 | 7366 | num_planets_in_system,ttv_flag,ttv_flag_available | 0.772332 | 0.751256 | 0.482842 | 0.587859 | 0.706957 | 0.567218 | 0.225646 | 4493 | 396 | 1281 | 1196 |
| agent_3_host_star | Host Star | TESS | Kepler | 2443 | 7366 | star_temp,star_radius,star_logg,star_mass,star_density,star_metallicity,star_mass_available,star_metallicity_available,star_density_available | 0.564350 | 0.419348 | 0.768268 | 0.542552 | 0.668201 | 0.478180 | 0.304972 | 2254 | 2635 | 574 | 1903 |
| agent_3_host_star | Host Star | Kepler | TESS | 7366 | 2443 | star_temp,star_radius,star_logg,star_mass,star_density,star_metallicity,star_mass_available,star_metallicity_available,star_density_available | 0.491199 | 0.000000 | 0.000000 | 0.000000 | 0.601132 | 0.566584 | 0.488906 | 1200 | 0 | 1243 | 0 |
| agent_1_orbital_periodicity | Orbital Periodicity | TESS | Kepler | 2443 | 7366 | period,period_error,duration,semi_major_axis,eccentricity,eccentricity_available | 0.544257 | 0.399129 | 0.702866 | 0.509139 | 0.580103 | 0.359525 | 0.339958 | 2268 | 2621 | 736 | 1741 |
| agent_6_multi_system | Multi-System | Kepler | TESS | 7366 | 2443 | num_planets_in_system,ttv_flag,ttv_flag_available | 0.568973 | 0.931818 | 0.164924 | 0.280246 | 0.576355 | 0.579282 | 0.243691 | 1185 | 15 | 1038 | 205 |
| agent_1_orbital_periodicity | Orbital Periodicity | Kepler | TESS | 7366 | 2443 | period,period_error,duration,semi_major_axis,eccentricity,eccentricity_available | 0.509619 | 0.621622 | 0.092518 | 0.161064 | 0.576216 | 0.565971 | 0.425234 | 1130 | 70 | 1128 | 115 |
| agent_8_false_positive | False-Positive Control | Kepler | TESS | 7366 | 2443 | fp_flag_co,fp_flag_ss,fp_flag_co_available,fp_flag_ss_available | 0.508801 | 0.508801 | 1.000000 | 0.674444 | 0.500000 | 0.508801 | 0.315297 | 0 | 1200 | 0 | 1243 |
| agent_5_contamination | Contamination | Kepler | TESS | 7366 | 2443 | g_magnitude,r_magnitude,j_magnitude,h_magnitude,k_magnitude,g_minus_r,j_minus_h,h_minus_k,distance | 0.491199 | 0.000000 | 0.000000 | 0.000000 | 0.500000 | 0.508801 | 0.262091 | 1200 | 0 | 1243 | 0 |
| agent_5_contamination | Contamination | TESS | Kepler | 2443 | 7366 | g_magnitude,r_magnitude,j_magnitude,h_magnitude,k_magnitude,g_minus_r,j_minus_h,h_minus_k,distance | 0.663725 | 0.000000 | 0.000000 | 0.000000 | 0.500000 | 0.336275 | 0.236490 | 4889 | 0 | 2477 | 0 |
| agent_8_false_positive | False-Positive Control | TESS | Kepler | 2443 | 7366 | fp_flag_co,fp_flag_ss,fp_flag_co_available,fp_flag_ss_available | 0.663725 | 0.000000 | 0.000000 | 0.000000 | 0.500000 | 0.336275 | 0.250000 | 4889 | 0 | 2477 | 0 |
| agent_2_transit_photometry | Transit Photometry | TESS | Kepler | 2443 | 7366 | depth,impact_parameter,rp_rs_ratio,a_rs_ratio,impact_parameter_available,rp_rs_ratio_available,a_rs_ratio_available | 0.521314 | 0.338962 | 0.445700 | 0.385072 | 0.454528 | 0.316852 | 0.293357 | 2736 | 2153 | 1373 | 1104 |
| agent_7_signal_quality | Signal Quality | Kepler | TESS | 7366 | 2443 | snr,snr_available,period_error | 0.492018 | 0.600000 | 0.004827 | 0.009577 | 0.435223 | 0.472257 | 0.471054 | 1196 | 4 | 1237 | 6 |
| agent_2_transit_photometry | Transit Photometry | Kepler | TESS | 7366 | 2443 | depth,impact_parameter,rp_rs_ratio,a_rs_ratio,impact_parameter_available,rp_rs_ratio_available,a_rs_ratio_available | 0.491199 | 0.000000 | 0.000000 | 0.000000 | 0.420092 | 0.467467 | 0.478238 | 1200 | 0 | 1243 | 0 |
| agent_7_signal_quality | Signal Quality | TESS | Kepler | 2443 | 7366 | snr,snr_available,period_error | 0.426147 | 0.296795 | 0.515947 | 0.376824 | 0.411413 | 0.282552 | 0.331330 | 1861 | 3028 | 1199 | 1278 |


## Case 06 Top Mission Generalization Overall

| agent | agent_display | train_mission | test_mission | n_train | n_test | features_used | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agent_4_planet_plausibility | Planet Plausibility | TESS | Kepler | 2443 | 7366 | planet_radius,equilibrium_temp,insolation_flux | 0.691556 | 0.523909 | 0.906742 | 0.664104 | 0.797591 | 0.586427 | 0.248488 | 2848 | 2041 | 231 | 2246 |
| agent_4_planet_plausibility | Planet Plausibility | Kepler | TESS | 7366 | 2443 | planet_radius,equilibrium_temp,insolation_flux | 0.690954 | 0.717857 | 0.646822 | 0.680491 | 0.762376 | 0.747984 | 0.222863 | 884 | 316 | 439 | 804 |
| agent_6_multi_system | Multi-System | TESS | Kepler | 2443 | 7366 | num_planets_in_system,ttv_flag,ttv_flag_available | 0.772332 | 0.751256 | 0.482842 | 0.587859 | 0.706957 | 0.567218 | 0.225646 | 4493 | 396 | 1281 | 1196 |
| agent_3_host_star | Host Star | TESS | Kepler | 2443 | 7366 | star_temp,star_radius,star_logg,star_mass,star_density,star_metallicity,star_mass_available,star_metallicity_available,star_density_available | 0.564350 | 0.419348 | 0.768268 | 0.542552 | 0.668201 | 0.478180 | 0.304972 | 2254 | 2635 | 574 | 1903 |
| agent_3_host_star | Host Star | Kepler | TESS | 7366 | 2443 | star_temp,star_radius,star_logg,star_mass,star_density,star_metallicity,star_mass_available,star_metallicity_available,star_density_available | 0.491199 | 0.000000 | 0.000000 | 0.000000 | 0.601132 | 0.566584 | 0.488906 | 1200 | 0 | 1243 | 0 |
| agent_1_orbital_periodicity | Orbital Periodicity | TESS | Kepler | 2443 | 7366 | period,period_error,duration,semi_major_axis,eccentricity,eccentricity_available | 0.544257 | 0.399129 | 0.702866 | 0.509139 | 0.580103 | 0.359525 | 0.339958 | 2268 | 2621 | 736 | 1741 |
| agent_6_multi_system | Multi-System | Kepler | TESS | 7366 | 2443 | num_planets_in_system,ttv_flag,ttv_flag_available | 0.568973 | 0.931818 | 0.164924 | 0.280246 | 0.576355 | 0.579282 | 0.243691 | 1185 | 15 | 1038 | 205 |
| agent_1_orbital_periodicity | Orbital Periodicity | Kepler | TESS | 7366 | 2443 | period,period_error,duration,semi_major_axis,eccentricity,eccentricity_available | 0.509619 | 0.621622 | 0.092518 | 0.161064 | 0.576216 | 0.565971 | 0.425234 | 1130 | 70 | 1128 | 115 |
| agent_8_false_positive | False-Positive Control | Kepler | TESS | 7366 | 2443 | fp_flag_co,fp_flag_ss,fp_flag_co_available,fp_flag_ss_available | 0.508801 | 0.508801 | 1.000000 | 0.674444 | 0.500000 | 0.508801 | 0.315297 | 0 | 1200 | 0 | 1243 |
| agent_5_contamination | Contamination | Kepler | TESS | 7366 | 2443 | g_magnitude,r_magnitude,j_magnitude,h_magnitude,k_magnitude,g_minus_r,j_minus_h,h_minus_k,distance | 0.491199 | 0.000000 | 0.000000 | 0.000000 | 0.500000 | 0.508801 | 0.262091 | 1200 | 0 | 1243 | 0 |
| agent_5_contamination | Contamination | TESS | Kepler | 2443 | 7366 | g_magnitude,r_magnitude,j_magnitude,h_magnitude,k_magnitude,g_minus_r,j_minus_h,h_minus_k,distance | 0.663725 | 0.000000 | 0.000000 | 0.000000 | 0.500000 | 0.336275 | 0.236490 | 4889 | 0 | 2477 | 0 |
| agent_8_false_positive | False-Positive Control | TESS | Kepler | 2443 | 7366 | fp_flag_co,fp_flag_ss,fp_flag_co_available,fp_flag_ss_available | 0.663725 | 0.000000 | 0.000000 | 0.000000 | 0.500000 | 0.336275 | 0.250000 | 4889 | 0 | 2477 | 0 |
| agent_2_transit_photometry | Transit Photometry | TESS | Kepler | 2443 | 7366 | depth,impact_parameter,rp_rs_ratio,a_rs_ratio,impact_parameter_available,rp_rs_ratio_available,a_rs_ratio_available | 0.521314 | 0.338962 | 0.445700 | 0.385072 | 0.454528 | 0.316852 | 0.293357 | 2736 | 2153 | 1373 | 1104 |
| agent_7_signal_quality | Signal Quality | Kepler | TESS | 7366 | 2443 | snr,snr_available,period_error | 0.492018 | 0.600000 | 0.004827 | 0.009577 | 0.435223 | 0.472257 | 0.471054 | 1196 | 4 | 1237 | 6 |
| agent_2_transit_photometry | Transit Photometry | Kepler | TESS | 7366 | 2443 | depth,impact_parameter,rp_rs_ratio,a_rs_ratio,impact_parameter_available,rp_rs_ratio_available,a_rs_ratio_available | 0.491199 | 0.000000 | 0.000000 | 0.000000 | 0.420092 | 0.467467 | 0.478238 | 1200 | 0 | 1243 | 0 |
| agent_7_signal_quality | Signal Quality | TESS | Kepler | 2443 | 7366 | snr,snr_available,period_error | 0.426147 | 0.296795 | 0.515947 | 0.376824 | 0.411413 | 0.282552 | 0.331330 | 1861 | 3028 | 1199 | 1278 |


## Case 07 Agent Ablation Metrics

| experiment | split | n_train | n_test | train_eval_seconds | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp | removed_agent | kept_agents | delta_auc_vs_full |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full_mean_ensemble | group | 7834 | 1975 | 77.558000 | 0.885063 | 0.808910 | 0.915119 | 0.858743 | 0.956394 | 0.923703 | 0.121302 | 1058 | 163 | 64 | 690 |  |  |  |
| remove_agent_5_contamination | group | 7834 | 1975 | 77.558000 | 0.889620 | 0.877465 | 0.826260 | 0.851093 | 0.955322 | 0.918634 | 0.089296 | 1134 | 87 | 131 | 623 | agent_5_contamination | agent_1_orbital_periodicity,agent_2_transit_photometry,agent_3_host_star,agent_4_planet_plausibility,agent_6_multi_system,agent_7_signal_quality,agent_8_false_positive | -0.009247 |
| remove_agent_7_signal_quality | group | 7834 | 1975 | 77.558000 | 0.868354 | 0.867560 | 0.773210 | 0.817672 | 0.947056 | 0.907601 | 0.102888 | 1132 | 89 | 171 | 583 | agent_7_signal_quality | agent_1_orbital_periodicity,agent_2_transit_photometry,agent_3_host_star,agent_4_planet_plausibility,agent_5_contamination,agent_6_multi_system,agent_8_false_positive | -0.000981 |
| full_logistic_meta | group | 7834 | 1975 | 77.558000 | 0.871392 | 0.870920 | 0.778515 | 0.822129 | 0.946075 | 0.905633 | 0.103741 | 1134 | 87 | 167 | 587 |  |  |  |
| remove_agent_1_orbital_periodicity | group | 7834 | 1975 | 77.558000 | 0.863291 | 0.867781 | 0.757294 | 0.808782 | 0.945290 | 0.896488 | 0.104443 | 1134 | 87 | 183 | 571 | agent_1_orbital_periodicity | agent_2_transit_photometry,agent_3_host_star,agent_4_planet_plausibility,agent_5_contamination,agent_6_multi_system,agent_7_signal_quality,agent_8_false_positive | 0.000785 |
| remove_agent_6_multi_system | group | 7834 | 1975 | 77.558000 | 0.865823 | 0.865471 | 0.767905 | 0.813774 | 0.944172 | 0.901211 | 0.105888 | 1131 | 90 | 175 | 579 | agent_6_multi_system | agent_1_orbital_periodicity,agent_2_transit_photometry,agent_3_host_star,agent_4_planet_plausibility,agent_5_contamination,agent_7_signal_quality,agent_8_false_positive | 0.001903 |
| remove_agent_2_transit_photometry | group | 7834 | 1975 | 77.558000 | 0.864304 | 0.865964 | 0.762599 | 0.811001 | 0.943844 | 0.902292 | 0.106479 | 1132 | 89 | 179 | 575 | agent_2_transit_photometry | agent_1_orbital_periodicity,agent_3_host_star,agent_4_planet_plausibility,agent_5_contamination,agent_6_multi_system,agent_7_signal_quality,agent_8_false_positive | 0.002231 |
| remove_agent_3_host_star | group | 7834 | 1975 | 77.558000 | 0.864304 | 0.854227 | 0.777188 | 0.813889 | 0.940313 | 0.901499 | 0.107317 | 1121 | 100 | 168 | 586 | agent_3_host_star | agent_1_orbital_periodicity,agent_2_transit_photometry,agent_4_planet_plausibility,agent_5_contamination,agent_6_multi_system,agent_7_signal_quality,agent_8_false_positive | 0.005762 |
| remove_agent_8_false_positive | group | 7834 | 1975 | 77.558000 | 0.860253 | 0.859940 | 0.757294 | 0.805360 | 0.934799 | 0.884341 | 0.113666 | 1128 | 93 | 183 | 571 | agent_8_false_positive | agent_1_orbital_periodicity,agent_2_transit_photometry,agent_3_host_star,agent_4_planet_plausibility,agent_5_contamination,agent_6_multi_system,agent_7_signal_quality | 0.011276 |
| remove_agent_4_planet_plausibility | group | 7834 | 1975 | 77.558000 | 0.850633 | 0.848255 | 0.741379 | 0.791224 | 0.931656 | 0.878455 | 0.118401 | 1121 | 100 | 195 | 559 | agent_4_planet_plausibility | agent_1_orbital_periodicity,agent_2_transit_photometry,agent_3_host_star,agent_5_contamination,agent_6_multi_system,agent_7_signal_quality,agent_8_false_positive | 0.014419 |


## Case 08 Agent9 Calibration Best

| strategy | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fold_rank_best_f1 | 0.479034 | 0.773950 | 0.684441 | 0.852941 | 0.759457 | 0.857880 | 0.788943 | 4576 | 1805 | 675 | 3915 |
| fold_logit_z_best_f1 | 0.556453 | 0.776775 | 0.692018 | 0.840523 | 0.759075 | 0.857812 | 0.789699 | 4664 | 1717 | 732 | 3858 |
| fold_rank_default_0_5 | 0.500000 | 0.776319 | 0.694536 | 0.830719 | 0.756548 | 0.857880 | 0.788943 | 4704 | 1677 | 777 | 3813 |
| raw_fold_rank_blend_best_f1 | 0.539587 | 0.763923 | 0.673792 | 0.844662 | 0.749613 | 0.851634 | 0.783844 | 4504 | 1877 | 713 | 3877 |
| raw_fold_rank_blend_default_0_5 | 0.500000 | 0.754990 | 0.656055 | 0.871024 | 0.748409 | 0.851634 | 0.783844 | 4285 | 2096 | 592 | 3998 |
| fold_logit_z_default_0_5 | 0.500000 | 0.741956 | 0.632675 | 0.913725 | 0.747660 | 0.857812 | 0.789699 | 3946 | 2435 | 396 | 4194 |
| raw_best_f1 | 0.503452 | 0.737581 | 0.634322 | 0.880174 | 0.737294 | 0.837500 | 0.764521 | 4052 | 2329 | 550 | 4040 |
| global_rank_best_f1 | 0.419561 | 0.737581 | 0.634322 | 0.880174 | 0.737294 | 0.837500 | 0.764521 | 4052 | 2329 | 550 | 4040 |
| raw_default_0_5 | 0.500000 | 0.736031 | 0.632468 | 0.881046 | 0.736344 | 0.837500 | 0.764521 | 4031 | 2350 | 546 | 4044 |
| global_rank_default_0_5 | 0.500000 | 0.754079 | 0.672439 | 0.803704 | 0.732235 | 0.837500 | 0.764521 | 4584 | 1797 | 901 | 3689 |


## Case 08 Agent9 Threshold Sweep Top F1

| threshold | accuracy | precision | recall | f1 | predicted_positive |
| --- | --- | --- | --- | --- | --- |
| 0.507000 | 0.738128 | 0.635303 | 0.878214 | 0.737266 | 6345 |
| 0.504000 | 0.737581 | 0.634365 | 0.879956 | 0.737246 | 6367 |
| 0.509000 | 0.738219 | 0.635574 | 0.877342 | 0.737141 | 6336 |
| 0.503000 | 0.737216 | 0.633924 | 0.880174 | 0.737025 | 6373 |
| 0.508000 | 0.737945 | 0.635231 | 0.877560 | 0.736987 | 6341 |
| 0.502000 | 0.737034 | 0.633642 | 0.880610 | 0.736986 | 6379 |
| 0.506000 | 0.737581 | 0.634661 | 0.878431 | 0.736909 | 6353 |
| 0.510000 | 0.738128 | 0.635645 | 0.876471 | 0.736881 | 6329 |
| 0.516000 | 0.738948 | 0.637246 | 0.872985 | 0.736716 | 6288 |
| 0.501000 | 0.736487 | 0.632963 | 0.881046 | 0.736679 | 6389 |
| 0.512000 | 0.738128 | 0.635903 | 0.875163 | 0.736591 | 6317 |
| 0.542000 | 0.742412 | 0.643695 | 0.860784 | 0.736577 | 6138 |
| 0.514000 | 0.738492 | 0.636566 | 0.873856 | 0.736571 | 6301 |
| 0.515000 | 0.738675 | 0.636898 | 0.873203 | 0.736562 | 6293 |
| 0.505000 | 0.737034 | 0.634020 | 0.878649 | 0.736554 | 6361 |
| 0.511000 | 0.737945 | 0.635616 | 0.875599 | 0.736553 | 6323 |
| 0.520000 | 0.739313 | 0.638091 | 0.870806 | 0.736503 | 6264 |
| 0.513000 | 0.738219 | 0.636176 | 0.874292 | 0.736465 | 6308 |
| 0.543000 | 0.742412 | 0.643836 | 0.860131 | 0.736430 | 6132 |
| 0.541000 | 0.742138 | 0.643334 | 0.861002 | 0.736420 | 6143 |


## Case 08 Agent9 Training Metrics JSON

| key | value |
| --- | --- |
| augmentation_enabled | True |
| n_downloaded | 10971 |
| downloaded_unique_rows | 10971 |
| missing_training_rows | 5 |
| missing_training_rows_path | <project>/case_studies/case_08_transit_diagnostic_agent/results/agent9_missing_training_rows.csv |
| fold_metrics[0].fold | 1 |
| fold_metrics[0].repeat_count | 1 |
| fold_metrics[0].roc_auc | 0.8533365625031978 |
| fold_metrics[0].avg_precision | 0.7699741296741351 |
| fold_metrics[0].accuracy | 0.705239179954442 |
| fold_metrics[0].precision | 0.5915208613728129 |
| fold_metrics[0].recall | 0.956474428726877 |
| fold_metrics[0].f1 | 0.730977130977131 |
| fold_metrics[1].fold | 2 |
| fold_metrics[1].repeat_count | 1 |
| fold_metrics[1].roc_auc | 0.8676438468363934 |
| fold_metrics[1].avg_precision | 0.8190929641061305 |
| fold_metrics[1].accuracy | 0.7105742935278031 |
| fold_metrics[1].precision | 0.5978037062457103 |
| fold_metrics[1].recall | 0.9467391304347826 |
| fold_metrics[1].f1 | 0.7328565418594868 |
| fold_metrics[2].fold | 3 |
| fold_metrics[2].repeat_count | 1 |
| fold_metrics[2].roc_auc | 0.8562223120653943 |
| fold_metrics[2].avg_precision | 0.7872020825969107 |
| fold_metrics[2].accuracy | 0.7060164083865087 |
| fold_metrics[2].precision | 0.5875512995896033 |
| fold_metrics[2].recall | 0.9533851276359601 |
| fold_metrics[2].f1 | 0.7270418958950486 |
| fold_metrics[3].fold | 4 |
| fold_metrics[3].repeat_count | 1 |
| fold_metrics[3].roc_auc | 0.8571145204726993 |
| fold_metrics[3].avg_precision | 0.7874073678394984 |
| fold_metrics[3].accuracy | 0.7835004557885141 |
| fold_metrics[3].precision | 0.7368421052631579 |
| fold_metrics[3].recall | 0.7720042417815483 |
| fold_metrics[3].f1 | 0.7540134645261523 |
| fold_metrics[4].fold | 5 |
| fold_metrics[4].repeat_count | 1 |
| fold_metrics[4].roc_auc | 0.8553887616732159 |
| fold_metrics[4].avg_precision | 0.7843032725669697 |
| fold_metrics[4].accuracy | 0.7748404740200547 |
| fold_metrics[4].precision | 0.7062937062937062 |
| fold_metrics[4].recall | 0.7794928335170893 |
| fold_metrics[4].f1 | 0.7410901467505241 |
| repeat_metrics[0].fold | 1 |
| repeat_metrics[0].roc_auc | 0.8533365625031978 |
| repeat_metrics[0].avg_precision | 0.7699741296741351 |
| repeat_metrics[1].fold | 2 |
| repeat_metrics[1].roc_auc | 0.8676438468363934 |
| repeat_metrics[1].avg_precision | 0.8190929641061305 |
| repeat_metrics[2].fold | 3 |
| repeat_metrics[2].roc_auc | 0.8562223120653943 |
| repeat_metrics[2].avg_precision | 0.7872020825969107 |
| repeat_metrics[3].fold | 4 |
| repeat_metrics[3].roc_auc | 0.8571145204726993 |
| repeat_metrics[3].avg_precision | 0.7874073678394984 |
| repeat_metrics[4].fold | 5 |
| repeat_metrics[4].roc_auc | 0.8553887616732159 |
| repeat_metrics[4].avg_precision | 0.7843032725669697 |
| oof_roc_auc | 0.8374996030904656 |
| oof_avg_precision | 0.7645209822181342 |
| oof_accuracy_at_0_5 | 0.7360313553914867 |
| oof_precision_at_0_5 | 0.6324679386925243 |
| oof_recall_at_0_5 | 0.8810457516339869 |
| oof_f1_at_0_5 | 0.7363437727603788 |
| best_oof_threshold_by_f1.threshold | 0.507 |
| best_oof_threshold_by_f1.accuracy | 0.7381277914501868 |
| best_oof_threshold_by_f1.precision | 0.6353033884948779 |
| best_oof_threshold_by_f1.recall | 0.8782135076252723 |
| best_oof_threshold_by_f1.f1 | 0.7372656607224508 |
| best_oof_threshold_by_f1.predicted_positive | 6345 |
| threshold_sweep_path | <project>/case_studies/case_08_transit_diagnostic_agent/results/agent9_threshold_sweep.csv |
| mission_oof_metrics.K2.n | 824 |
| mission_oof_metrics.K2.roc_auc | 0.8712592706937321 |
| mission_oof_metrics.K2.avg_precision | 0.9138367994382918 |
| mission_oof_metrics.K2.accuracy_at_0_5 | 0.8203883495145631 |
| mission_oof_metrics.K2.f1_at_0_5 | 0.8669064748201439 |
| mission_oof_metrics.Kepler.n | 7585 |
| mission_oof_metrics.Kepler.roc_auc | 0.8392481156156123 |
| mission_oof_metrics.Kepler.avg_precision | 0.7060426099412407 |
| mission_oof_metrics.Kepler.accuracy_at_0_5 | 0.7348714568226763 |
| mission_oof_metrics.Kepler.f1_at_0_5 | 0.704047093451067 |
| mission_oof_metrics.TESS.n | 2562 |
| mission_oof_metrics.TESS.roc_auc | 0.8406024019283687 |
| mission_oof_metrics.TESS.avg_precision | 0.8343954857892906 |
| mission_oof_metrics.TESS.accuracy_at_0_5 | 0.7123341139734582 |
| mission_oof_metrics.TESS.f1_at_0_5 | 0.7604809879753006 |
| pipeline_export_missing_rows | 5 |


## Case 08 Agent9 Artifact Coverage

| label | path | exists | rows | columns | size_mb |
| --- | --- | --- | --- | --- | --- |
| agent9_oof_predictions_optimized | case_studies/case_08_transit_diagnostic_agent/results/agent9_oof_predictions_optimized.csv | True | 10971 | 39 | 6.462752 |
| agent9_full_model_predictions_optimized | case_studies/case_08_transit_diagnostic_agent/results/agent9_full_model_predictions_optimized.csv | True | 10971 | 39 | 6.390322 |
| agent9_manifest | case_studies/case_08_transit_diagnostic_agent/results/agent9_manifest.csv | True | 10976 | 15 | 1.014043 |
| agent9_download_status | case_studies/case_08_transit_diagnostic_agent/results/agent9_download_status.csv | True | 24 | 4 | 0.003035 |


## Case 09 Reasoning Generation Status

| key | value |
| --- | --- |
| schema | <project>/case_studies/case_09_explainability_reasoning_graph/results/reasoning_graph_schema.json |
| rules | <project>/case_studies/case_09_explainability_reasoning_graph/results/reasoning_rules.md |
| sample_scores_found | True |
| runtime_label_access | False |
| score_source | <project>/case_studies/case_03_meta_ensemble/results/base_agent_test_scores.csv |
| sample_explanations | <project>/case_studies/case_09_explainability_reasoning_graph/results/sample_explanations.csv |


## Case 09 Explanation Artifact Coverage

| label | path | exists | rows | columns | size_mb |
| --- | --- | --- | --- | --- | --- |
| sample_explanations | case_studies/case_09_explainability_reasoning_graph/results/sample_explanations.csv | True | 50 | 6 | 0.078630 |


## Case 10 Best Agent Hyperparameters

| agent | display | model | split_strategy | grid | seeds_json | n_seeds | elapsed_seconds | params_json | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp | seed_mean_f1 | seed_std_f1 | seed_mean_roc_auc | seed_std_roc_auc | low_signal | role |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agent_1_orbital_periodicity | Orbital Periodicity | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 32.738000 | {"depth": 8, "iterations": 800, "l2_leaf_reg": 3, "learning_rate": 0.03} | 0.472853 | 0.795392 | 0.682040 | 0.862634 | 0.761780 | 0.883791 | 0.785947 | 0.138309 | 4593 | 1496 | 511 | 3209 | 0.760599 | 0.000750 | 0.883292 | 0.000291 | False | decision_evidence |
| agent_2_transit_photometry | Transit Photometry | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 20.494000 | {"depth": 8, "iterations": 500, "l2_leaf_reg": 6, "learning_rate": 0.015} | 0.475218 | 0.769090 | 0.633953 | 0.925538 | 0.752486 | 0.885907 | 0.798412 | 0.138122 | 4101 | 1988 | 277 | 3443 | 0.752366 | 0.000201 | 0.885812 | 0.000156 | False | decision_evidence |
| agent_3_host_star | Host Star | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 33.861000 | {"depth": 8, "iterations": 800, "l2_leaf_reg": 3, "learning_rate": 0.015} | 0.468567 | 0.759405 | 0.644558 | 0.815054 | 0.719848 | 0.843963 | 0.750110 | 0.160197 | 4417 | 1672 | 688 | 3032 | 0.719647 | 0.000933 | 0.843691 | 0.000371 | False | decision_evidence |
| agent_4_planet_plausibility | Planet Plausibility | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 30.001000 | {"depth": 8, "iterations": 800, "l2_leaf_reg": 3, "learning_rate": 0.015} | 0.474043 | 0.800387 | 0.680755 | 0.891935 | 0.772167 | 0.884887 | 0.781496 | 0.136900 | 4533 | 1556 | 402 | 3318 | 0.771824 | 0.000737 | 0.884794 | 0.000056 | False | decision_evidence |
| agent_5_contamination | Contamination | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 21.894000 | {"depth": 8, "iterations": 500, "l2_leaf_reg": 6, "learning_rate": 0.015} | 0.367267 | 0.513100 | 0.433198 | 0.920430 | 0.589126 | 0.674342 | 0.571465 | 0.220243 | 1609 | 4480 | 296 | 3424 | 0.590081 | 0.000675 | 0.673985 | 0.000466 | True | decision_evidence |
| agent_6_multi_system | Multi-System | random_forest | GroupKFold | paper | [42, 123, 2026] | 3 | 49.185000 | {"max_depth": null, "max_features": "sqrt", "min_samples_leaf": 4, "n_estimators": 1200} | 0.398307 | 0.379244 | 0.379244 | 1.000000 | 0.549930 | 0.656302 | 0.591126 | 0.209417 | 0 | 6089 | 0 | 3720 | 0.549930 | 0.000000 | 0.656302 | 0.000000 | False | multiplicity_evidence |
| agent_7_signal_quality | Signal Quality | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 20.631000 | {"depth": 6, "iterations": 800, "l2_leaf_reg": 3, "learning_rate": 0.015} | 0.470274 | 0.713834 | 0.585728 | 0.838441 | 0.689663 | 0.801535 | 0.660942 | 0.182389 | 3883 | 2206 | 601 | 3119 | 0.689296 | 0.000673 | 0.801464 | 0.000151 | False | decision_evidence |
| agent_8_false_positive | False-Positive Control | logistic_regression | GroupKFold | paper | [42, 123, 2026] | 3 | 0.258000 | {"C": 0.25, "penalty": "l2"} | 0.622171 | 0.723315 | 0.578668 | 0.994624 | 0.731659 | 0.796189 | 0.604094 | 0.167122 | 3395 | 2694 | 20 | 3700 | 0.731659 | 0.000000 | 0.796189 | 0.000000 | False | false_positive_risk_evidence |


## Case 10 Top Agent Tuning Trials

| agent | display | model | split_strategy | grid | seeds_json | n_seeds | elapsed_seconds | params_json | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp | seed_mean_f1 | seed_std_f1 | seed_mean_roc_auc | seed_std_roc_auc | low_signal | role |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agent_2_transit_photometry | Transit Photometry | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 20.494000 | {"depth": 8, "iterations": 500, "l2_leaf_reg": 6, "learning_rate": 0.015} | 0.475218 | 0.769090 | 0.633953 | 0.925538 | 0.752486 | 0.885907 | 0.798412 | 0.138122 | 4101 | 1988 | 277 | 3443 | 0.752366 | 0.000201 | 0.885812 | 0.000156 | False | decision_evidence |
| agent_2_transit_photometry | Transit Photometry | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 33.342000 | {"depth": 8, "iterations": 800, "l2_leaf_reg": 3, "learning_rate": 0.015} | 0.456464 | 0.770415 | 0.634088 | 0.933065 | 0.755058 | 0.885875 | 0.797567 | 0.137637 | 4086 | 2003 | 249 | 3471 | 0.754711 | 0.000241 | 0.885805 | 0.000102 | False | decision_evidence |
| agent_2_transit_photometry | Transit Photometry | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 22.709000 | {"depth": 6, "iterations": 800, "l2_leaf_reg": 3, "learning_rate": 0.015} | 0.471556 | 0.768886 | 0.632791 | 0.930645 | 0.753346 | 0.885638 | 0.796679 | 0.137979 | 4080 | 2009 | 258 | 3462 | 0.753322 | 0.000457 | 0.885571 | 0.000098 | False | decision_evidence |
| agent_4_planet_plausibility | Planet Plausibility | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 30.001000 | {"depth": 8, "iterations": 800, "l2_leaf_reg": 3, "learning_rate": 0.015} | 0.474043 | 0.800387 | 0.680755 | 0.891935 | 0.772167 | 0.884887 | 0.781496 | 0.136900 | 4533 | 1556 | 402 | 3318 | 0.771824 | 0.000737 | 0.884794 | 0.000056 | False | decision_evidence |
| agent_4_planet_plausibility | Planet Plausibility | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 14.216000 | {"depth": 6, "iterations": 500, "l2_leaf_reg": 6, "learning_rate": 0.03} | 0.493918 | 0.802222 | 0.685185 | 0.885215 | 0.772461 | 0.884682 | 0.780339 | 0.137198 | 4576 | 1513 | 427 | 3293 | 0.772308 | 0.000668 | 0.884532 | 0.000035 | False | decision_evidence |
| agent_4_planet_plausibility | Planet Plausibility | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 14.315000 | {"depth": 6, "iterations": 500, "l2_leaf_reg": 3, "learning_rate": 0.03} | 0.490477 | 0.801917 | 0.684681 | 0.885484 | 0.772242 | 0.884475 | 0.780309 | 0.137198 | 4572 | 1517 | 426 | 3294 | 0.771901 | 0.000575 | 0.884323 | 0.000087 | False | decision_evidence |
| agent_1_orbital_periodicity | Orbital Periodicity | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 32.738000 | {"depth": 8, "iterations": 800, "l2_leaf_reg": 3, "learning_rate": 0.03} | 0.472853 | 0.795392 | 0.682040 | 0.862634 | 0.761780 | 0.883791 | 0.785947 | 0.138309 | 4593 | 1496 | 511 | 3209 | 0.760599 | 0.000750 | 0.883292 | 0.000291 | False | decision_evidence |
| agent_1_orbital_periodicity | Orbital Periodicity | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 32.690000 | {"depth": 8, "iterations": 800, "l2_leaf_reg": 6, "learning_rate": 0.03} | 0.471482 | 0.792639 | 0.678074 | 0.862903 | 0.759404 | 0.883710 | 0.787265 | 0.138690 | 4565 | 1524 | 510 | 3210 | 0.758775 | 0.001201 | 0.883319 | 0.000070 | False | decision_evidence |
| agent_1_orbital_periodicity | Orbital Periodicity | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 20.242000 | {"depth": 8, "iterations": 500, "l2_leaf_reg": 1, "learning_rate": 0.03} | 0.505009 | 0.795392 | 0.686155 | 0.848656 | 0.758803 | 0.883681 | 0.786472 | 0.138998 | 4645 | 1444 | 563 | 3157 | 0.758592 | 0.001133 | 0.883086 | 0.000316 | False | decision_evidence |
| agent_3_host_star | Host Star | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 33.861000 | {"depth": 8, "iterations": 800, "l2_leaf_reg": 3, "learning_rate": 0.015} | 0.468567 | 0.759405 | 0.644558 | 0.815054 | 0.719848 | 0.843963 | 0.750110 | 0.160197 | 4417 | 1672 | 688 | 3032 | 0.719647 | 0.000933 | 0.843691 | 0.000371 | False | decision_evidence |
| agent_3_host_star | Host Star | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 53.077000 | {"depth": 8, "iterations": 1100, "l2_leaf_reg": 6, "learning_rate": 0.015} | 0.482434 | 0.763992 | 0.654430 | 0.800269 | 0.720039 | 0.843576 | 0.749252 | 0.160092 | 4517 | 1572 | 743 | 2977 | 0.719535 | 0.001291 | 0.843333 | 0.000088 | False | decision_evidence |
| agent_3_host_star | Host Star | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 14.788000 | {"depth": 6, "iterations": 500, "l2_leaf_reg": 3, "learning_rate": 0.03} | 0.471781 | 0.761036 | 0.646633 | 0.815591 | 0.721350 | 0.843575 | 0.750396 | 0.160880 | 4431 | 1658 | 686 | 3034 | 0.720889 | 0.000573 | 0.843189 | 0.000116 | False | decision_evidence |
| agent_7_signal_quality | Signal Quality | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 20.631000 | {"depth": 6, "iterations": 800, "l2_leaf_reg": 3, "learning_rate": 0.015} | 0.470274 | 0.713834 | 0.585728 | 0.838441 | 0.689663 | 0.801535 | 0.660942 | 0.182389 | 3883 | 2206 | 601 | 3119 | 0.689296 | 0.000673 | 0.801464 | 0.000151 | False | decision_evidence |
| agent_7_signal_quality | Signal Quality | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 11.005000 | {"depth": 4, "iterations": 500, "l2_leaf_reg": 3, "learning_rate": 0.03} | 0.484414 | 0.715363 | 0.588179 | 0.831989 | 0.689156 | 0.801472 | 0.660010 | 0.182433 | 3922 | 2167 | 625 | 3095 | 0.689703 | 0.000973 | 0.801340 | 0.000261 | False | decision_evidence |
| agent_7_signal_quality | Signal Quality | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 11.190000 | {"depth": 4, "iterations": 500, "l2_leaf_reg": 6, "learning_rate": 0.03} | 0.470616 | 0.712305 | 0.583706 | 0.841667 | 0.689344 | 0.801296 | 0.660325 | 0.182503 | 3856 | 2233 | 589 | 3131 | 0.689949 | 0.000935 | 0.801161 | 0.000299 | False | decision_evidence |
| agent_8_false_positive | False-Positive Control | logistic_regression | GroupKFold | paper | [42, 123, 2026] | 3 | 0.258000 | {"C": 0.25, "penalty": "l2"} | 0.622171 | 0.723315 | 0.578668 | 0.994624 | 0.731659 | 0.796189 | 0.604094 | 0.167122 | 3395 | 2694 | 20 | 3700 | 0.731659 | 0.000000 | 0.796189 | 0.000000 | False | false_positive_risk_evidence |
| agent_8_false_positive | False-Positive Control | logistic_regression | GroupKFold | paper | [42, 123, 2026] | 3 | 0.261000 | {"C": 16.0, "penalty": "l2"} | 0.622220 | 0.723315 | 0.578668 | 0.994624 | 0.731659 | 0.796184 | 0.604080 | 0.167266 | 3395 | 2694 | 20 | 3700 | 0.731659 | 0.000000 | 0.796184 | 0.000000 | False | false_positive_risk_evidence |
| agent_8_false_positive | False-Positive Control | logistic_regression | GroupKFold | paper | [42, 123, 2026] | 3 | 0.258000 | {"C": 0.1, "penalty": "l2"} | 0.622422 | 0.723315 | 0.578668 | 0.994624 | 0.731659 | 0.796183 | 0.604082 | 0.166947 | 3395 | 2694 | 20 | 3700 | 0.731659 | 0.000000 | 0.796183 | 0.000000 | False | false_positive_risk_evidence |
| agent_5_contamination | Contamination | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 21.894000 | {"depth": 8, "iterations": 500, "l2_leaf_reg": 6, "learning_rate": 0.015} | 0.367267 | 0.513100 | 0.433198 | 0.920430 | 0.589126 | 0.674342 | 0.571465 | 0.220243 | 1609 | 4480 | 296 | 3424 | 0.590081 | 0.000675 | 0.673985 | 0.000466 | True | decision_evidence |
| agent_5_contamination | Contamination | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 12.108000 | {"depth": 4, "iterations": 500, "l2_leaf_reg": 6, "learning_rate": 0.03} | 0.394223 | 0.524314 | 0.438073 | 0.899462 | 0.589188 | 0.673926 | 0.571231 | 0.220889 | 1797 | 4292 | 374 | 3346 | 0.588880 | 0.001062 | 0.673438 | 0.001560 | True | decision_evidence |
| agent_5_contamination | Contamination | catboost | GroupKFold | paper | [42, 123, 2026] | 3 | 33.552000 | {"depth": 8, "iterations": 800, "l2_leaf_reg": 3, "learning_rate": 0.015} | 0.377723 | 0.539199 | 0.445295 | 0.875269 | 0.590283 | 0.673754 | 0.570510 | 0.219092 | 2033 | 4056 | 464 | 3256 | 0.590566 | 0.001440 | 0.673351 | 0.000661 | True | decision_evidence |
| agent_6_multi_system | Multi-System | random_forest | GroupKFold | paper | [42, 123, 2026] | 3 | 49.185000 | {"max_depth": null, "max_features": "sqrt", "min_samples_leaf": 4, "n_estimators": 1200} | 0.398307 | 0.379244 | 0.379244 | 1.000000 | 0.549930 | 0.656302 | 0.591126 | 0.209417 | 0 | 6089 | 0 | 3720 | 0.549930 | 0.000000 | 0.656302 | 0.000000 | False | multiplicity_evidence |
| agent_6_multi_system | Multi-System | random_forest | GroupKFold | paper | [42, 123, 2026] | 3 | 17.378000 | {"max_depth": null, "max_features": "log2", "min_samples_leaf": 1, "n_estimators": 400} | 0.398184 | 0.379244 | 0.379244 | 1.000000 | 0.549930 | 0.656302 | 0.591126 | 0.209409 | 0 | 6089 | 0 | 3720 | 0.549930 | 0.000000 | 0.656162 | 0.000197 | False | multiplicity_evidence |
| agent_6_multi_system | Multi-System | random_forest | GroupKFold | paper | [42, 123, 2026] | 3 | 17.250000 | {"max_depth": null, "max_features": "log2", "min_samples_leaf": 2, "n_estimators": 400} | 0.398184 | 0.379244 | 0.379244 | 1.000000 | 0.549930 | 0.656302 | 0.591126 | 0.209409 | 0 | 6089 | 0 | 3720 | 0.549930 | 0.000000 | 0.656162 | 0.000197 | False | multiplicity_evidence |


## Case 11 Best Meta Hyperparameters

| model | feature_set | split_strategy | grid | seeds_json | n_seeds | elapsed_seconds | params_json | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp | seed_mean_f1 | seed_std_f1 | seed_mean_roc_auc | seed_std_roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm_meta | all | GroupKFold | paper | [42, 123, 2026] | 3 | 24.744000 | {"colsample_bytree": 0.8, "learning_rate": 0.015, "max_depth": 5, "min_child_samples": 10, "n_estimators": 1000, "num_leaves": 15, "reg_alpha": 0.05, "reg_lambda": 0.1, "subsample": 1.0} | 0.545729 | 0.930880 | 0.883897 | 0.941398 | 0.911742 | 0.977232 | 0.957332 | 0.054037 | 5629 | 460 | 218 | 3502 | 0.911452 | 0.000308 | 0.977196 | 0.000033 |
| extra_trees_meta | all | GroupKFold | paper | [42, 123, 2026] | 3 | 10.536000 | {"max_depth": null, "max_features": "log2", "min_samples_leaf": 2, "n_estimators": 500} | 0.537633 | 0.930166 | 0.889402 | 0.931720 | 0.910070 | 0.978355 | 0.957239 | 0.053047 | 5658 | 431 | 254 | 3466 | 0.910347 | 0.000639 | 0.978304 | 0.000088 |
| lightgbm_meta | all_derived | GroupKFold | paper | [42, 123, 2026] | 3 | 14.876000 | {"colsample_bytree": 0.9, "learning_rate": 0.015, "max_depth": 5, "min_child_samples": 40, "n_estimators": 400, "num_leaves": 31, "reg_alpha": 0.05, "reg_lambda": 0.5, "subsample": 0.9} | 0.476859 | 0.928433 | 0.869491 | 0.954570 | 0.910046 | 0.976882 | 0.954824 | 0.054449 | 5556 | 533 | 169 | 3551 | 0.909988 | 0.000195 | 0.976855 | 0.000049 |
| lightgbm_meta | no5 | GroupKFold | paper | [42, 123, 2026] | 3 | 7.980000 | {"colsample_bytree": 0.8, "learning_rate": 0.04, "max_depth": 2, "min_child_samples": 10, "n_estimators": 1000, "num_leaves": 7, "reg_alpha": 0.05, "reg_lambda": 0.0, "subsample": 1.0} | 0.559969 | 0.929351 | 0.880181 | 0.941935 | 0.910012 | 0.976707 | 0.955673 | 0.055589 | 5612 | 477 | 216 | 3504 | 0.909352 | 0.001151 | 0.976640 | 0.000089 |
| extra_trees_meta | all_derived | GroupKFold | paper | [42, 123, 2026] | 3 | 26.190000 | {"max_depth": 12, "max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 1300} | 0.497743 | 0.928535 | 0.874659 | 0.947312 | 0.909537 | 0.977448 | 0.956309 | 0.053819 | 5584 | 505 | 196 | 3524 | 0.909177 | 0.000136 | 0.977429 | 0.000032 |
| extra_trees_meta | no5 | GroupKFold | paper | [42, 123, 2026] | 3 | 25.575000 | {"max_depth": null, "max_features": "sqrt", "min_samples_leaf": 8, "n_estimators": 1300} | 0.546292 | 0.928535 | 0.875217 | 0.946505 | 0.909467 | 0.976713 | 0.953504 | 0.057657 | 5587 | 502 | 199 | 3521 | 0.909138 | 0.000202 | 0.976704 | 0.000010 |
| lightgbm_meta | no5_derived | GroupKFold | paper | [42, 123, 2026] | 3 | 11.096000 | {"colsample_bytree": 0.9, "learning_rate": 0.015, "max_depth": 5, "min_child_samples": 80, "n_estimators": 400, "num_leaves": 15, "reg_alpha": 0.0, "reg_lambda": 0.1, "subsample": 1.0} | 0.538342 | 0.928433 | 0.875560 | 0.945699 | 0.909279 | 0.976265 | 0.953938 | 0.055367 | 5589 | 500 | 202 | 3518 | 0.909083 | 0.000270 | 0.976249 | 0.000056 |
| extra_trees_meta | no5_derived | GroupKFold | paper | [42, 123, 2026] | 3 | 18.211000 | {"max_depth": 12, "max_features": "sqrt", "min_samples_leaf": 4, "n_estimators": 900} | 0.522491 | 0.928127 | 0.873977 | 0.947043 | 0.909044 | 0.976921 | 0.954638 | 0.054900 | 5581 | 508 | 197 | 3523 | 0.908989 | 0.000115 | 0.976917 | 0.000030 |


## Case 11 Top Meta Tuning Trials

| model | feature_set | split_strategy | grid | seeds_json | n_seeds | elapsed_seconds | params_json | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp | seed_mean_f1 | seed_std_f1 | seed_mean_roc_auc | seed_std_roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| extra_trees_meta | all | GroupKFold | paper | [42, 123, 2026] | 3 | 10.536000 | {"max_depth": null, "max_features": "log2", "min_samples_leaf": 2, "n_estimators": 500} | 0.537633 | 0.930166 | 0.889402 | 0.931720 | 0.910070 | 0.978355 | 0.957239 | 0.053047 | 5658 | 431 | 254 | 3466 | 0.910347 | 0.000639 | 0.978304 | 0.000088 |
| extra_trees_meta | all | GroupKFold | paper | [42, 123, 2026] | 3 | 26.135000 | {"max_depth": null, "max_features": "log2", "min_samples_leaf": 4, "n_estimators": 1300} | 0.581128 | 0.930166 | 0.892423 | 0.927688 | 0.909714 | 0.978200 | 0.957291 | 0.054216 | 5673 | 416 | 269 | 3451 | 0.909861 | 0.000222 | 0.978192 | 0.000011 |
| extra_trees_meta | all | GroupKFold | paper | [42, 123, 2026] | 3 | 26.443000 | {"max_depth": 12, "max_features": null, "min_samples_leaf": 4, "n_estimators": 1300} | 0.546936 | 0.928535 | 0.881476 | 0.937634 | 0.908688 | 0.978002 | 0.958152 | 0.054020 | 5620 | 469 | 232 | 3488 | 0.908900 | 0.000279 | 0.977993 | 0.000028 |
| extra_trees_meta | all | GroupKFold | paper | [42, 123, 2026] | 3 | 18.044000 | {"max_depth": 12, "max_features": "sqrt", "min_samples_leaf": 2, "n_estimators": 900} | 0.621575 | 0.930472 | 0.897228 | 0.922312 | 0.909597 | 0.977979 | 0.956670 | 0.054532 | 5696 | 393 | 289 | 3431 | 0.909449 | 0.000131 | 0.977962 | 0.000056 |
| extra_trees_meta | all | GroupKFold | paper | [42, 123, 2026] | 3 | 18.118000 | {"max_depth": 12, "max_features": "log2", "min_samples_leaf": 2, "n_estimators": 900} | 0.621575 | 0.930472 | 0.897228 | 0.922312 | 0.909597 | 0.977979 | 0.956670 | 0.054532 | 5696 | 393 | 289 | 3431 | 0.909449 | 0.000131 | 0.977962 | 0.000056 |
| extra_trees_meta | all_derived | GroupKFold | paper | [42, 123, 2026] | 3 | 10.660000 | {"max_depth": 8, "max_features": null, "min_samples_leaf": 4, "n_estimators": 500} | 0.538949 | 0.928127 | 0.876217 | 0.943817 | 0.908761 | 0.977971 | 0.957813 | 0.053825 | 5593 | 496 | 209 | 3511 | 0.908863 | 0.000231 | 0.977960 | 0.000032 |
| extra_trees_meta | all | GroupKFold | paper | [42, 123, 2026] | 3 | 26.903000 | {"max_depth": null, "max_features": "log2", "min_samples_leaf": 1, "n_estimators": 1300} | 0.422564 | 0.928739 | 0.878477 | 0.942473 | 0.909350 | 0.977960 | 0.956917 | 0.053202 | 5604 | 485 | 214 | 3506 | 0.909202 | 0.000127 | 0.977914 | 0.000070 |
| extra_trees_meta | all | GroupKFold | paper | [42, 123, 2026] | 3 | 10.291000 | {"max_depth": 12, "max_features": "sqrt", "min_samples_leaf": 2, "n_estimators": 500} | 0.619047 | 0.930574 | 0.896633 | 0.923387 | 0.909813 | 0.977952 | 0.956457 | 0.054557 | 5693 | 396 | 285 | 3435 | 0.909712 | 0.000218 | 0.977926 | 0.000062 |
| extra_trees_meta | all | GroupKFold | paper | [42, 123, 2026] | 3 | 10.644000 | {"max_depth": null, "max_features": "log2", "min_samples_leaf": 1, "n_estimators": 500} | 0.508667 | 0.930370 | 0.897409 | 0.921774 | 0.909428 | 0.977891 | 0.956349 | 0.053271 | 5697 | 392 | 291 | 3429 | 0.909471 | 0.000235 | 0.977777 | 0.000032 |
| extra_trees_meta | all | GroupKFold | paper | [42, 123, 2026] | 3 | 25.860000 | {"max_depth": 12, "max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 1300} | 0.553708 | 0.928637 | 0.881892 | 0.937366 | 0.908783 | 0.977869 | 0.956659 | 0.054272 | 5622 | 467 | 233 | 3487 | 0.908786 | 0.000175 | 0.977851 | 0.000029 |
| extra_trees_meta | all | GroupKFold | paper | [42, 123, 2026] | 3 | 18.086000 | {"max_depth": 12, "max_features": "sqrt", "min_samples_leaf": 4, "n_estimators": 900} | 0.619813 | 0.929962 | 0.895437 | 0.923118 | 0.909067 | 0.977821 | 0.956383 | 0.055273 | 5688 | 401 | 286 | 3434 | 0.909153 | 0.000179 | 0.977815 | 0.000037 |
| extra_trees_meta | all_derived | GroupKFold | paper | [42, 123, 2026] | 3 | 18.788000 | {"max_depth": 8, "max_features": null, "min_samples_leaf": 1, "n_estimators": 900} | 0.578556 | 0.928025 | 0.882682 | 0.934409 | 0.907809 | 0.977812 | 0.957277 | 0.053910 | 5627 | 462 | 244 | 3476 | 0.908020 | 0.000272 | 0.977804 | 0.000012 |
| extra_trees_meta | all_derived | GroupKFold | paper | [42, 123, 2026] | 3 | 27.742000 | {"max_depth": 12, "max_features": null, "min_samples_leaf": 4, "n_estimators": 1300} | 0.603114 | 0.929453 | 0.898211 | 0.918011 | 0.908003 | 0.977789 | 0.957498 | 0.053344 | 5702 | 387 | 305 | 3415 | 0.908039 | 0.000095 | 0.977779 | 0.000028 |
| extra_trees_meta | all | GroupKFold | paper | [42, 123, 2026] | 3 | 10.761000 | {"max_depth": null, "max_features": null, "min_samples_leaf": 4, "n_estimators": 500} | 0.529788 | 0.929351 | 0.883650 | 0.937097 | 0.909589 | 0.977754 | 0.956947 | 0.053837 | 5630 | 459 | 234 | 3486 | 0.909827 | 0.000019 | 0.977721 | 0.000057 |
| extra_trees_meta | all_derived | GroupKFold | paper | [42, 123, 2026] | 3 | 26.421000 | {"max_depth": null, "max_features": "log2", "min_samples_leaf": 4, "n_estimators": 1300} | 0.474852 | 0.927923 | 0.869512 | 0.952957 | 0.909324 | 0.977709 | 0.956802 | 0.053874 | 5557 | 532 | 175 | 3545 | 0.909460 | 0.000195 | 0.977702 | 0.000033 |
| extra_trees_meta | all_derived | GroupKFold | paper | [42, 123, 2026] | 3 | 18.290000 | {"max_depth": 12, "max_features": "sqrt", "min_samples_leaf": 4, "n_estimators": 900} | 0.503057 | 0.927821 | 0.870936 | 0.950538 | 0.908997 | 0.977688 | 0.956895 | 0.054371 | 5565 | 524 | 184 | 3536 | 0.909138 | 0.000139 | 0.977674 | 0.000021 |
| extra_trees_meta | all | GroupKFold | paper | [42, 123, 2026] | 3 | 25.714000 | {"max_depth": null, "max_features": "sqrt", "min_samples_leaf": 8, "n_estimators": 1300} | 0.533504 | 0.928637 | 0.874504 | 0.947849 | 0.909701 | 0.977673 | 0.956442 | 0.055818 | 5583 | 506 | 194 | 3526 | 0.909389 | 0.000080 | 0.977665 | 0.000047 |
| extra_trees_meta | all_derived | GroupKFold | paper | [42, 123, 2026] | 3 | 18.291000 | {"max_depth": 12, "max_features": "sqrt", "min_samples_leaf": 2, "n_estimators": 900} | 0.515508 | 0.928433 | 0.875373 | 0.945968 | 0.909302 | 0.977668 | 0.956715 | 0.053924 | 5588 | 501 | 201 | 3519 | 0.909404 | 0.000305 | 0.977642 | 0.000031 |
| extra_trees_meta | all_derived | GroupKFold | paper | [42, 123, 2026] | 3 | 18.329000 | {"max_depth": 12, "max_features": "log2", "min_samples_leaf": 2, "n_estimators": 900} | 0.515508 | 0.928433 | 0.875373 | 0.945968 | 0.909302 | 0.977668 | 0.956715 | 0.053924 | 5588 | 501 | 201 | 3519 | 0.909404 | 0.000305 | 0.977642 | 0.000031 |
| extra_trees_meta | all_derived | GroupKFold | paper | [42, 123, 2026] | 3 | 10.484000 | {"max_depth": 12, "max_features": "sqrt", "min_samples_leaf": 2, "n_estimators": 500} | 0.508558 | 0.928433 | 0.874256 | 0.947581 | 0.909443 | 0.977667 | 0.956733 | 0.053924 | 5582 | 507 | 195 | 3525 | 0.909339 | 0.000463 | 0.977636 | 0.000049 |


## Case 12 Baseline Comparison

| system | model | strategy | accuracy | precision | recall | f1 | roc_auc | brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| case_12_tuned_final | lightgbm_meta_all_oof | best_f1 | 0.930880 | 0.883897 | 0.941398 | 0.911742 | 0.977232 | 0.054037 |
| pipeline_2_current | lightgbm_meta | best_f1_oof | 0.928025 | 0.883071 | 0.933871 | 0.907761 | 0.974396 | 0.056688 |


## Case 12 Final Threshold Best Rows

| score_column | strategy | threshold_policy | thresholds_json | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | ece | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm_meta_all_oof | mission_best_f1 | per_mission | {"Kepler": 0.5447814228494888, "TESS": 0.5457294677502006} |  | 0.930982 | 0.883926 | 0.941667 | 0.911883 | 0.977232 | 0.957332 | 0.054037 | 0.019974 | 5629 | 460 | 217 | 3503 |
| mean_best_meta_oof | mission_best_f1 | per_mission | {"Kepler": 0.5154914003230335, "TESS": 0.4776786737181203} |  | 0.930268 | 0.876488 | 0.950000 | 0.911765 | 0.978595 | 0.958466 | 0.052613 | 0.015504 | 5591 | 498 | 186 | 3534 |
| lightgbm_meta_all_oof | best_f1 | global |  | 0.545729 | 0.930880 | 0.883897 | 0.941398 | 0.911742 | 0.977232 | 0.957332 | 0.054037 | 0.019974 | 5629 | 460 | 218 | 3502 |
| lightgbm_meta_all_oof | youden_j | global |  | 0.545729 | 0.930880 | 0.883897 | 0.941398 | 0.911742 | 0.977232 | 0.957332 | 0.054037 | 0.019974 | 5629 | 460 | 218 | 3502 |
| mean_best_meta_oof | best_f1 | global |  | 0.515442 | 0.930574 | 0.881496 | 0.943817 | 0.911593 | 0.978595 | 0.958466 | 0.052613 | 0.015504 | 5617 | 472 | 209 | 3511 |
| mean_best_meta_oof | youden_j | global |  | 0.476232 | 0.929758 | 0.874105 | 0.951882 | 0.911337 | 0.978595 | 0.958466 | 0.052613 | 0.015504 | 5579 | 510 | 179 | 3541 |
| extra_trees_meta_all_oof | mission_best_f1 | per_mission | {"Kepler": 0.5207129158716087, "TESS": 0.5376330389948872} |  | 0.930778 | 0.888974 | 0.934140 | 0.910998 | 0.978355 | 0.957239 | 0.053047 | 0.017677 | 5655 | 434 | 245 | 3475 |
| lightgbm_meta_all_derived_oof | mission_best_f1 | per_mission | {"Kepler": 0.4768589680269073, "TESS": 0.5044966144507571} |  | 0.929249 | 0.873028 | 0.951882 | 0.910751 | 0.976882 | 0.954824 | 0.054449 | 0.020278 | 5574 | 515 | 179 | 3541 |
| lightgbm_meta_no5_oof | mission_best_f1 | per_mission | {"Kepler": 0.6431085574857168, "TESS": 0.55996874516534} |  | 0.929860 | 0.883409 | 0.938978 | 0.910347 | 0.976707 | 0.955673 | 0.055589 | 0.021894 | 5628 | 461 | 227 | 3493 |
| extra_trees_meta_all_oof | best_f1 | global |  | 0.537633 | 0.930166 | 0.889402 | 0.931720 | 0.910070 | 0.978355 | 0.957239 | 0.053047 | 0.017677 | 5658 | 431 | 254 | 3466 |
| lightgbm_meta_all_derived_oof | best_f1 | global |  | 0.476859 | 0.928433 | 0.869491 | 0.954570 | 0.910046 | 0.976882 | 0.954824 | 0.054449 | 0.020278 | 5556 | 533 | 169 | 3551 |
| lightgbm_meta_all_derived_oof | youden_j | global |  | 0.476859 | 0.928433 | 0.869491 | 0.954570 | 0.910046 | 0.976882 | 0.954824 | 0.054449 | 0.020278 | 5556 | 533 | 169 | 3551 |
| lightgbm_meta_no5_oof | best_f1 | global |  | 0.559969 | 0.929351 | 0.880181 | 0.941935 | 0.910012 | 0.976707 | 0.955673 | 0.055589 | 0.021894 | 5612 | 477 | 216 | 3504 |
| lightgbm_meta_no5_oof | youden_j | global |  | 0.559969 | 0.929351 | 0.880181 | 0.941935 | 0.910012 | 0.976707 | 0.955673 | 0.055589 | 0.021894 | 5612 | 477 | 216 | 3504 |
| extra_trees_meta_all_derived_oof | mission_best_f1 | per_mission | {"Kepler": 0.4961750330683472, "TESS": 0.4983638704529924} |  | 0.928637 | 0.874690 | 0.947581 | 0.909677 | 0.977448 | 0.956309 | 0.053819 | 0.015472 | 5584 | 505 | 195 | 3525 |
| extra_trees_meta_no5_oof | mission_best_f1 | per_mission | {"Kepler": 0.5431981433473928, "TESS": 0.5463368041914659} |  | 0.928637 | 0.875062 | 0.947043 | 0.909631 | 0.976713 | 0.953504 | 0.057657 | 0.036341 | 5586 | 503 | 197 | 3523 |
| extra_trees_meta_all_oof | default_0_5 | global |  | 0.500000 | 0.928943 | 0.879297 | 0.941935 | 0.909539 | 0.978355 | 0.957239 | 0.053047 | 0.017677 | 5608 | 481 | 216 | 3504 |
| extra_trees_meta_all_derived_oof | best_f1 | global |  | 0.497743 | 0.928535 | 0.874659 | 0.947312 | 0.909537 | 0.977448 | 0.956309 | 0.053819 | 0.015472 | 5584 | 505 | 196 | 3524 |
| lightgbm_meta_no5_derived_oof | mission_best_f1 | per_mission | {"Kepler": 0.5078193682669135, "TESS": 0.5383415197977582} |  | 0.928535 | 0.874659 | 0.947312 | 0.909537 | 0.976265 | 0.953938 | 0.055367 | 0.022126 | 5584 | 505 | 196 | 3524 |
| extra_trees_meta_no5_oof | best_f1 | global |  | 0.546292 | 0.928535 | 0.875217 | 0.946505 | 0.909467 | 0.976713 | 0.953504 | 0.057657 | 0.036341 | 5587 | 502 | 199 | 3521 |
| extra_trees_meta_all_derived_oof | youden_j | global |  | 0.489532 | 0.928331 | 0.873114 | 0.948925 | 0.909442 | 0.977448 | 0.956309 | 0.053819 | 0.015472 | 5576 | 513 | 190 | 3530 |
| extra_trees_meta_no5_derived_oof | mission_best_f1 | per_mission | {"Kepler": 0.4788174250734129, "TESS": 0.5150273844392902} |  | 0.928127 | 0.871397 | 0.950806 | 0.909371 | 0.976921 | 0.954638 | 0.054900 | 0.021937 | 5567 | 522 | 183 | 3537 |
| extra_trees_meta_no5_oof | youden_j | global |  | 0.543063 | 0.928331 | 0.874039 | 0.947581 | 0.909325 | 0.976713 | 0.953504 | 0.057657 | 0.036341 | 5581 | 508 | 195 | 3525 |
| lightgbm_meta_no5_derived_oof | best_f1 | global |  | 0.538342 | 0.928433 | 0.875560 | 0.945699 | 0.909279 | 0.976265 | 0.953938 | 0.055367 | 0.022126 | 5589 | 500 | 202 | 3518 |
| lightgbm_meta_no5_derived_oof | youden_j | global |  | 0.538342 | 0.928433 | 0.875560 | 0.945699 | 0.909279 | 0.976265 | 0.953938 | 0.055367 | 0.022126 | 5589 | 500 | 202 | 3518 |
| extra_trees_meta_no5_derived_oof | best_f1 | global |  | 0.522491 | 0.928127 | 0.873977 | 0.947043 | 0.909044 | 0.976921 | 0.954638 | 0.054900 | 0.021937 | 5581 | 508 | 197 | 3523 |
| extra_trees_meta_no5_derived_oof | default_0_5 | global |  | 0.500000 | 0.927108 | 0.869801 | 0.950000 | 0.908133 | 0.976921 | 0.954638 | 0.054900 | 0.021937 | 5560 | 529 | 186 | 3534 |


## Case 12 Per Mission Final Metrics

| source_mission | n | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | ece | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Kepler | 7366 | 0.545729 | 0.966875 | 0.938703 | 0.964473 | 0.951414 | 0.987950 | 0.971220 | 0.028942 | 0.011403 | 4733 | 156 | 88 | 2389 |
| TESS | 2443 | 0.545729 | 0.822350 | 0.785462 | 0.895414 | 0.836842 | 0.902438 | 0.900192 | 0.129703 | 0.056198 | 896 | 304 | 130 | 1113 |


## Case 12 Bootstrap Confidence Intervals

| metric | mean | std | ci_low_2_5 | ci_high_97_5 | iterations |
| --- | --- | --- | --- | --- | --- |
| accuracy | 0.930823 | 0.002521 | 0.925884 | 0.935875 | 2000 |
| precision | 0.883860 | 0.004954 | 0.874105 | 0.893618 | 2000 |
| recall | 0.941312 | 0.003931 | 0.933206 | 0.949004 | 2000 |
| f1 | 0.911672 | 0.003327 | 0.905191 | 0.918419 | 2000 |
| roc_auc | 0.977188 | 0.001280 | 0.974741 | 0.979614 | 2000 |
| avg_precision | 0.957279 | 0.003020 | 0.951109 | 0.963018 | 2000 |
| brier | 0.054079 | 0.001686 | 0.050759 | 0.057321 | 2000 |
| ece | 0.020838 | 0.002116 | 0.016566 | 0.024994 | 2000 |


## Case 13 and Case 15 Result Presence

| case | result_files |
| --- | --- |
| case_13_external_diagnostic_availability | 1 |
| case_15_centroid_tpf_agent | 1 |


## Case 16 Agent9 CUDA Experiment Summary

| experiment | architecture | view_transform | augment | repeat_count | n_downloaded | roc_auc | avg_precision | accuracy_at_0_5 | precision_at_0_5 | recall_at_0_5 | f1_at_0_5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agent9_baseline_signal | baseline | signal | True | 1 | 10971 | 0.885115 | 0.822222 | 0.809498 | 0.731567 | 0.860349 | 0.790749 |
| agent9_residual_centered | residual_multiview | centered | True | 1 | 10971 | 0.850871 | 0.776504 | 0.770304 | 0.693893 | 0.806972 | 0.746172 |
| agent9_residual_signal | residual_multiview | signal | True | 1 | 10971 | 0.848255 | 0.770494 | 0.768845 | 0.684447 | 0.830283 | 0.750345 |


## Case 16 Agent9 CUDA ExoMiner Mode Top Rows

| group_name | group_value | model | mode | constraint_met | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | tn | fp | fn | tp | n | positives | negatives |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| source_mission | Kepler | mean_tree_meta | best_f1 | True | 0.528887 | 0.983125 | 0.973247 | 0.980335 | 0.976778 | 0.997567 | 0.996187 | 4765 | 74 | 54 | 2692 | 7585 | 2746 | 4839 |
| source_mission | Kepler | mean_tree_meta | recall_guard | True | 0.528887 | 0.983125 | 0.973247 | 0.980335 | 0.976778 | 0.997567 | 0.996187 | 4765 | 74 | 54 | 2692 | 7585 | 2746 | 4839 |
| source_mission | Kepler | mean_tree_meta | default_0_5 | True | 0.500000 | 0.982465 | 0.970133 | 0.981792 | 0.975928 | 0.997567 | 0.996187 | 4756 | 83 | 50 | 2696 | 7585 | 2746 | 4839 |
| source_mission | Kepler | mean_tree_meta | discovery_f2 | True | 0.311909 | 0.980224 | 0.955758 | 0.991260 | 0.973186 | 0.997567 | 0.996187 | 4713 | 126 | 24 | 2722 | 7585 | 2746 | 4839 |
| source_mission | Kepler | mean_tree_meta | validation_precision_guard | True | 0.890740 | 0.964799 | 0.990115 | 0.911872 | 0.949384 | 0.997567 | 0.996187 | 4814 | 25 | 242 | 2504 | 7585 | 2746 | 4839 |
| source_mission | K2 | lightgbm_meta | best_f1 | True | 0.310055 | 0.980700 | 0.976311 | 0.996546 | 0.986325 | 0.994936 | 0.997519 | 236 | 14 | 2 | 577 | 829 | 579 | 250 |
| source_mission | K2 | lightgbm_meta | discovery_f2 | True | 0.310055 | 0.980700 | 0.976311 | 0.996546 | 0.986325 | 0.994936 | 0.997519 | 236 | 14 | 2 | 577 | 829 | 579 | 250 |
| source_mission | K2 | lightgbm_meta | recall_guard | True | 0.310055 | 0.980700 | 0.976311 | 0.996546 | 0.986325 | 0.994936 | 0.997519 | 236 | 14 | 2 | 577 | 829 | 579 | 250 |
| source_mission | K2 | lightgbm_meta | default_0_5 | True | 0.500000 | 0.978287 | 0.979487 | 0.989637 | 0.984536 | 0.994936 | 0.997519 | 238 | 12 | 6 | 573 | 829 | 579 | 250 |
| source_mission | K2 | lightgbm_meta | validation_precision_guard | True | 0.937012 | 0.948130 | 0.990842 | 0.934370 | 0.961778 | 0.994936 | 0.997519 | 245 | 5 | 38 | 541 | 829 | 579 | 250 |
| all | all | mean_tree_meta | best_f1 | True | 0.530943 | 0.961097 | 0.948332 | 0.959277 | 0.953773 | 0.993532 | 0.991095 | 6144 | 240 | 187 | 4405 | 10976 | 4592 | 6384 |
| all | all | mean_tree_meta | recall_guard | True | 0.530943 | 0.961097 | 0.948332 | 0.959277 | 0.953773 | 0.993532 | 0.991095 | 6144 | 240 | 187 | 4405 | 10976 | 4592 | 6384 |
| all | all | mean_tree_meta | default_0_5 | True | 0.500000 | 0.960550 | 0.943485 | 0.963415 | 0.953346 | 0.993532 | 0.991095 | 6119 | 265 | 168 | 4424 | 10976 | 4592 | 6384 |
| all | all | mean_tree_meta | discovery_f2 | True | 0.285299 | 0.951986 | 0.907723 | 0.985409 | 0.944972 | 0.993532 | 0.991095 | 5924 | 460 | 67 | 4525 | 10976 | 4592 | 6384 |
| all | all | mean_tree_meta | validation_precision_guard | True | 0.901895 | 0.919916 | 0.990230 | 0.816638 | 0.895095 | 0.993532 | 0.991095 | 6347 | 37 | 842 | 3750 | 10976 | 4592 | 6384 |
| source_mission | TESS | lightgbm_meta | best_f1 | True | 0.453113 | 0.892662 | 0.867953 | 0.923441 | 0.894837 | 0.962028 | 0.961103 | 1117 | 178 | 97 | 1170 | 2562 | 1267 | 1295 |
| source_mission | TESS | lightgbm_meta | recall_guard | True | 0.363598 | 0.888368 | 0.849608 | 0.940805 | 0.892884 | 0.962028 | 0.961103 | 1084 | 211 | 75 | 1192 | 2562 | 1267 | 1295 |
| source_mission | TESS | lightgbm_meta | default_0_5 | True | 0.500000 | 0.889149 | 0.873197 | 0.907656 | 0.890093 | 0.962028 | 0.961103 | 1128 | 167 | 117 | 1150 | 2562 | 1267 | 1295 |
| source_mission | TESS | lightgbm_meta | discovery_f2 | True | 0.177434 | 0.859485 | 0.792392 | 0.970008 | 0.872250 | 0.962028 | 0.961103 | 973 | 322 | 38 | 1229 | 2562 | 1267 | 1295 |
| source_mission | TESS | lightgbm_meta | validation_precision_guard | True | 0.976149 | 0.751756 | 0.990669 | 0.502762 | 0.667016 | 0.962028 | 0.961103 | 1289 | 6 | 630 | 637 | 2562 | 1267 | 1295 |


## Case 16 Agent9 CUDA Light Curve Coverage

| source_mission | rows_total | rows_with_raw_lightcurve | raw_coverage_pct | rows_with_agent9_view | view_coverage_pct | unique_hosts_total | unique_hosts_with_raw_lightcurve |
| --- | --- | --- | --- | --- | --- | --- | --- |
| K2 | 829 | 826 | 99.638000 | 824 | 99.397000 | 664 | 661 |
| Kepler | 7585 | 7585 | 100.000000 | 7585 | 100.000000 | 6639 | 6639 |
| TESS | 2562 | 2294 | 89.539000 | 2562 | 100.000000 | 2433 | 2165 |


## Case 16 Agent9 CUDA TPF DV Availability Summary

| source_mission | rows_total | rows_with_tpf | rows_with_tpf_pct | rows_with_dv | rows_with_dv_pct | rows_with_both | rows_with_both_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| K2 | 829 | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 |
| Kepler | 7585 | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 |
| TESS | 2562 | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 |


## Case 16 Agent10 Fast2 Experiment Summary

| experiment | training_rows | neutral_missing_rows | local_roc_auc | local_precision | local_recall | local_f1 | all_roc_auc | all_precision | all_recall | all_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agent10_header | 10705 | 271 | 0.667880 | 0.481025 | 0.868806 | 0.619214 | 0.662412 | 0.467057 | 0.869120 | 0.607597 |
| agent10_timeseries | 10705 | 271 | 0.819081 | 0.639248 | 0.831260 | 0.722718 | 0.816550 | 0.674450 | 0.761106 | 0.715163 |


## Case 16 Agent10 Header Tuning Top

| candidate | family | model_name | params_json | selection_metric | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| selected_weighted_ensemble | ensemble | weighted_blend | {"extra_trees_deeper": 0.7, "lightgbm_shallow_regularized": 0.3} | 0.667880 | 0.397013 | 0.542737 | 0.481025 | 0.868806 | 0.619214 | 0.667880 | 0.608679 | 0.225887 | 1830 | 4294 | 601 | 3980 |
| extra_trees_deeper | extra_trees | extra_trees | {"max_depth": 10, "max_features": 0.8, "min_samples_leaf": 3, "n_estimators": 900} | 0.667219 | 0.393728 | 0.536198 | 0.477154 | 0.875355 | 0.617636 | 0.667219 | 0.609899 | 0.226086 | 1730 | 4394 | 571 | 4010 |
| lightgbm_shallow_regularized | lightgbm | lightgbm | {"learning_rate": 0.015, "max_depth": 3, "n_estimators": 700, "num_leaves": 7, "reg_lambda": 2.0} | 0.663095 | 0.378364 | 0.523400 | 0.469937 | 0.888889 | 0.614827 | 0.663095 | 0.603797 | 0.227029 | 1531 | 4593 | 509 | 4072 |
| lightgbm_default | lightgbm | lightgbm | {} | 0.660323 | 0.353922 | 0.512377 | 0.464129 | 0.902423 | 0.612989 | 0.660323 | 0.601876 | 0.227650 | 1351 | 4773 | 447 | 4134 |
| lightgbm_recall_bias | lightgbm | lightgbm | {"learning_rate": 0.02, "max_depth": 4, "n_estimators": 600, "num_leaves": 15, "scale_pos_weight": 1.35} | 0.657700 | 0.431840 | 0.524708 | 0.470201 | 0.873172 | 0.611247 | 0.657700 | 0.599361 | 0.240243 | 1617 | 4507 | 581 | 4000 |
| lightgbm_deeper | lightgbm | lightgbm | {"learning_rate": 0.015, "max_depth": 5, "min_child_samples": 15, "n_estimators": 700, "num_leaves": 31} | 0.656162 | 0.318834 | 0.504811 | 0.460535 | 0.917049 | 0.613150 | 0.656162 | 0.599230 | 0.228840 | 1203 | 4921 | 380 | 4201 |
| extra_trees_leaf2 | extra_trees | extra_trees | {"max_depth": 8, "max_features": "sqrt", "min_samples_leaf": 2, "n_estimators": 900} | 0.655712 | 0.416149 | 0.502008 | 0.459477 | 0.928182 | 0.614673 | 0.655712 | 0.598918 | 0.230034 | 1122 | 5002 | 329 | 4252 |
| extra_trees_default | extra_trees | extra_trees | {} | 0.647833 | 0.442635 | 0.497992 | 0.457598 | 0.934076 | 0.614269 | 0.647833 | 0.594277 | 0.234366 | 1052 | 5072 | 302 | 4279 |
| logistic_c1 | logistic | logistic | {"C": 1.0} | 0.613990 | 0.405008 | 0.462494 | 0.441156 | 0.959834 | 0.604482 | 0.613990 | 0.566758 | 0.238525 | 554 | 5570 | 184 | 4397 |
| logistic_default | logistic | logistic | {} | 0.613965 | 0.407406 | 0.463335 | 0.441472 | 0.958306 | 0.604475 | 0.613965 | 0.566816 | 0.238525 | 570 | 5554 | 191 | 4390 |


## Case 16 Agent10 Timeseries Tuning Top

| candidate | family | model_name | params_json | selection_metric | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| selected_weighted_ensemble | ensemble | weighted_blend | {"extra_trees_deeper": 0.3, "lightgbm_deeper": 0.7} | 0.819081 | 0.424071 | 0.727043 | 0.639248 | 0.831260 | 0.722718 | 0.819081 | 0.753206 | 0.173369 | 3975 | 2149 | 773 | 3808 |
| lightgbm_deeper | lightgbm | lightgbm | {"learning_rate": 0.015, "max_depth": 5, "min_child_samples": 15, "n_estimators": 700, "num_leaves": 31} | 0.817179 | 0.390647 | 0.716768 | 0.625303 | 0.843702 | 0.718268 | 0.817179 | 0.751979 | 0.173814 | 3808 | 2316 | 716 | 3865 |
| lightgbm_recall_bias | lightgbm | lightgbm | {"learning_rate": 0.02, "max_depth": 4, "n_estimators": 600, "num_leaves": 15, "scale_pos_weight": 1.35} | 0.816823 | 0.503992 | 0.725549 | 0.640068 | 0.819472 | 0.718744 | 0.816823 | 0.750342 | 0.181814 | 4013 | 2111 | 827 | 3754 |
| lightgbm_default | lightgbm | lightgbm | {} | 0.816205 | 0.393605 | 0.712097 | 0.618536 | 0.853744 | 0.717351 | 0.816205 | 0.749373 | 0.174758 | 3712 | 2412 | 670 | 3911 |
| lightgbm_shallow_regularized | lightgbm | lightgbm | {"learning_rate": 0.015, "max_depth": 3, "n_estimators": 700, "num_leaves": 7, "reg_lambda": 2.0} | 0.811080 | 0.447818 | 0.721906 | 0.635702 | 0.820127 | 0.716233 | 0.811080 | 0.743474 | 0.178075 | 3971 | 2153 | 824 | 3757 |
| extra_trees_deeper | extra_trees | extra_trees | {"max_depth": 10, "max_features": 0.8, "min_samples_leaf": 3, "n_estimators": 900} | 0.807663 | 0.455678 | 0.725549 | 0.639119 | 0.823838 | 0.719817 | 0.807663 | 0.734406 | 0.180277 | 3993 | 2131 | 807 | 3774 |
| extra_trees_leaf2 | extra_trees | extra_trees | {"max_depth": 8, "max_features": "sqrt", "min_samples_leaf": 2, "n_estimators": 900} | 0.758662 | 0.466351 | 0.692760 | 0.604666 | 0.814669 | 0.694132 | 0.758662 | 0.694049 | 0.211375 | 3684 | 2440 | 849 | 3732 |
| extra_trees_default | extra_trees | extra_trees | {} | 0.745305 | 0.469908 | 0.670901 | 0.581385 | 0.824929 | 0.682068 | 0.745305 | 0.680794 | 0.221185 | 3403 | 2721 | 802 | 3779 |
| logistic_c1 | logistic | logistic | {"C": 1.0} | 0.676359 | 0.390345 | 0.553106 | 0.487681 | 0.877101 | 0.626833 | 0.676359 | 0.570418 | 0.226833 | 1903 | 4221 | 563 | 4018 |
| logistic_default | logistic | logistic | {} | 0.676341 | 0.390700 | 0.553106 | 0.487681 | 0.877101 | 0.626833 | 0.676341 | 0.570465 | 0.226837 | 1903 | 4221 | 563 | 4018 |


## Case 16 Fast2 ExoMiner Mode Top Rows

| group_name | group_value | model | mode | constraint_met | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | tn | fp | fn | tp | n | positives | negatives |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| source_mission | Kepler | mean_tree_meta | best_f1 | True | 0.528887 | 0.983125 | 0.973247 | 0.980335 | 0.976778 | 0.997567 | 0.996187 | 4765 | 74 | 54 | 2692 | 7585 | 2746 | 4839 |
| source_mission | Kepler | mean_tree_meta | recall_guard | True | 0.528887 | 0.983125 | 0.973247 | 0.980335 | 0.976778 | 0.997567 | 0.996187 | 4765 | 74 | 54 | 2692 | 7585 | 2746 | 4839 |
| source_mission | Kepler | mean_tree_meta | default_0_5 | True | 0.500000 | 0.982465 | 0.970133 | 0.981792 | 0.975928 | 0.997567 | 0.996187 | 4756 | 83 | 50 | 2696 | 7585 | 2746 | 4839 |
| source_mission | Kepler | mean_tree_meta | discovery_f2 | True | 0.311909 | 0.980224 | 0.955758 | 0.991260 | 0.973186 | 0.997567 | 0.996187 | 4713 | 126 | 24 | 2722 | 7585 | 2746 | 4839 |
| source_mission | Kepler | mean_tree_meta | validation_precision_guard | True | 0.890740 | 0.964799 | 0.990115 | 0.911872 | 0.949384 | 0.997567 | 0.996187 | 4814 | 25 | 242 | 2504 | 7585 | 2746 | 4839 |
| source_mission | K2 | lightgbm_meta | best_f1 | True | 0.310055 | 0.980700 | 0.976311 | 0.996546 | 0.986325 | 0.994936 | 0.997519 | 236 | 14 | 2 | 577 | 829 | 579 | 250 |
| source_mission | K2 | lightgbm_meta | discovery_f2 | True | 0.310055 | 0.980700 | 0.976311 | 0.996546 | 0.986325 | 0.994936 | 0.997519 | 236 | 14 | 2 | 577 | 829 | 579 | 250 |
| source_mission | K2 | lightgbm_meta | recall_guard | True | 0.310055 | 0.980700 | 0.976311 | 0.996546 | 0.986325 | 0.994936 | 0.997519 | 236 | 14 | 2 | 577 | 829 | 579 | 250 |
| source_mission | K2 | lightgbm_meta | default_0_5 | True | 0.500000 | 0.978287 | 0.979487 | 0.989637 | 0.984536 | 0.994936 | 0.997519 | 238 | 12 | 6 | 573 | 829 | 579 | 250 |
| source_mission | K2 | lightgbm_meta | validation_precision_guard | True | 0.937012 | 0.948130 | 0.990842 | 0.934370 | 0.961778 | 0.994936 | 0.997519 | 245 | 5 | 38 | 541 | 829 | 579 | 250 |
| all | all | mean_tree_meta | best_f1 | True | 0.530943 | 0.961097 | 0.948332 | 0.959277 | 0.953773 | 0.993532 | 0.991095 | 6144 | 240 | 187 | 4405 | 10976 | 4592 | 6384 |
| all | all | mean_tree_meta | recall_guard | True | 0.530943 | 0.961097 | 0.948332 | 0.959277 | 0.953773 | 0.993532 | 0.991095 | 6144 | 240 | 187 | 4405 | 10976 | 4592 | 6384 |
| all | all | mean_tree_meta | default_0_5 | True | 0.500000 | 0.960550 | 0.943485 | 0.963415 | 0.953346 | 0.993532 | 0.991095 | 6119 | 265 | 168 | 4424 | 10976 | 4592 | 6384 |
| all | all | mean_tree_meta | discovery_f2 | True | 0.285299 | 0.951986 | 0.907723 | 0.985409 | 0.944972 | 0.993532 | 0.991095 | 5924 | 460 | 67 | 4525 | 10976 | 4592 | 6384 |
| all | all | mean_tree_meta | validation_precision_guard | True | 0.901895 | 0.919916 | 0.990230 | 0.816638 | 0.895095 | 0.993532 | 0.991095 | 6347 | 37 | 842 | 3750 | 10976 | 4592 | 6384 |
| source_mission | TESS | lightgbm_meta | best_f1 | True | 0.453113 | 0.892662 | 0.867953 | 0.923441 | 0.894837 | 0.962028 | 0.961103 | 1117 | 178 | 97 | 1170 | 2562 | 1267 | 1295 |
| source_mission | TESS | lightgbm_meta | recall_guard | True | 0.363598 | 0.888368 | 0.849608 | 0.940805 | 0.892884 | 0.962028 | 0.961103 | 1084 | 211 | 75 | 1192 | 2562 | 1267 | 1295 |
| source_mission | TESS | lightgbm_meta | default_0_5 | True | 0.500000 | 0.889149 | 0.873197 | 0.907656 | 0.890093 | 0.962028 | 0.961103 | 1128 | 167 | 117 | 1150 | 2562 | 1267 | 1295 |
| source_mission | TESS | lightgbm_meta | discovery_f2 | True | 0.177434 | 0.859485 | 0.792392 | 0.970008 | 0.872250 | 0.962028 | 0.961103 | 973 | 322 | 38 | 1229 | 2562 | 1267 | 1295 |
| source_mission | TESS | lightgbm_meta | validation_precision_guard | True | 0.976149 | 0.751756 | 0.990669 | 0.502762 | 0.667016 | 0.962028 | 0.961103 | 1289 | 6 | 630 | 637 | 2562 | 1267 | 1295 |


## Case 16 Fast2 Light Curve Coverage

| source_mission | rows_total | rows_with_raw_lightcurve | raw_coverage_pct | rows_with_agent9_view | view_coverage_pct | unique_hosts_total | unique_hosts_with_raw_lightcurve |
| --- | --- | --- | --- | --- | --- | --- | --- |
| K2 | 829 | 826 | 99.638000 | 824 | 99.397000 | 664 | 661 |
| Kepler | 7585 | 7585 | 100.000000 | 7585 | 100.000000 | 6639 | 6639 |
| TESS | 2562 | 2294 | 89.539000 | 2562 | 100.000000 | 2433 | 2165 |


## Case 16 Fast2 TPF DV Availability Summary

| source_mission | rows_total | rows_with_tpf | rows_with_tpf_pct | rows_with_dv | rows_with_dv_pct | rows_with_both | rows_with_both_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| K2 | 829 | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 |
| Kepler | 7585 | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 |
| TESS | 2562 | 0 | 0.000000 | 0 | 0.000000 | 0 | 0.000000 |


## Pipeline 2 Agent OOF Summary

| agent | model | split_strategy | selected_threshold | auc | f1 | precision | recall | low_signal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agent_1_orbital_periodicity | weighted_ensemble | GroupKFold | 0.507700 | 0.920035 | 0.805930 | 0.769094 | 0.846472 | False |
| agent_2_transit_photometry | weighted_ensemble | GroupKFold | 0.493459 | 0.934154 | 0.844765 | 0.790843 | 0.906577 | False |
| agent_3_host_star | catboost | GroupKFold | 0.441074 | 0.886157 | 0.776999 | 0.702251 | 0.869556 | False |
| agent_4_planet_plausibility | weighted_ensemble | GroupKFold | 0.497889 | 0.924985 | 0.825419 | 0.774175 | 0.883929 | False |
| agent_5_contamination | weighted_ensemble | GroupKFold | 0.453392 | 0.836374 | 0.723576 | 0.675543 | 0.778963 | True |
| agent_6_multi_system | weighted_ensemble | GroupKFold | 0.378478 | 0.707863 | 0.594022 | 0.476799 | 0.787674 | False |
| agent_7_signal_quality | weighted_ensemble | GroupKFold | 0.533425 | 0.923458 | 0.817687 | 0.773036 | 0.867814 | False |
| agent_8_false_positive | weighted_ensemble | GroupKFold | 0.569260 | 0.866462 | 0.793662 | 0.673811 | 0.965375 | False |


## Pipeline 2 Agent Metrics JSON Best Scalars

| agent | local_oof.accuracy | local_oof.precision | local_oof.recall | local_oof.f1 | local_oof.roc_auc | local_oof.avg_precision | all_rows_oof.accuracy | all_rows_oof.precision | all_rows_oof.recall | all_rows_oof.f1 | all_rows_oof.roc_auc | all_rows_oof.avg_precision | fold_metrics[0].accuracy | fold_metrics[0].precision | fold_metrics[0].recall | fold_metrics[0].f1 | fold_metrics[0].roc_auc | fold_metrics[0].avg_precision | fold_metrics[1].accuracy | fold_metrics[1].precision | fold_metrics[1].recall | fold_metrics[1].f1 | fold_metrics[1].roc_auc | fold_metrics[1].avg_precision | fold_metrics[2].accuracy | fold_metrics[2].precision | fold_metrics[2].recall | fold_metrics[2].f1 | fold_metrics[2].roc_auc | fold_metrics[2].avg_precision | fold_metrics[3].accuracy | fold_metrics[3].precision | fold_metrics[3].recall | fold_metrics[3].f1 | fold_metrics[3].roc_auc | fold_metrics[3].avg_precision | fold_metrics[4].accuracy | fold_metrics[4].precision | fold_metrics[4].recall | fold_metrics[4].f1 | fold_metrics[4].roc_auc | fold_metrics[4].avg_precision | fold_metrics[5].accuracy | fold_metrics[5].precision | fold_metrics[5].recall | fold_metrics[5].f1 | fold_metrics[5].roc_auc | fold_metrics[5].avg_precision | fold_metrics[6].accuracy | fold_metrics[6].precision | fold_metrics[6].recall | fold_metrics[6].f1 | fold_metrics[6].roc_auc | fold_metrics[6].avg_precision | fold_metrics[7].accuracy | fold_metrics[7].precision | fold_metrics[7].recall | fold_metrics[7].f1 | fold_metrics[7].roc_auc | fold_metrics[7].avg_precision | fold_metrics[8].accuracy | fold_metrics[8].precision | fold_metrics[8].recall | fold_metrics[8].f1 | fold_metrics[8].roc_auc | fold_metrics[8].avg_precision | fold_metrics[9].accuracy | fold_metrics[9].precision | fold_metrics[9].recall | fold_metrics[9].f1 | fold_metrics[9].roc_auc | fold_metrics[9].avg_precision | fold_metrics[10].accuracy | fold_metrics[10].precision | fold_metrics[10].recall | fold_metrics[10].f1 | fold_metrics[10].roc_auc | fold_metrics[10].avg_precision | fold_metrics[11].accuracy | fold_metrics[11].precision | fold_metrics[11].recall | fold_metrics[11].f1 | fold_metrics[11].roc_auc | fold_metrics[11].avg_precision | fold_metrics[12].accuracy | fold_metrics[12].precision | fold_metrics[12].recall | fold_metrics[12].f1 | fold_metrics[12].roc_auc | fold_metrics[12].avg_precision | fold_metrics[13].accuracy | fold_metrics[13].precision | fold_metrics[13].recall | fold_metrics[13].f1 | fold_metrics[13].roc_auc | fold_metrics[13].avg_precision | fold_metrics[14].accuracy | fold_metrics[14].precision | fold_metrics[14].recall | fold_metrics[14].f1 | fold_metrics[14].roc_auc | fold_metrics[14].avg_precision | fold_metrics[15].accuracy | fold_metrics[15].precision | fold_metrics[15].recall | fold_metrics[15].f1 | fold_metrics[15].roc_auc | fold_metrics[15].avg_precision | fold_metrics[16].accuracy | fold_metrics[16].precision | fold_metrics[16].recall | fold_metrics[16].f1 | fold_metrics[16].roc_auc | fold_metrics[16].avg_precision | fold_metrics[17].accuracy | fold_metrics[17].precision | fold_metrics[17].recall | fold_metrics[17].f1 | fold_metrics[17].roc_auc | fold_metrics[17].avg_precision | fold_metrics[18].accuracy | fold_metrics[18].precision | fold_metrics[18].recall | fold_metrics[18].f1 | fold_metrics[18].roc_auc | fold_metrics[18].avg_precision | fold_metrics[19].accuracy | fold_metrics[19].precision | fold_metrics[19].recall | fold_metrics[19].f1 | fold_metrics[19].roc_auc | fold_metrics[19].avg_precision | fold_metrics[20].accuracy | fold_metrics[20].precision | fold_metrics[20].recall | fold_metrics[20].f1 | fold_metrics[20].roc_auc | fold_metrics[20].avg_precision | fold_metrics[21].accuracy | fold_metrics[21].precision | fold_metrics[21].recall | fold_metrics[21].f1 | fold_metrics[21].roc_auc | fold_metrics[21].avg_precision | fold_metrics[22].accuracy | fold_metrics[22].precision | fold_metrics[22].recall | fold_metrics[22].f1 | fold_metrics[22].roc_auc | fold_metrics[22].avg_precision | fold_metrics[23].accuracy | fold_metrics[23].precision | fold_metrics[23].recall | fold_metrics[23].f1 | fold_metrics[23].roc_auc | fold_metrics[23].avg_precision | fold_metrics[24].accuracy | fold_metrics[24].precision | fold_metrics[24].recall | fold_metrics[24].f1 | fold_metrics[24].roc_auc | fold_metrics[24].avg_precision | fold_metrics[25].accuracy | fold_metrics[25].precision | fold_metrics[25].recall | fold_metrics[25].f1 | fold_metrics[25].roc_auc | fold_metrics[25].avg_precision | fold_metrics[26].accuracy | fold_metrics[26].precision | fold_metrics[26].recall | fold_metrics[26].f1 | fold_metrics[26].roc_auc | fold_metrics[26].avg_precision | fold_metrics[27].accuracy | fold_metrics[27].precision | fold_metrics[27].recall | fold_metrics[27].f1 | fold_metrics[27].roc_auc | fold_metrics[27].avg_precision | fold_metrics[28].accuracy | fold_metrics[28].precision | fold_metrics[28].recall | fold_metrics[28].f1 | fold_metrics[28].roc_auc | fold_metrics[28].avg_precision | fold_metrics[29].accuracy | fold_metrics[29].precision | fold_metrics[29].recall | fold_metrics[29].f1 | fold_metrics[29].roc_auc | fold_metrics[29].avg_precision | fold_metrics[30].accuracy | fold_metrics[30].precision | fold_metrics[30].recall | fold_metrics[30].f1 | fold_metrics[30].roc_auc | fold_metrics[30].avg_precision | fold_metrics[31].accuracy | fold_metrics[31].precision | fold_metrics[31].recall | fold_metrics[31].f1 | fold_metrics[31].roc_auc | fold_metrics[31].avg_precision | fold_metrics[32].accuracy | fold_metrics[32].precision | fold_metrics[32].recall | fold_metrics[32].f1 | fold_metrics[32].roc_auc | fold_metrics[32].avg_precision | fold_metrics[33].accuracy | fold_metrics[33].precision | fold_metrics[33].recall | fold_metrics[33].f1 | fold_metrics[33].roc_auc | fold_metrics[33].avg_precision | fold_metrics[34].accuracy | fold_metrics[34].precision | fold_metrics[34].recall | fold_metrics[34].f1 | fold_metrics[34].roc_auc | fold_metrics[34].avg_precision | fold_metrics[35].accuracy | fold_metrics[35].precision | fold_metrics[35].recall | fold_metrics[35].f1 | fold_metrics[35].roc_auc | fold_metrics[35].avg_precision | fold_metrics[36].accuracy | fold_metrics[36].precision | fold_metrics[36].recall | fold_metrics[36].f1 | fold_metrics[36].roc_auc | fold_metrics[36].avg_precision | fold_metrics[37].accuracy | fold_metrics[37].precision | fold_metrics[37].recall | fold_metrics[37].f1 | fold_metrics[37].roc_auc | fold_metrics[37].avg_precision | fold_metrics[38].accuracy | fold_metrics[38].precision | fold_metrics[38].recall | fold_metrics[38].f1 | fold_metrics[38].roc_auc | fold_metrics[38].avg_precision | fold_metrics[39].accuracy | fold_metrics[39].precision | fold_metrics[39].recall | fold_metrics[39].f1 | fold_metrics[39].roc_auc | fold_metrics[39].avg_precision | tuning_results[0].accuracy | tuning_results[0].precision | tuning_results[0].recall | tuning_results[0].f1 | tuning_results[0].roc_auc | tuning_results[0].avg_precision | tuning_results[1].accuracy | tuning_results[1].precision | tuning_results[1].recall | tuning_results[1].f1 | tuning_results[1].roc_auc | tuning_results[1].avg_precision | tuning_results[2].accuracy | tuning_results[2].precision | tuning_results[2].recall | tuning_results[2].f1 | tuning_results[2].roc_auc | tuning_results[2].avg_precision | tuning_results[3].accuracy | tuning_results[3].precision | tuning_results[3].recall | tuning_results[3].f1 | tuning_results[3].roc_auc | tuning_results[3].avg_precision | tuning_results[4].accuracy | tuning_results[4].precision | tuning_results[4].recall | tuning_results[4].f1 | tuning_results[4].roc_auc | tuning_results[4].avg_precision | tuning_results[5].accuracy | tuning_results[5].precision | tuning_results[5].recall | tuning_results[5].f1 | tuning_results[5].roc_auc | tuning_results[5].avg_precision | tuning_results[6].accuracy | tuning_results[6].precision | tuning_results[6].recall | tuning_results[6].f1 | tuning_results[6].roc_auc | tuning_results[6].avg_precision | tuning_results[7].accuracy | tuning_results[7].precision | tuning_results[7].recall | tuning_results[7].f1 | tuning_results[7].roc_auc | tuning_results[7].avg_precision | tuning_results[8].accuracy | tuning_results[8].precision | tuning_results[8].recall | tuning_results[8].f1 | tuning_results[8].roc_auc | tuning_results[8].avg_precision | tuning_results[9].accuracy | tuning_results[9].precision | tuning_results[9].recall | tuning_results[9].f1 | tuning_results[9].roc_auc | tuning_results[9].avg_precision | tuning_results[10].accuracy | tuning_results[10].precision | tuning_results[10].recall | tuning_results[10].f1 | tuning_results[10].roc_auc | tuning_results[10].avg_precision | selected_threshold | oof_metrics_default_0_5.accuracy | oof_metrics_default_0_5.precision | oof_metrics_default_0_5.recall | oof_metrics_default_0_5.f1 | oof_metrics_default_0_5.roc_auc | oof_metrics_default_0_5.avg_precision | oof_metrics_best_f1_threshold.threshold | oof_metrics_best_f1_threshold.accuracy | oof_metrics_best_f1_threshold.precision | oof_metrics_best_f1_threshold.recall | oof_metrics_best_f1_threshold.f1 | oof_metrics_best_f1_threshold.roc_auc | oof_metrics_best_f1_threshold.avg_precision | oof_metrics_best_f1_threshold.brier | oof_metrics_best_f1_threshold.tn | oof_metrics_best_f1_threshold.fp | oof_metrics_best_f1_threshold.fn | oof_metrics_best_f1_threshold.tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agent_10_centroid_pixel_contamination | 0.542737 | 0.481025 | 0.868806 | 0.619214 | 0.667880 | 0.608679 | 0.530339 | 0.467057 | 0.869120 | 0.607597 | 0.662412 | 0.599954 | 0.511443 | 0.463784 | 0.900763 | 0.612305 | 0.665477 | 0.608765 | 0.513312 | 0.459842 | 0.903333 | 0.609445 | 0.664266 | 0.616347 | 0.475479 | 0.456330 | 0.984127 | 0.623533 | 0.652895 | 0.600210 | 0.537132 | 0.474824 | 0.896133 | 0.620742 | 0.655097 | 0.586993 | 0.544138 | 0.481028 | 0.859956 | 0.616954 | 0.665515 | 0.610388 | 0.485287 | 0.451647 | 0.942203 | 0.610601 | 0.648987 | 0.599711 | 0.530593 | 0.469636 | 0.902222 | 0.617725 | 0.668734 | 0.616215 | 0.478748 | 0.457944 | 0.985185 | 0.625252 | 0.627751 | 0.584817 | 0.503970 | 0.458222 | 0.951381 | 0.618534 | 0.638317 | 0.570898 | 0.527791 | 0.471687 | 0.884026 | 0.615150 | 0.660934 | 0.606083 | 0.504437 | 0.460870 | 0.924755 | 0.615161 | 0.623505 | 0.566565 | 0.456329 | 0.433131 | 0.950000 | 0.594990 | 0.621950 | 0.594903 | 0.482485 | 0.459025 | 0.966138 | 0.622359 | 0.602572 | 0.568162 | 0.458197 | 0.436975 | 0.976796 | 0.603825 | 0.600880 | 0.549418 | 0.445586 | 0.434783 | 0.995624 | 0.605254 | 0.633604 | 0.571086 | 0.532461 | 0.474850 | 0.864776 | 0.613065 | 0.667248 | 0.608310 | 0.548342 | 0.479180 | 0.856667 | 0.614587 | 0.667875 | 0.622313 | 0.533863 | 0.484638 | 0.884656 | 0.626217 | 0.655438 | 0.604090 | 0.531994 | 0.472014 | 0.903867 | 0.620167 | 0.655875 | 0.584656 | 0.557683 | 0.489403 | 0.833698 | 0.616754 | 0.671966 | 0.614958 | 0.537599 | 0.477676 | 0.851690 | 0.612069 | 0.658866 | 0.605799 | 0.522186 | 0.464182 | 0.885556 | 0.609094 | 0.662310 | 0.614349 | 0.489958 | 0.463047 | 0.974603 | 0.627812 | 0.648579 | 0.588052 | 0.499766 | 0.456085 | 0.952486 | 0.616816 | 0.647306 | 0.584501 | 0.557683 | 0.489629 | 0.852298 | 0.621956 | 0.665026 | 0.610575 | 0.494162 | 0.455184 | 0.919302 | 0.608884 | 0.661758 | 0.604054 | 0.529659 | 0.468174 | 0.874444 | 0.609841 | 0.664112 | 0.614592 | 0.493227 | 0.464467 | 0.968254 | 0.627787 | 0.650829 | 0.597381 | 0.525922 | 0.468134 | 0.892818 | 0.614215 | 0.651686 | 0.583492 | 0.546474 | 0.482462 | 0.857768 | 0.617566 | 0.662832 | 0.608098 | 0.581504 | 0.507473 | 0.777535 | 0.614126 | 0.665139 | 0.611896 | 0.547408 | 0.479053 | 0.876667 | 0.619552 | 0.674434 | 0.627116 | 0.485287 | 0.461196 | 0.987302 | 0.628706 | 0.659074 | 0.613209 | 0.516114 | 0.464070 | 0.934807 | 0.620235 | 0.656969 | 0.590077 | 0.579169 | 0.504279 | 0.838074 | 0.629675 | 0.683289 | 0.622250 | 0.571228 | 0.499654 | 0.787350 | 0.611346 | 0.657838 | 0.605956 | 0.553947 | 0.482930 | 0.864444 | 0.619673 | 0.674523 | 0.621884 | 0.478281 | 0.457967 | 0.991534 | 0.626546 | 0.636548 | 0.593362 | 0.508641 | 0.460463 | 0.945856 | 0.619392 | 0.647715 | 0.578546 | 0.583372 | 0.507714 | 0.792123 | 0.618803 | 0.670420 | 0.613736 | 0.512377 | 0.464129 | 0.902423 | 0.612989 | 0.660323 | 0.601876 | 0.497992 | 0.457598 | 0.934076 | 0.614269 | 0.647833 | 0.594277 | 0.463335 | 0.441472 | 0.958306 | 0.604475 | 0.613965 | 0.566816 | 0.523400 | 0.469937 | 0.888889 | 0.614827 | 0.663095 | 0.603797 | 0.504811 | 0.460535 | 0.917049 | 0.613150 | 0.656162 | 0.599230 | 0.524708 | 0.470201 | 0.873172 | 0.611247 | 0.657700 | 0.599361 | 0.536198 | 0.477154 | 0.875355 | 0.617636 | 0.667219 | 0.609899 | 0.502008 | 0.459477 | 0.928182 | 0.614673 | 0.655712 | 0.598918 | 0.463428 | 0.441517 | 0.958306 | 0.604517 | 0.613897 | 0.566930 | 0.462494 | 0.441156 | 0.959834 | 0.604482 | 0.613990 | 0.566758 | 0.542737 | 0.481025 | 0.868806 | 0.619214 | 0.667880 | 0.608679 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| agent_1_orbital_periodicity |  |  |  |  |  |  |  |  |  |  |  |  | 0.842225 | 0.795455 | 0.823991 | 0.809471 | 0.925581 | 0.896559 | 0.811818 | 0.746835 | 0.860417 | 0.799613 | 0.912030 | 0.893823 | 0.836595 | 0.791398 | 0.816870 | 0.803932 | 0.919923 | 0.893068 | 0.835408 | 0.780062 | 0.841463 | 0.809600 | 0.923052 | 0.900622 | 0.834912 | 0.772164 | 0.864461 | 0.815710 | 0.920057 | 0.898099 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.507700 | 0.827533 | 0.764660 | 0.849085 | 0.804664 | 0.920035 | 0.895953 | 0.507700 | 0.829446 | 0.769094 | 0.846472 | 0.805930 | 0.920035 | 0.895953 | 0.115448 | 5217.000000 | 1167.000000 | 705.000000 | 3887.000000 |
| agent_2_transit_photometry |  |  |  |  |  |  |  |  |  |  |  |  | 0.864113 | 0.815957 | 0.859865 | 0.837336 | 0.932738 | 0.893645 | 0.861364 | 0.789056 | 0.931250 | 0.854276 | 0.940680 | 0.916658 | 0.856623 | 0.782819 | 0.900111 | 0.837377 | 0.930526 | 0.892348 | 0.863993 | 0.790988 | 0.914634 | 0.848329 | 0.928224 | 0.885324 | 0.861074 | 0.779059 | 0.937033 | 0.850775 | 0.939328 | 0.908602 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.493459 | 0.860514 | 0.792359 | 0.903310 | 0.844205 | 0.934154 | 0.899120 | 0.493459 | 0.860605 | 0.790843 | 0.906577 | 0.844765 | 0.934154 | 0.899120 | 0.101532 | 5283.000000 | 1101.000000 | 429.000000 | 4163.000000 |
| agent_3_host_star |  |  |  |  |  |  |  |  |  |  |  |  | 0.800274 | 0.721248 | 0.829596 | 0.771637 | 0.881302 | 0.833285 | 0.814091 | 0.737705 | 0.890625 | 0.806984 | 0.896777 | 0.861616 | 0.790624 | 0.698113 | 0.862375 | 0.771599 | 0.881916 | 0.838471 | 0.786538 | 0.690373 | 0.882483 | 0.774696 | 0.884610 | 0.831560 | 0.793415 | 0.720331 | 0.835646 | 0.773715 | 0.887283 | 0.853429 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.441074 | 0.798287 | 0.726132 | 0.831446 | 0.775228 | 0.886157 | 0.843282 | 0.441074 | 0.791181 | 0.702251 | 0.869556 | 0.776999 | 0.886157 | 0.843282 | 0.137123 | 4691.000000 | 1693.000000 | 599.000000 | 3993.000000 |
| agent_4_planet_plausibility |  |  |  |  |  |  |  |  |  |  |  |  | 0.832193 | 0.741697 | 0.901345 | 0.813765 | 0.920585 | 0.886073 | 0.863636 | 0.813093 | 0.892708 | 0.851043 | 0.938574 | 0.918681 | 0.840237 | 0.763410 | 0.884573 | 0.819537 | 0.920873 | 0.890178 | 0.847856 | 0.777670 | 0.888027 | 0.829193 | 0.923936 | 0.884006 | 0.834461 | 0.759563 | 0.890075 | 0.819656 | 0.922124 | 0.888459 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.497889 | 0.842657 | 0.773953 | 0.881315 | 0.824152 | 0.924985 | 0.893144 | 0.497889 | 0.843568 | 0.774175 | 0.883929 | 0.825419 | 0.924985 | 0.893144 | 0.110050 | 5200.000000 | 1184.000000 | 533.000000 | 4059.000000 |
| agent_5_contamination |  |  |  |  |  |  |  |  |  |  |  |  | 0.763794 | 0.679463 | 0.793722 | 0.732161 | 0.846070 | 0.792460 | 0.750455 | 0.675192 | 0.825000 | 0.742616 | 0.837694 | 0.804367 | 0.719162 | 0.612520 | 0.857936 | 0.714748 | 0.832205 | 0.766531 | 0.736284 | 0.662722 | 0.745011 | 0.701461 | 0.820563 | 0.769481 | 0.772215 | 0.717742 | 0.759872 | 0.738206 | 0.847402 | 0.815692 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.453392 | 0.759749 | 0.708200 | 0.724085 | 0.716055 | 0.836374 | 0.788832 | 0.453392 | 0.751002 | 0.675543 | 0.778963 | 0.723576 | 0.836374 | 0.788832 | 0.164389 | 4666.000000 | 1718.000000 | 1015.000000 | 3577.000000 |
| agent_6_multi_system |  |  |  |  |  |  |  |  |  |  |  |  | 0.732786 | 0.797665 | 0.459641 | 0.583215 | 0.702387 | 0.655965 | 0.440909 | 0.438356 | 1.000000 | 0.609524 | 0.705329 | 0.677236 | 0.420574 | 0.414443 | 1.000000 | 0.586016 | 0.705513 | 0.658863 | 0.420009 | 0.417593 | 1.000000 | 0.589157 | 0.699084 | 0.651295 | 0.739738 | 0.840909 | 0.473853 | 0.606143 | 0.714351 | 0.674733 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.378478 | 0.730412 | 0.819569 | 0.456010 | 0.585980 | 0.707863 | 0.706220 | 0.378478 | 0.549563 | 0.476799 | 0.787674 | 0.594022 | 0.707863 | 0.706220 | 0.191517 | 2415.000000 | 3969.000000 | 975.000000 | 3617.000000 |
| agent_7_signal_quality |  |  |  |  |  |  |  |  |  |  |  |  | 0.833105 | 0.746717 | 0.892377 | 0.813075 | 0.923427 | 0.887693 | 0.827273 | 0.765568 | 0.870833 | 0.814815 | 0.916324 | 0.891494 | 0.836595 | 0.748624 | 0.905660 | 0.819689 | 0.927944 | 0.898443 | 0.849239 | 0.787213 | 0.873614 | 0.828166 | 0.927754 | 0.897726 | 0.836716 | 0.766450 | 0.882604 | 0.820437 | 0.922600 | 0.892968 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.533425 | 0.833090 | 0.755935 | 0.887631 | 0.816506 | 0.923458 | 0.893074 | 0.533425 | 0.838101 | 0.773036 | 0.867814 | 0.817687 | 0.923458 | 0.893074 | 0.113151 | 5214.000000 | 1170.000000 | 607.000000 | 3985.000000 |
| agent_8_false_positive |  |  |  |  |  |  |  |  |  |  |  |  | 0.784314 | 0.661030 | 0.964126 | 0.784314 | 0.862434 | 0.746196 | 0.801818 | 0.696108 | 0.968750 | 0.810105 | 0.872356 | 0.777030 | 0.801092 | 0.683544 | 0.958935 | 0.798152 | 0.876205 | 0.773983 | 0.776395 | 0.655481 | 0.974501 | 0.783772 | 0.857003 | 0.747753 | 0.789806 | 0.676669 | 0.962647 | 0.794714 | 0.867233 | 0.768934 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.569260 | 0.761388 | 0.640068 | 0.981707 | 0.774903 | 0.866462 | 0.759361 | 0.569260 | 0.789996 | 0.673811 | 0.965375 | 0.793662 | 0.866462 | 0.759361 | 0.147464 | 4238.000000 | 2146.000000 | 159.000000 | 4433.000000 |


## Pipeline 2 Meta Model Best Per Strategy

| elapsed_seconds | strategy | split_strategy | model | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 52.027000 | best_f1_oof | Tree OOF average | mean_tree_meta | 0.456150 | 0.959639 | 0.937381 | 0.968206 | 0.952544 | 0.993309 | 0.990776 | 0.029917 | 6087 | 297 | 146 | 4446 |
| 52.027000 | recall_guard_oof | Tree OOF average | mean_tree_meta | 0.448765 | 0.959548 | 0.936264 | 0.969294 | 0.952493 | 0.993309 | 0.990776 | 0.029917 | 6081 | 303 | 141 | 4451 |
| 52.027000 | default_0_5 | Tree OOF average | mean_tree_meta | 0.500000 | 0.959457 | 0.942205 | 0.962108 | 0.952053 | 0.993309 | 0.990776 | 0.029917 | 6113 | 271 | 174 | 4418 |
| 52.027000 | best_f2_oof | Tree OOF average | mean_tree_meta | 0.321642 | 0.954446 | 0.914842 | 0.982578 | 0.947501 | 0.993309 | 0.990776 | 0.029917 | 5964 | 420 | 80 | 4512 |
| 52.027000 | precision_guard_oof | Tree OOF average | mean_tree_meta | 0.915989 | 0.913174 | 0.990035 | 0.800523 | 0.885250 | 0.993309 | 0.990776 | 0.029917 | 6347 | 37 | 916 | 3676 |
| 52.027000 | best_f1_oof | GroupKFold | stacked_meta_blend | 0.540957 | 0.959913 | 0.945111 | 0.959930 | 0.952463 | 0.993260 | 0.990640 | 0.030009 | 6128 | 256 | 184 | 4408 |
| 52.027000 | default_0_5 | GroupKFold | stacked_meta_blend | 0.500000 | 0.959457 | 0.942017 | 0.962326 | 0.952063 | 0.993260 | 0.990640 | 0.030009 | 6112 | 272 | 173 | 4419 |
| 52.027000 | recall_guard_oof | GroupKFold | stacked_meta_blend | 0.418739 | 0.958728 | 0.934678 | 0.969077 | 0.951566 | 0.993260 | 0.990640 | 0.030009 | 6073 | 311 | 142 | 4450 |
| 52.027000 | best_f2_oof | GroupKFold | stacked_meta_blend | 0.247381 | 0.953899 | 0.913898 | 0.982361 | 0.946893 | 0.993260 | 0.990640 | 0.030009 | 5959 | 425 | 81 | 4511 |
| 52.027000 | precision_guard_oof | GroupKFold | stacked_meta_blend | 0.953139 | 0.915270 | 0.990096 | 0.805531 | 0.888329 | 0.993260 | 0.990640 | 0.030009 | 6347 | 37 | 893 | 3699 |
| 52.027000 | best_f1_oof | OOF AUC weighted blend | auc_weighted_meta | 0.475748 | 0.959366 | 0.937157 | 0.967770 | 0.952218 | 0.993197 | 0.990641 | 0.030357 | 6086 | 298 | 148 | 4444 |
| 52.027000 | recall_guard_oof | OOF AUC weighted blend | auc_weighted_meta | 0.460832 | 0.959001 | 0.934536 | 0.969948 | 0.951913 | 0.993197 | 0.990641 | 0.030357 | 6072 | 312 | 138 | 4454 |
| 52.027000 | default_0_5 | OOF AUC weighted blend | auc_weighted_meta | 0.500000 | 0.958819 | 0.939677 | 0.963415 | 0.951398 | 0.993197 | 0.990641 | 0.030357 | 6100 | 284 | 168 | 4424 |
| 52.027000 | best_f2_oof | OOF AUC weighted blend | auc_weighted_meta | 0.251292 | 0.947522 | 0.897939 | 0.986716 | 0.940237 | 0.993197 | 0.990641 | 0.030357 | 5869 | 515 | 61 | 4531 |
| 52.027000 | precision_guard_oof | OOF AUC weighted blend | auc_weighted_meta | 0.920524 | 0.916181 | 0.990123 | 0.807709 | 0.889662 | 0.993197 | 0.990641 | 0.030357 | 6347 | 37 | 883 | 3709 |


## Pipeline 2 Meta Model Top Overall

| elapsed_seconds | strategy | split_strategy | model | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 52.027000 | best_f1_oof | Tree OOF average | mean_tree_meta | 0.456150 | 0.959639 | 0.937381 | 0.968206 | 0.952544 | 0.993309 | 0.990776 | 0.029917 | 6087 | 297 | 146 | 4446 |
| 52.027000 | recall_guard_oof | Tree OOF average | mean_tree_meta | 0.448765 | 0.959548 | 0.936264 | 0.969294 | 0.952493 | 0.993309 | 0.990776 | 0.029917 | 6081 | 303 | 141 | 4451 |
| 52.027000 | default_0_5 | Tree OOF average | mean_tree_meta | 0.500000 | 0.959457 | 0.942205 | 0.962108 | 0.952053 | 0.993309 | 0.990776 | 0.029917 | 6113 | 271 | 174 | 4418 |
| 52.027000 | best_f2_oof | Tree OOF average | mean_tree_meta | 0.321642 | 0.954446 | 0.914842 | 0.982578 | 0.947501 | 0.993309 | 0.990776 | 0.029917 | 5964 | 420 | 80 | 4512 |
| 52.027000 | precision_guard_oof | Tree OOF average | mean_tree_meta | 0.915989 | 0.913174 | 0.990035 | 0.800523 | 0.885250 | 0.993309 | 0.990776 | 0.029917 | 6347 | 37 | 916 | 3676 |
| 52.027000 | best_f1_oof | GroupKFold | stacked_meta_blend | 0.540957 | 0.959913 | 0.945111 | 0.959930 | 0.952463 | 0.993260 | 0.990640 | 0.030009 | 6128 | 256 | 184 | 4408 |
| 52.027000 | default_0_5 | GroupKFold | stacked_meta_blend | 0.500000 | 0.959457 | 0.942017 | 0.962326 | 0.952063 | 0.993260 | 0.990640 | 0.030009 | 6112 | 272 | 173 | 4419 |
| 52.027000 | recall_guard_oof | GroupKFold | stacked_meta_blend | 0.418739 | 0.958728 | 0.934678 | 0.969077 | 0.951566 | 0.993260 | 0.990640 | 0.030009 | 6073 | 311 | 142 | 4450 |
| 52.027000 | best_f2_oof | GroupKFold | stacked_meta_blend | 0.247381 | 0.953899 | 0.913898 | 0.982361 | 0.946893 | 0.993260 | 0.990640 | 0.030009 | 5959 | 425 | 81 | 4511 |
| 52.027000 | precision_guard_oof | GroupKFold | stacked_meta_blend | 0.953139 | 0.915270 | 0.990096 | 0.805531 | 0.888329 | 0.993260 | 0.990640 | 0.030009 | 6347 | 37 | 893 | 3699 |
| 52.027000 | best_f1_oof | OOF AUC weighted blend | auc_weighted_meta | 0.475748 | 0.959366 | 0.937157 | 0.967770 | 0.952218 | 0.993197 | 0.990641 | 0.030357 | 6086 | 298 | 148 | 4444 |
| 52.027000 | recall_guard_oof | OOF AUC weighted blend | auc_weighted_meta | 0.460832 | 0.959001 | 0.934536 | 0.969948 | 0.951913 | 0.993197 | 0.990641 | 0.030357 | 6072 | 312 | 138 | 4454 |
| 52.027000 | default_0_5 | OOF AUC weighted blend | auc_weighted_meta | 0.500000 | 0.958819 | 0.939677 | 0.963415 | 0.951398 | 0.993197 | 0.990641 | 0.030357 | 6100 | 284 | 168 | 4424 |
| 52.027000 | best_f2_oof | OOF AUC weighted blend | auc_weighted_meta | 0.251292 | 0.947522 | 0.897939 | 0.986716 | 0.940237 | 0.993197 | 0.990641 | 0.030357 | 5869 | 515 | 61 | 4531 |
| 52.027000 | precision_guard_oof | OOF AUC weighted blend | auc_weighted_meta | 0.920524 | 0.916181 | 0.990123 | 0.807709 | 0.889662 | 0.993197 | 0.990641 | 0.030357 | 6347 | 37 | 883 | 3709 |
| 52.027000 | best_f1_oof | GroupKFold | lightgbm_meta | 0.424143 | 0.960915 | 0.939784 | 0.968641 | 0.953995 | 0.993159 | 0.990154 | 0.029701 | 6099 | 285 | 144 | 4448 |
| 52.027000 | recall_guard_oof | GroupKFold | lightgbm_meta | 0.408869 | 0.960550 | 0.938621 | 0.969077 | 0.953605 | 0.993159 | 0.990154 | 0.029701 | 6093 | 291 | 142 | 4450 |
| 52.027000 | default_0_5 | GroupKFold | lightgbm_meta | 0.500000 | 0.959913 | 0.944730 | 0.960366 | 0.952484 | 0.993159 | 0.990154 | 0.029701 | 6126 | 258 | 182 | 4410 |
| 52.027000 | best_f2_oof | GroupKFold | lightgbm_meta | 0.224129 | 0.954355 | 0.915161 | 0.981925 | 0.947368 | 0.993159 | 0.990154 | 0.029701 | 5966 | 418 | 83 | 4509 |
| 52.027000 | precision_guard_oof | GroupKFold | lightgbm_meta | 0.962966 | 0.921921 | 0.990029 | 0.821646 | 0.898013 | 0.993159 | 0.990154 | 0.029701 | 6346 | 38 | 819 | 3773 |


## Pipeline 2 Baseline Snapshots Best Rows

| baseline_file | selection | selection_objective | model | strategy | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | fp | fn | tp | tn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pipeline_2_baseline_20260515_135655_pre_exominer_agent10.json | recommended |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| pipeline_2_baseline_20260515_135655_pre_exominer_agent10.json | best_by_roc_auc |  | mean_tree_meta | best_f1_oof | 0.450664 | 0.958728 | 0.934495 | 0.969294 | 0.951577 | 0.992787 | 0.989993 | 312.000000 | 141.000000 | 4451.000000 | 6072.000000 |
| pipeline_2_baseline_20260515_135909_post_agent10_header.json | recommended |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| pipeline_2_baseline_20260515_135909_post_agent10_header.json | best_by_roc_auc |  | mean_tree_meta | best_f1_oof | 0.484558 | 0.958455 | 0.939252 | 0.962979 | 0.950968 | 0.992865 | 0.990171 | 286.000000 | 170.000000 | 4422.000000 | 6098.000000 |
| pipeline_2_baseline_20260515_140254_post_agent10_agent8_cross.json | recommended |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| pipeline_2_baseline_20260515_140254_post_agent10_agent8_cross.json | best_by_roc_auc |  | mean_tree_meta | best_f1_oof | 0.492494 | 0.958637 | 0.940775 | 0.961672 | 0.951109 | 0.992846 | 0.990179 | 278.000000 | 176.000000 | 4416.000000 | 6106.000000 |
| pipeline_2_baseline_20260515_232036_post_tess_agent10_tuned.json | recommended |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| pipeline_2_baseline_20260515_232036_post_tess_agent10_tuned.json | best_by_roc_auc |  | mean_tree_meta | best_f1_oof | 0.530943 | 0.961097 | 0.948332 | 0.959277 | 0.953773 | 0.993532 | 0.991095 | 240.000000 | 187.000000 | 4405.000000 | 6144.000000 |
| pipeline_2_baseline_20260516_140243_with_agent10_exominer_precision_guard.json | recommended | exominer_precision_guard | mean_tree_meta | precision_guard_oof | 0.901895 | 0.919916 | 0.990230 | 0.816638 | 0.895095 | 0.993532 | 0.991095 | 37.000000 | 842.000000 | 3750.000000 | 6347.000000 |
| pipeline_2_baseline_20260516_140243_with_agent10_exominer_precision_guard.json | best_by_roc_auc | exominer_precision_guard | mean_tree_meta | best_f2_oof | 0.285299 | 0.951986 | 0.907723 | 0.985409 | 0.944972 | 0.993532 | 0.991095 | 460.000000 | 67.000000 | 4525.000000 | 5924.000000 |
| pipeline_2_baseline_20260516_140334_without_agent10_exominer_precision_guard.json | recommended | exominer_precision_guard | mean_tree_meta | precision_guard_oof | 0.909002 | 0.914723 | 0.990080 | 0.804225 | 0.887527 | 0.993275 | 0.990683 | 37.000000 | 899.000000 | 3693.000000 | 6347.000000 |
| pipeline_2_baseline_20260516_140334_without_agent10_exominer_precision_guard.json | best_by_roc_auc | exominer_precision_guard | mean_tree_meta | best_f2_oof | 0.303239 | 0.952624 | 0.909823 | 0.984321 | 0.945607 | 0.993275 | 0.990683 | 448.000000 | 72.000000 | 4520.000000 | 5936.000000 |
| pipeline_2_baseline_20260516_140451_final_with_agent10_exominer_precision_guard.json | recommended | exominer_precision_guard | mean_tree_meta | precision_guard_oof | 0.901895 | 0.919916 | 0.990230 | 0.816638 | 0.895095 | 0.993532 | 0.991095 | 37.000000 | 842.000000 | 3750.000000 | 6347.000000 |
| pipeline_2_baseline_20260516_140451_final_with_agent10_exominer_precision_guard.json | best_by_roc_auc | exominer_precision_guard | mean_tree_meta | best_f2_oof | 0.285299 | 0.951986 | 0.907723 | 0.985409 | 0.944972 | 0.993532 | 0.991095 | 460.000000 | 67.000000 | 4525.000000 | 5924.000000 |


## Case 17 Standard Best Rows

| scope | strategy | split_strategy | model | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp | constraint_met | selection |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALL | precision_guard_oof | GroupKFold | lightgbm_meta | 0.967482 | 0.917183 | 0.990152 | 0.810105 | 0.891125 | 0.993444 | 0.990471 | 0.028585 | 6347 | 37 | 872 | 3720 | True | validation_precision_guard |
| ALL | best_f2_oof | Tree OOF average | mean_tree_meta | 0.331492 | 0.956815 | 0.920547 | 0.981490 | 0.950042 | 0.993407 | 0.990876 | 0.029123 | 5995 | 389 | 85 | 4507 | True | discovery_f2 |
| Kepler | precision_guard_oof | GroupKFold | lightgbm_meta | 0.981136 | 0.970336 | 0.990276 | 0.927167 | 0.957683 | 0.997220 | 0.994725 | 0.013815 | 4814 | 25 | 200 | 2546 | True | validation_precision_guard |
| Kepler | best_f2_oof | GroupKFold | logistic_meta | 0.440023 | 0.981015 | 0.963980 | 0.984341 | 0.974054 | 0.996914 | 0.994940 | 0.015039 | 4738 | 101 | 43 | 2703 | True | discovery_f2 |
| K2 | precision_guard_oof | GroupKFold | extra_trees_meta | 0.784535 | 0.967431 | 0.991103 | 0.962003 | 0.976337 | 0.995959 | 0.998063 | 0.019885 | 245 | 5 | 22 | 557 | True | validation_precision_guard |
| K2 | best_f2_oof | OOF AUC weighted blend | auc_weighted_meta | 0.524037 | 0.984318 | 0.979661 | 0.998273 | 0.988879 | 0.996263 | 0.998197 | 0.015266 | 238 | 12 | 1 | 578 | True | discovery_f2 |
| TESS | precision_guard_oof | GroupKFold | lightgbm_meta | 0.989832 | 0.752537 | 0.990698 | 0.504341 | 0.668410 | 0.966287 | 0.965545 | 0.073942 | 1289 | 6 | 628 | 639 | True | validation_precision_guard |
| TESS | best_f2_oof | Tree OOF average | mean_tree_meta | 0.246832 | 0.878610 | 0.823848 | 0.959747 | 0.886620 | 0.963774 | 0.962796 | 0.073737 | 1035 | 260 | 51 | 1216 | True | discovery_f2 |


## Case 17 Standard Router Metrics

| selection | threshold_policy | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| router_validation_precision_guard | mission_specific | 0.919278 | 0.990471 | 0.814895 | 0.894146 | 0.993045 | 0.989461 | 0.028308 | 6348 | 36 | 850 | 3742 |
| router_discovery_f2 | mission_specific | 0.957362 | 0.923409 | 0.979312 | 0.950539 | 0.992944 | 0.990012 | 0.028757 | 6011 | 373 | 95 | 4497 |


## Case 17 Comprehensive Best Rows

| scope | strategy | split_strategy | model | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp | constraint_met | selection |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALL | precision_guard_oof | GroupKFold | lightgbm_deeper_meta | 0.997780 | 0.919278 | 0.990212 | 0.815113 | 0.894171 | 0.993837 | 0.991065 | 0.029915 | 6347 | 37 | 849 | 3743 | True | validation_precision_guard |
| ALL | best_f2_oof | Tree OOF average | mean_tree_meta | 0.246140 | 0.956268 | 0.918908 | 0.982143 | 0.949474 | 0.993537 | 0.990950 | 0.027887 | 5986 | 398 | 82 | 4510 | True | discovery_f2 |
| Kepler | precision_guard_oof | GroupKFold | lightgbm_wide_meta | 0.992958 | 0.974291 | 0.990012 | 0.938456 | 0.963545 | 0.997577 | 0.995704 | 0.014199 | 4813 | 26 | 169 | 2577 | True | validation_precision_guard |
| Kepler | best_f2_oof | OOF AUC weighted blend | auc_weighted_meta | 0.279396 | 0.982070 | 0.962438 | 0.989075 | 0.975575 | 0.997671 | 0.996170 | 0.012711 | 4733 | 106 | 30 | 2716 | True | discovery_f2 |
| K2 | precision_guard_oof | OOF AUC weighted blend | auc_weighted_meta | 0.843979 | 0.968637 | 0.991119 | 0.963731 | 0.977233 | 0.995634 | 0.997748 | 0.015637 | 245 | 5 | 21 | 558 | True | validation_precision_guard |
| K2 | best_f2_oof | GroupKFold | extra_trees_meta | 0.594178 | 0.983112 | 0.978003 | 0.998273 | 0.988034 | 0.995959 | 0.998063 | 0.019885 | 237 | 13 | 1 | 578 | True | discovery_f2 |
| TESS | precision_guard_oof | GroupKFold | lightgbm_meta | 0.989832 | 0.752537 | 0.990698 | 0.504341 | 0.668410 | 0.966287 | 0.965545 | 0.073942 | 1289 | 6 | 628 | 639 | True | validation_precision_guard |
| TESS | best_f2_oof | OOF AUC weighted blend | auc_weighted_meta | 0.265126 | 0.887588 | 0.839224 | 0.955801 | 0.893727 | 0.965470 | 0.964210 | 0.071976 | 1063 | 232 | 56 | 1211 | True | discovery_f2 |


## Case 17 Comprehensive Router Metrics

| selection | threshold_policy | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| router_validation_precision_guard | mission_specific | 0.922103 | 0.990291 | 0.821864 | 0.898251 | 0.992975 | 0.989555 | 0.028252 | 6347 | 37 | 818 | 3774 |
| router_discovery_f2 | mission_specific | 0.960095 | 0.927718 | 0.981054 | 0.953641 | 0.993849 | 0.991316 | 0.027086 | 6033 | 351 | 87 | 4505 |


## Case 17 Comprehensive Dataset Summary

| scope | path | rows | positives | negatives | positive_rate |
| --- | --- | --- | --- | --- | --- |
| ALL | case_studies/case_17_mission_specific_meta/results_comprehensive/datasets/meta_dataset_ALL.csv | 10976 | 4592 | 6384 | 0.418367 |
| Kepler | case_studies/case_17_mission_specific_meta/results_comprehensive/datasets/meta_dataset_Kepler.csv | 7585 | 2746 | 4839 | 0.362030 |
| K2 | case_studies/case_17_mission_specific_meta/results_comprehensive/datasets/meta_dataset_K2.csv | 829 | 579 | 250 | 0.698432 |
| TESS | case_studies/case_17_mission_specific_meta/results_comprehensive/datasets/meta_dataset_TESS.csv | 2562 | 1267 | 1295 | 0.494536 |
