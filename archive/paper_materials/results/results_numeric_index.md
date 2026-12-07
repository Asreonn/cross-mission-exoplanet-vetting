# Paper Results Numeric Index

Raw numeric tables for manuscript drafting. No interpretive claims are added here.

## Final Metrics Compact

| label | scope | selection | model | strategy | threshold | n | positives | negatives | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | ece | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALL / validation_precision_guard | ALL | validation_precision_guard | lightgbm_deeper_meta | precision_guard_oof | 0.997780 | 10976 | 4592 | 6384 | 0.919278 | 0.990212 | 0.815113 | 0.894171 | 0.993837 | 0.991065 | 0.029915 | 0.023220 | 6347 | 37 | 849 | 3743 |
| ALL / discovery_f2 | ALL | discovery_f2 | mean_tree_meta | best_f2_oof | 0.246140 | 10976 | 4592 | 6384 | 0.956268 | 0.918908 | 0.982143 | 0.949474 | 0.993537 | 0.990950 | 0.027887 | 0.006518 | 5986 | 398 | 82 | 4510 |
| Kepler / validation_precision_guard | Kepler | validation_precision_guard | lightgbm_wide_meta | precision_guard_oof | 0.992958 | 7585 | 2746 | 4839 | 0.974291 | 0.990012 | 0.938456 | 0.963545 | 0.997577 | 0.995704 | 0.014199 | 0.012177 | 4813 | 26 | 169 | 2577 |
| Kepler / discovery_f2 | Kepler | discovery_f2 | auc_weighted_meta | best_f2_oof | 0.279396 | 7585 | 2746 | 4839 | 0.982070 | 0.962438 | 0.989075 | 0.975575 | 0.997671 | 0.996170 | 0.012711 | 0.003742 | 4733 | 106 | 30 | 2716 |
| K2 / validation_precision_guard | K2 | validation_precision_guard | auc_weighted_meta | precision_guard_oof | 0.843979 | 829 | 579 | 250 | 0.968637 | 0.991119 | 0.963731 | 0.977233 | 0.995634 | 0.997748 | 0.015637 | 0.017511 | 245 | 5 | 21 | 558 |
| K2 / discovery_f2 | K2 | discovery_f2 | extra_trees_meta | best_f2_oof | 0.594178 | 829 | 579 | 250 | 0.983112 | 0.978003 | 0.998273 | 0.988034 | 0.995959 | 0.998063 | 0.019885 | 0.036521 | 237 | 13 | 1 | 578 |
| TESS / validation_precision_guard | TESS | validation_precision_guard | lightgbm_meta | precision_guard_oof | 0.989832 | 2562 | 1267 | 1295 | 0.752537 | 0.990698 | 0.504341 | 0.668410 | 0.966287 | 0.965545 | 0.073942 | 0.037340 | 1289 | 6 | 628 | 639 |
| TESS / discovery_f2 | TESS | discovery_f2 | auc_weighted_meta | best_f2_oof | 0.265126 | 2562 | 1267 | 1295 | 0.887588 | 0.839224 | 0.955801 | 0.893727 | 0.965470 | 0.964210 | 0.071976 | 0.016304 | 1063 | 232 | 56 | 1211 |
| ROUTED_ALL / router_validation_precision_guard | ROUTED_ALL | router_validation_precision_guard | mission_router | router_validation_precision_guard | 0.992958 | 10976 | 4592 | 6384 | 0.922103 | 0.990291 | 0.821864 | 0.898251 | 0.992975 | 0.989555 | 0.028252 | 0.016147 | 6347 | 37 | 818 | 3774 |
| ROUTED_ALL / router_discovery_f2 | ROUTED_ALL | router_discovery_f2 | mission_router | router_discovery_f2 | 0.279396 | 10976 | 4592 | 6384 | 0.960095 | 0.927718 | 0.981054 | 0.953641 | 0.993849 | 0.991316 | 0.027086 | 0.006696 | 6033 | 351 | 87 | 4505 |


## Agent Metric Ranking

| agent | model | split_strategy | selected_threshold | auc | f1 | precision | recall | low_signal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agent_2_transit_photometry | weighted_ensemble | GroupKFold | 0.493459 | 0.934154 | 0.844765 | 0.790843 | 0.906577 | False |
| agent_4_planet_plausibility | weighted_ensemble | GroupKFold | 0.497889 | 0.924985 | 0.825419 | 0.774175 | 0.883929 | False |
| agent_7_signal_quality | weighted_ensemble | GroupKFold | 0.533425 | 0.923458 | 0.817687 | 0.773036 | 0.867814 | False |
| agent_1_orbital_periodicity | weighted_ensemble | GroupKFold | 0.507700 | 0.920035 | 0.805930 | 0.769094 | 0.846472 | False |
| agent_3_host_star | catboost | GroupKFold | 0.441074 | 0.886157 | 0.776999 | 0.702251 | 0.869556 | False |
| agent_8_false_positive | weighted_ensemble | GroupKFold | 0.569260 | 0.866462 | 0.793662 | 0.673811 | 0.965375 | False |
| agent_5_contamination | weighted_ensemble | GroupKFold | 0.453392 | 0.836374 | 0.723576 | 0.675543 | 0.778963 | True |
| agent_6_multi_system | weighted_ensemble | GroupKFold | 0.378478 | 0.707863 | 0.594022 | 0.476799 | 0.787674 | False |


## Bootstrap Metric CI

| label | scope | selection | model | metric | mean | std | ci_low_2_5 | ci_high_97_5 | iterations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALL / validation_precision_guard | ALL | validation_precision_guard | lightgbm_deeper_meta | accuracy | 0.919424 | 0.002496 | 0.914470 | 0.924016 | 250 |
| ALL / validation_precision_guard | ALL | validation_precision_guard | lightgbm_deeper_meta | precision | 0.990271 | 0.001698 | 0.986797 | 0.993422 | 250 |
| ALL / validation_precision_guard | ALL | validation_precision_guard | lightgbm_deeper_meta | recall | 0.815452 | 0.005369 | 0.806096 | 0.826386 | 250 |
| ALL / validation_precision_guard | ALL | validation_precision_guard | lightgbm_deeper_meta | f1 | 0.894390 | 0.003364 | 0.888299 | 0.901080 | 250 |
| ALL / validation_precision_guard | ALL | validation_precision_guard | lightgbm_deeper_meta | roc_auc | 0.993814 | 0.000512 | 0.992833 | 0.994831 | 250 |
| ALL / validation_precision_guard | ALL | validation_precision_guard | lightgbm_deeper_meta | avg_precision | 0.991045 | 0.000828 | 0.989434 | 0.992693 | 250 |
| ALL / validation_precision_guard | ALL | validation_precision_guard | lightgbm_deeper_meta | brier | 0.030045 | 0.001395 | 0.027489 | 0.032837 | 250 |
| ALL / validation_precision_guard | ALL | validation_precision_guard | lightgbm_deeper_meta | ece | 0.023809 | 0.001468 | 0.021109 | 0.026763 | 250 |
| ALL / validation_precision_guard | ALL | validation_precision_guard | lightgbm_deeper_meta | fp | 36.792000 | 6.420719 | 25.000000 | 49.775000 | 250 |
| ALL / validation_precision_guard | ALL | validation_precision_guard | lightgbm_deeper_meta | fn | 847.612000 | 26.458679 | 800.225000 | 898.000000 | 250 |
| ALL / discovery_f2 | ALL | discovery_f2 | mean_tree_meta | accuracy | 0.956321 | 0.001963 | 0.952736 | 0.959892 | 250 |
| ALL / discovery_f2 | ALL | discovery_f2 | mean_tree_meta | precision | 0.918856 | 0.004065 | 0.911502 | 0.926357 | 250 |
| ALL / discovery_f2 | ALL | discovery_f2 | mean_tree_meta | recall | 0.982445 | 0.001895 | 0.977865 | 0.985613 | 250 |
| ALL / discovery_f2 | ALL | discovery_f2 | mean_tree_meta | f1 | 0.949581 | 0.002354 | 0.945410 | 0.953800 | 250 |
| ALL / discovery_f2 | ALL | discovery_f2 | mean_tree_meta | roc_auc | 0.993552 | 0.000547 | 0.992481 | 0.994551 | 250 |
| ALL / discovery_f2 | ALL | discovery_f2 | mean_tree_meta | avg_precision | 0.990959 | 0.000803 | 0.989545 | 0.992530 | 250 |
| ALL / discovery_f2 | ALL | discovery_f2 | mean_tree_meta | brier | 0.027862 | 0.001147 | 0.025939 | 0.029950 | 250 |
| ALL / discovery_f2 | ALL | discovery_f2 | mean_tree_meta | ece | 0.007777 | 0.001202 | 0.005427 | 0.009894 | 250 |
| ALL / discovery_f2 | ALL | discovery_f2 | mean_tree_meta | fp | 398.732000 | 19.998097 | 361.225000 | 435.775000 | 250 |
| ALL / discovery_f2 | ALL | discovery_f2 | mean_tree_meta | fn | 80.692000 | 8.817490 | 66.000000 | 102.000000 | 250 |
| Kepler / validation_precision_guard | Kepler | validation_precision_guard | lightgbm_wide_meta | accuracy | 0.974388 | 0.001850 | 0.970527 | 0.978187 | 250 |
| Kepler / validation_precision_guard | Kepler | validation_precision_guard | lightgbm_wide_meta | precision | 0.990109 | 0.001833 | 0.986656 | 0.993758 | 250 |
| Kepler / validation_precision_guard | Kepler | validation_precision_guard | lightgbm_wide_meta | recall | 0.938602 | 0.004667 | 0.929651 | 0.947529 | 250 |
| Kepler / validation_precision_guard | Kepler | validation_precision_guard | lightgbm_wide_meta | f1 | 0.963662 | 0.002675 | 0.958392 | 0.969323 | 250 |
| Kepler / validation_precision_guard | Kepler | validation_precision_guard | lightgbm_wide_meta | roc_auc | 0.997615 | 0.000475 | 0.996616 | 0.998404 | 250 |
| Kepler / validation_precision_guard | Kepler | validation_precision_guard | lightgbm_wide_meta | avg_precision | 0.995758 | 0.000793 | 0.993894 | 0.997200 | 250 |
| Kepler / validation_precision_guard | Kepler | validation_precision_guard | lightgbm_wide_meta | brier | 0.014179 | 0.001231 | 0.012098 | 0.016572 | 250 |
| Kepler / validation_precision_guard | Kepler | validation_precision_guard | lightgbm_wide_meta | ece | 0.012589 | 0.001301 | 0.010063 | 0.015049 | 250 |
| Kepler / validation_precision_guard | Kepler | validation_precision_guard | lightgbm_wide_meta | fp | 25.732000 | 4.760549 | 16.225000 | 35.000000 | 250 |
| Kepler / validation_precision_guard | Kepler | validation_precision_guard | lightgbm_wide_meta | fn | 168.532000 | 13.033513 | 144.000000 | 194.000000 | 250 |
| Kepler / discovery_f2 | Kepler | discovery_f2 | auc_weighted_meta | accuracy | 0.982191 | 0.001448 | 0.979331 | 0.984677 | 250 |
| Kepler / discovery_f2 | Kepler | discovery_f2 | auc_weighted_meta | precision | 0.962621 | 0.003600 | 0.955521 | 0.969020 | 250 |
| Kepler / discovery_f2 | Kepler | discovery_f2 | auc_weighted_meta | recall | 0.989111 | 0.001998 | 0.984870 | 0.993037 | 250 |
| Kepler / discovery_f2 | Kepler | discovery_f2 | auc_weighted_meta | f1 | 0.975682 | 0.002017 | 0.971896 | 0.979288 | 250 |
| Kepler / discovery_f2 | Kepler | discovery_f2 | auc_weighted_meta | roc_auc | 0.997670 | 0.000471 | 0.996698 | 0.998513 | 250 |
| Kepler / discovery_f2 | Kepler | discovery_f2 | auc_weighted_meta | avg_precision | 0.996154 | 0.000675 | 0.994817 | 0.997414 | 250 |
| Kepler / discovery_f2 | Kepler | discovery_f2 | auc_weighted_meta | brier | 0.012700 | 0.001015 | 0.010720 | 0.014686 | 250 |
| Kepler / discovery_f2 | Kepler | discovery_f2 | auc_weighted_meta | ece | 0.005504 | 0.000980 | 0.003704 | 0.007280 | 250 |
| Kepler / discovery_f2 | Kepler | discovery_f2 | auc_weighted_meta | fp | 105.244000 | 10.227555 | 88.000000 | 125.000000 | 250 |
| Kepler / discovery_f2 | Kepler | discovery_f2 | auc_weighted_meta | fn | 29.836000 | 5.461172 | 19.000000 | 41.000000 | 250 |


## Paired Delta CI

| comparison | metric | mean_delta | std | ci_low_2_5 | ci_high_97_5 | iterations |
| --- | --- | --- | --- | --- | --- | --- |
| routed_discovery_minus_all_discovery | accuracy | 0.003785 | 0.001069 | 0.001822 | 0.006043 | 250 |
| routed_discovery_minus_all_discovery | precision | 0.008715 | 0.002010 | 0.005119 | 0.013005 | 250 |
| routed_discovery_minus_all_discovery | recall | -0.001076 | 0.001229 | -0.003697 | 0.001107 | 250 |
| routed_discovery_minus_all_discovery | f1 | 0.004122 | 0.001206 | 0.001880 | 0.006594 | 250 |
| routed_discovery_minus_all_discovery | roc_auc | 0.000314 | 0.000154 | 0.000020 | 0.000608 | 250 |
| routed_discovery_minus_all_discovery | avg_precision | 0.000359 | 0.000261 | -0.000159 | 0.000854 | 250 |
| routed_discovery_minus_all_discovery | brier | -0.000820 | 0.000360 | -0.001525 | -0.000141 | 250 |
| routed_discovery_minus_all_discovery | ece | 0.000186 | 0.001395 | -0.002492 | 0.002825 | 250 |
| routed_discovery_minus_all_discovery | fp | -46.480000 | 10.611882 | -68.775000 | -27.225000 | 250 |
| routed_discovery_minus_all_discovery | fn | 4.936000 | 5.623736 | -5.000000 | 17.000000 | 250 |
| routed_validation_minus_all_validation | accuracy | 0.002863 | 0.001780 | -0.000799 | 0.006104 | 250 |
| routed_validation_minus_all_validation | precision | 0.000069 | 0.001190 | -0.002208 | 0.002609 | 250 |
| routed_validation_minus_all_validation | recall | 0.006846 | 0.004196 | -0.002097 | 0.014330 | 250 |
| routed_validation_minus_all_validation | f1 | 0.004130 | 0.002552 | -0.001237 | 0.008711 | 250 |
| routed_validation_minus_all_validation | roc_auc | -0.000854 | 0.000245 | -0.001368 | -0.000408 | 250 |
| routed_validation_minus_all_validation | avg_precision | -0.001486 | 0.000474 | -0.002434 | -0.000658 | 250 |
| routed_validation_minus_all_validation | brier | -0.001668 | 0.000647 | -0.002866 | -0.000438 | 250 |
| routed_validation_minus_all_validation | ece | -0.006829 | 0.001204 | -0.009172 | -0.004608 | 250 |
| routed_validation_minus_all_validation | fp | 0.048000 | 4.574868 | -9.775000 | 9.000000 | 250 |
| routed_validation_minus_all_validation | fn | -31.468000 | 19.263992 | -66.775000 | 9.775000 | 250 |
| kepler_discovery_f2_minus_all_same_mission_rows | accuracy | 0.001390 | 0.000908 | -0.000132 | 0.003164 | 250 |
| kepler_discovery_f2_minus_all_same_mission_rows | precision | 0.004363 | 0.001809 | 0.001343 | 0.008393 | 250 |
| kepler_discovery_f2_minus_all_same_mission_rows | recall | -0.000880 | 0.001321 | -0.003413 | 0.001819 | 250 |
| kepler_discovery_f2_minus_all_same_mission_rows | f1 | 0.001821 | 0.001229 | -0.000236 | 0.004273 | 250 |
| kepler_discovery_f2_minus_all_same_mission_rows | roc_auc | 0.000291 | 0.000111 | 0.000093 | 0.000490 | 250 |
| kepler_discovery_f2_minus_all_same_mission_rows | avg_precision | 0.000447 | 0.000216 | -0.000003 | 0.000844 | 250 |
| kepler_discovery_f2_minus_all_same_mission_rows | brier | -0.000705 | 0.000292 | -0.001273 | -0.000209 | 250 |
| kepler_discovery_f2_minus_all_same_mission_rows | ece | -0.000839 | 0.001150 | -0.002910 | 0.001430 | 250 |
| kepler_discovery_f2_minus_all_same_mission_rows | fp | -12.956000 | 5.290180 | -24.000000 | -4.000000 | 250 |
| kepler_discovery_f2_minus_all_same_mission_rows | fn | 2.416000 | 3.627614 | -5.000000 | 9.000000 | 250 |
| kepler_validation_precision_guard_minus_all_same_mission_rows | accuracy | 0.013400 | 0.001522 | 0.010679 | 0.016450 | 250 |
| kepler_validation_precision_guard_minus_all_same_mission_rows | precision | -0.002359 | 0.001363 | -0.005383 | 0.000295 | 250 |
| kepler_validation_precision_guard_minus_all_same_mission_rows | recall | 0.039599 | 0.003859 | 0.031934 | 0.047542 | 250 |
| kepler_validation_precision_guard_minus_all_same_mission_rows | f1 | 0.020251 | 0.002255 | 0.015939 | 0.024700 | 250 |
| kepler_validation_precision_guard_minus_all_same_mission_rows | roc_auc | 0.000206 | 0.000136 | -0.000022 | 0.000477 | 250 |
| kepler_validation_precision_guard_minus_all_same_mission_rows | avg_precision | 0.000239 | 0.000319 | -0.000337 | 0.000892 | 250 |
| kepler_validation_precision_guard_minus_all_same_mission_rows | brier | 0.000148 | 0.000493 | -0.000799 | 0.001127 | 250 |
| kepler_validation_precision_guard_minus_all_same_mission_rows | ece | 0.000385 | 0.000776 | -0.001185 | 0.001894 | 250 |
| kepler_validation_precision_guard_minus_all_same_mission_rows | fp | 7.040000 | 3.573441 | 0.000000 | 15.000000 | 250 |
| kepler_validation_precision_guard_minus_all_same_mission_rows | fn | -108.676000 | 10.855524 | -130.775000 | -88.000000 | 250 |


## Error Type Summary

| label | FN | FP | TN | TP |
| --- | --- | --- | --- | --- |
| ALL / discovery_f2 | 82 | 398 | 5986 | 4510 |
| ALL / validation_precision_guard | 849 | 37 | 6347 | 3743 |
| K2 / discovery_f2 | 1 | 13 | 237 | 578 |
| K2 / validation_precision_guard | 21 | 5 | 245 | 558 |
| Kepler / discovery_f2 | 30 | 106 | 4733 | 2716 |
| Kepler / validation_precision_guard | 169 | 26 | 4813 | 2577 |
| ROUTED_ALL / router_discovery_f2 | 87 | 351 | 6033 | 4505 |
| ROUTED_ALL / router_validation_precision_guard | 818 | 37 | 6347 | 3774 |
| TESS / discovery_f2 | 56 | 232 | 1063 | 1211 |
| TESS / validation_precision_guard | 628 | 6 | 1289 | 639 |


## Domain Adaptation LOMO

| held_mission | mode | n_train | n_test | roc_auc | avg_precision | accuracy | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K2 | raw_features | 10147 | 829 | 0.989554 | 0.994717 | 0.954162 | 0.977072 | 0.956822 | 0.966841 |
| K2 | mission_rank_normalized | 10147 | 829 | 0.985948 | 0.992378 | 0.856454 | 0.989362 | 0.803109 | 0.886559 |
| Kepler | raw_features | 3391 | 7585 | 0.964455 | 0.940793 | 0.899934 | 0.859313 | 0.865259 | 0.862275 |
| Kepler | mission_rank_normalized | 3391 | 7585 | 0.962601 | 0.934108 | 0.802241 | 0.648829 | 0.989075 | 0.783612 |
| TESS | raw_features | 8414 | 2562 | 0.915248 | 0.913315 | 0.784934 | 0.712842 | 0.946330 | 0.813157 |
| TESS | mission_rank_normalized | 8414 | 2562 | 0.893274 | 0.882639 | 0.797034 | 0.729564 | 0.936859 | 0.820318 |

