# Case 01 Benchmark Summary

Split strategy: `group`

## Best Model by ROC AUC

| agent | model | roc_auc | f1 | precision | recall |
| --- | --- | --- | --- | --- | --- |
| agent_1_orbital_periodicity | catboost | 0.8750 | 0.7557 | 0.6718 | 0.8634 |
| agent_2_transit_photometry | catboost | 0.8872 | 0.7474 | 0.6428 | 0.8926 |
| agent_3_host_star | catboost | 0.8381 | 0.7151 | 0.6528 | 0.7905 |
| agent_4_planet_plausibility | catboost | 0.8953 | 0.7821 | 0.7034 | 0.8806 |
| agent_5_contamination | xgboost | 0.6564 | 0.3552 | 0.5872 | 0.2546 |
| agent_6_multi_system | random_forest | 0.6806 | 0.5445 | 0.8110 | 0.4098 |
| agent_7_signal_quality | catboost | 0.8023 | 0.6868 | 0.5931 | 0.8156 |
| agent_8_false_positive | logistic_regression | 0.8089 | 0.7286 | 0.5735 | 0.9987 |

## Best Model by F1

| agent | model | f1 | roc_auc | precision | recall |
| --- | --- | --- | --- | --- | --- |
| agent_1_orbital_periodicity | catboost | 0.7557 | 0.8750 | 0.6718 | 0.8634 |
| agent_2_transit_photometry | extra_trees | 0.7626 | 0.8590 | 0.6693 | 0.8859 |
| agent_3_host_star | catboost | 0.7151 | 0.8381 | 0.6528 | 0.7905 |
| agent_4_planet_plausibility | catboost | 0.7821 | 0.8953 | 0.7034 | 0.8806 |
| agent_5_contamination | catboost | 0.5062 | 0.6542 | 0.4755 | 0.5411 |
| agent_6_multi_system | knn | 0.5526 | 0.6778 | 0.3818 | 1.0000 |
| agent_7_signal_quality | catboost | 0.6868 | 0.8023 | 0.5931 | 0.8156 |
| agent_8_false_positive | logistic_regression | 0.7286 | 0.8089 | 0.5735 | 0.9987 |

## Full Results

| agent | agent_display | model | split | n_train | n_test | n_features | train_eval_seconds | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agent_1_orbital_periodicity | Orbital Periodicity | catboost | group | 7834 | 1975 | 6 | 1.2680 | 0.7868 | 0.6718 | 0.8634 | 0.7557 | 0.8750 | 0.7674 | 0.1459 | 903 | 318 | 103 | 651 |
| agent_1_orbital_periodicity | Orbital Periodicity | random_forest | group | 7834 | 1975 | 6 | 1.3420 | 0.7884 | 0.7019 | 0.7745 | 0.7364 | 0.8745 | 0.7764 | 0.1408 | 973 | 248 | 170 | 584 |
| agent_1_orbital_periodicity | Orbital Periodicity | lightgbm | group | 7834 | 1975 | 6 | 11.6950 | 0.7848 | 0.6842 | 0.8103 | 0.7420 | 0.8722 | 0.7668 | 0.1484 | 939 | 282 | 143 | 611 |
| agent_1_orbital_periodicity | Orbital Periodicity | hist_gradient_boosting | group | 7834 | 1975 | 6 | 0.8670 | 0.7899 | 0.7015 | 0.7825 | 0.7398 | 0.8718 | 0.7581 | 0.1422 | 970 | 251 | 164 | 590 |
| agent_1_orbital_periodicity | Orbital Periodicity | xgboost | group | 7834 | 1975 | 6 | 17.0160 | 0.7914 | 0.7050 | 0.7798 | 0.7406 | 0.8713 | 0.7617 | 0.1420 | 975 | 246 | 166 | 588 |
| agent_1_orbital_periodicity | Orbital Periodicity | extra_trees | group | 7834 | 1975 | 6 | 0.5310 | 0.7509 | 0.6234 | 0.8780 | 0.7291 | 0.8505 | 0.7463 | 0.1814 | 821 | 400 | 92 | 662 |
| agent_1_orbital_periodicity | Orbital Periodicity | knn | group | 7834 | 1975 | 6 | 0.0550 | 0.7073 | 0.5982 | 0.7109 | 0.6497 | 0.7912 | 0.6460 | 0.1815 | 861 | 360 | 218 | 536 |
| agent_1_orbital_periodicity | Orbital Periodicity | logistic_regression | group | 7834 | 1975 | 6 | 0.0300 | 0.6314 | 0.5125 | 0.7069 | 0.5942 | 0.6498 | 0.4436 | 0.2352 | 714 | 507 | 221 | 533 |
| agent_2_transit_photometry | Transit Photometry | catboost | group | 7834 | 1975 | 7 | 1.1570 | 0.7696 | 0.6428 | 0.8926 | 0.7474 | 0.8872 | 0.7940 | 0.1376 | 847 | 374 | 81 | 673 |
| agent_2_transit_photometry | Transit Photometry | xgboost | group | 7834 | 1975 | 7 | 18.7150 | 0.7980 | 0.7395 | 0.7268 | 0.7331 | 0.8831 | 0.7856 | 0.1342 | 1028 | 193 | 206 | 548 |
| agent_2_transit_photometry | Transit Photometry | hist_gradient_boosting | group | 7834 | 1975 | 7 | 0.7960 | 0.8005 | 0.7413 | 0.7334 | 0.7373 | 0.8779 | 0.7753 | 0.1381 | 1028 | 193 | 201 | 553 |
| agent_2_transit_photometry | Transit Photometry | lightgbm | group | 7834 | 1975 | 7 | 13.9730 | 0.7762 | 0.6592 | 0.8568 | 0.7451 | 0.8726 | 0.7717 | 0.1483 | 887 | 334 | 108 | 646 |
| agent_2_transit_photometry | Transit Photometry | random_forest | group | 7834 | 1975 | 7 | 1.1650 | 0.7884 | 0.6958 | 0.7918 | 0.7407 | 0.8663 | 0.7378 | 0.1482 | 960 | 261 | 157 | 597 |
| agent_2_transit_photometry | Transit Photometry | extra_trees | group | 7834 | 1975 | 7 | 0.5900 | 0.7894 | 0.6693 | 0.8859 | 0.7626 | 0.8590 | 0.6929 | 0.1598 | 891 | 330 | 86 | 668 |
| agent_2_transit_photometry | Transit Photometry | knn | group | 7834 | 1975 | 7 | 0.0590 | 0.7706 | 0.6833 | 0.7440 | 0.7124 | 0.8427 | 0.6948 | 0.1585 | 961 | 260 | 193 | 561 |
| agent_2_transit_photometry | Transit Photometry | logistic_regression | group | 7834 | 1975 | 7 | 0.0410 | 0.6056 | 0.4898 | 0.7984 | 0.6072 | 0.6714 | 0.4900 | 0.2120 | 594 | 627 | 152 | 602 |
| agent_3_host_star | Host Star | catboost | group | 7834 | 1975 | 9 | 1.2350 | 0.7595 | 0.6528 | 0.7905 | 0.7151 | 0.8381 | 0.7543 | 0.1647 | 904 | 317 | 158 | 596 |
| agent_3_host_star | Host Star | xgboost | group | 7834 | 1975 | 9 | 23.0090 | 0.7610 | 0.6953 | 0.6658 | 0.6802 | 0.8316 | 0.7446 | 0.1623 | 1001 | 220 | 252 | 502 |
| agent_3_host_star | Host Star | hist_gradient_boosting | group | 7834 | 1975 | 9 | 1.0610 | 0.7529 | 0.6842 | 0.6552 | 0.6694 | 0.8269 | 0.7350 | 0.1653 | 993 | 228 | 260 | 494 |
| agent_3_host_star | Host Star | lightgbm | group | 7834 | 1975 | 9 | 14.0010 | 0.7463 | 0.6548 | 0.7095 | 0.6811 | 0.8229 | 0.7363 | 0.1736 | 939 | 282 | 219 | 535 |
| agent_3_host_star | Host Star | random_forest | group | 7834 | 1975 | 9 | 1.2180 | 0.7484 | 0.6797 | 0.6446 | 0.6617 | 0.8224 | 0.7176 | 0.1674 | 992 | 229 | 268 | 486 |
| agent_3_host_star | Host Star | extra_trees | group | 7834 | 1975 | 9 | 0.5380 | 0.7038 | 0.5930 | 0.7149 | 0.6482 | 0.7957 | 0.7127 | 0.1831 | 851 | 370 | 215 | 539 |
| agent_3_host_star | Host Star | knn | group | 7834 | 1975 | 9 | 0.0730 | 0.7332 | 0.6610 | 0.6180 | 0.6388 | 0.7927 | 0.6722 | 0.1826 | 982 | 239 | 288 | 466 |
| agent_3_host_star | Host Star | logistic_regression | group | 7834 | 1975 | 9 | 0.0350 | 0.6744 | 0.5543 | 0.7520 | 0.6382 | 0.7554 | 0.6029 | 0.2041 | 765 | 456 | 187 | 567 |
| agent_4_planet_plausibility | Planet Plausibility | catboost | group | 7834 | 1975 | 3 | 1.1730 | 0.8127 | 0.7034 | 0.8806 | 0.7821 | 0.8953 | 0.7927 | 0.1296 | 941 | 280 | 90 | 664 |
| agent_4_planet_plausibility | Planet Plausibility | hist_gradient_boosting | group | 7834 | 1975 | 3 | 0.8270 | 0.8122 | 0.7338 | 0.7971 | 0.7641 | 0.8883 | 0.7851 | 0.1303 | 1003 | 218 | 153 | 601 |
| agent_4_planet_plausibility | Planet Plausibility | xgboost | group | 7834 | 1975 | 3 | 19.6520 | 0.8111 | 0.7355 | 0.7891 | 0.7614 | 0.8871 | 0.7909 | 0.1310 | 1007 | 214 | 159 | 595 |
| agent_4_planet_plausibility | Planet Plausibility | random_forest | group | 7834 | 1975 | 3 | 1.1570 | 0.8081 | 0.7306 | 0.7878 | 0.7581 | 0.8839 | 0.7826 | 0.1338 | 1002 | 219 | 160 | 594 |
| agent_4_planet_plausibility | Planet Plausibility | lightgbm | group | 7834 | 1975 | 3 | 11.5570 | 0.8051 | 0.7075 | 0.8342 | 0.7657 | 0.8795 | 0.7721 | 0.1381 | 961 | 260 | 125 | 629 |
| agent_4_planet_plausibility | Planet Plausibility | extra_trees | group | 7834 | 1975 | 3 | 0.5710 | 0.8015 | 0.6998 | 0.8408 | 0.7639 | 0.8703 | 0.7643 | 0.1759 | 949 | 272 | 120 | 634 |
| agent_4_planet_plausibility | Planet Plausibility | knn | group | 7834 | 1975 | 3 | 0.0270 | 0.7949 | 0.7355 | 0.7228 | 0.7291 | 0.8644 | 0.7526 | 0.1457 | 1025 | 196 | 209 | 545 |
| agent_4_planet_plausibility | Planet Plausibility | logistic_regression | group | 7834 | 1975 | 3 | 0.0220 | 0.6157 | 0.4978 | 0.7666 | 0.6037 | 0.6593 | 0.4459 | 0.2236 | 638 | 583 | 176 | 578 |
| agent_5_contamination | Contamination | xgboost | group | 7834 | 1975 | 9 | 17.1750 | 0.6471 | 0.5872 | 0.2546 | 0.3552 | 0.6564 | 0.5485 | 0.2179 | 1086 | 135 | 562 | 192 |
| agent_5_contamination | Contamination | catboost | group | 7834 | 1975 | 9 | 1.2560 | 0.5970 | 0.4755 | 0.5411 | 0.5062 | 0.6542 | 0.5443 | 0.2216 | 771 | 450 | 346 | 408 |
| agent_5_contamination | Contamination | hist_gradient_boosting | group | 7834 | 1975 | 9 | 0.8060 | 0.6354 | 0.5462 | 0.2666 | 0.3583 | 0.6467 | 0.5349 | 0.2248 | 1054 | 167 | 553 | 201 |
| agent_5_contamination | Contamination | extra_trees | group | 7834 | 1975 | 9 | 0.6020 | 0.6213 | 0.5053 | 0.3780 | 0.4325 | 0.6353 | 0.5141 | 0.2270 | 942 | 279 | 469 | 285 |
| agent_5_contamination | Contamination | random_forest | group | 7834 | 1975 | 9 | 1.2590 | 0.6294 | 0.5243 | 0.3143 | 0.3930 | 0.6327 | 0.5033 | 0.2382 | 1006 | 215 | 517 | 237 |
| agent_5_contamination | Contamination | lightgbm | group | 7834 | 1975 | 9 | 11.3370 | 0.6020 | 0.4771 | 0.4430 | 0.4594 | 0.6280 | 0.5153 | 0.2463 | 855 | 366 | 420 | 334 |
| agent_5_contamination | Contamination | knn | group | 7834 | 1975 | 9 | 0.0990 | 0.6187 | 0.5009 | 0.3541 | 0.4149 | 0.6221 | 0.4939 | 0.2434 | 955 | 266 | 487 | 267 |
| agent_5_contamination | Contamination | logistic_regression | group | 7834 | 1975 | 9 | 0.0420 | 0.5742 | 0.4485 | 0.5027 | 0.4740 | 0.6042 | 0.4719 | 0.2409 | 755 | 466 | 375 | 379 |
| agent_6_multi_system | Multi-System | random_forest | group | 7834 | 1975 | 3 | 1.1280 | 0.7382 | 0.8110 | 0.4098 | 0.5445 | 0.6806 | 0.5920 | 0.2027 | 1149 | 72 | 445 | 309 |
| agent_6_multi_system | Multi-System | extra_trees | group | 7834 | 1975 | 3 | 0.4950 | 0.7382 | 0.8110 | 0.4098 | 0.5445 | 0.6806 | 0.5920 | 0.2027 | 1149 | 72 | 445 | 309 |
| agent_6_multi_system | Multi-System | hist_gradient_boosting | group | 7834 | 1975 | 3 | 0.3300 | 0.7382 | 0.8110 | 0.4098 | 0.5445 | 0.6806 | 0.5920 | 0.1905 | 1149 | 72 | 445 | 309 |
| agent_6_multi_system | Multi-System | lightgbm | group | 7834 | 1975 | 3 | 1.1400 | 0.7382 | 0.8110 | 0.4098 | 0.5445 | 0.6806 | 0.5920 | 0.2026 | 1149 | 72 | 445 | 309 |
| agent_6_multi_system | Multi-System | xgboost | group | 7834 | 1975 | 3 | 31.8190 | 0.7382 | 0.8110 | 0.4098 | 0.5445 | 0.6806 | 0.5920 | 0.1904 | 1149 | 72 | 445 | 309 |
| agent_6_multi_system | Multi-System | catboost | group | 7834 | 1975 | 3 | 0.8240 | 0.7382 | 0.8110 | 0.4098 | 0.5445 | 0.6806 | 0.5920 | 0.2027 | 1149 | 72 | 445 | 309 |
| agent_6_multi_system | Multi-System | logistic_regression | group | 7834 | 1975 | 3 | 0.0190 | 0.7382 | 0.8110 | 0.4098 | 0.5445 | 0.6802 | 0.5875 | 0.2036 | 1149 | 72 | 445 | 309 |
| agent_6_multi_system | Multi-System | knn | group | 7834 | 1975 | 3 | 0.0930 | 0.3818 | 0.3818 | 1.0000 | 0.5526 | 0.6778 | 0.5755 | 0.2491 | 0 | 1221 | 0 | 754 |
| agent_7_signal_quality | Signal Quality | catboost | group | 7834 | 1975 | 3 | 1.1260 | 0.7159 | 0.5931 | 0.8156 | 0.6868 | 0.8023 | 0.6622 | 0.1830 | 799 | 422 | 139 | 615 |
| agent_7_signal_quality | Signal Quality | xgboost | group | 7834 | 1975 | 3 | 40.6040 | 0.7276 | 0.6403 | 0.6538 | 0.6470 | 0.7921 | 0.6431 | 0.1793 | 944 | 277 | 261 | 493 |
| agent_7_signal_quality | Signal Quality | hist_gradient_boosting | group | 7834 | 1975 | 3 | 0.8630 | 0.7266 | 0.6358 | 0.6645 | 0.6498 | 0.7914 | 0.6422 | 0.1796 | 934 | 287 | 253 | 501 |
| agent_7_signal_quality | Signal Quality | extra_trees | group | 7834 | 1975 | 3 | 0.5730 | 0.7165 | 0.6021 | 0.7586 | 0.6714 | 0.7859 | 0.6268 | 0.1893 | 843 | 378 | 182 | 572 |
| agent_7_signal_quality | Signal Quality | lightgbm | group | 7834 | 1975 | 3 | 12.9630 | 0.6881 | 0.5687 | 0.7573 | 0.6496 | 0.7753 | 0.6298 | 0.1972 | 788 | 433 | 183 | 571 |
| agent_7_signal_quality | Signal Quality | random_forest | group | 7834 | 1975 | 3 | 1.3270 | 0.7139 | 0.6140 | 0.6751 | 0.6431 | 0.7641 | 0.6081 | 0.1985 | 901 | 320 | 245 | 509 |
| agent_7_signal_quality | Signal Quality | knn | group | 7834 | 1975 | 3 | 0.0320 | 0.7048 | 0.6157 | 0.6034 | 0.6095 | 0.7506 | 0.5854 | 0.2037 | 937 | 284 | 299 | 455 |
| agent_7_signal_quality | Signal Quality | logistic_regression | group | 7834 | 1975 | 3 | 0.0250 | 0.5666 | 0.4661 | 0.9297 | 0.6209 | 0.6133 | 0.4570 | 0.2279 | 418 | 803 | 53 | 701 |
| agent_8_false_positive | False-Positive Control | logistic_regression | group | 7834 | 1975 | 5 | 0.0280 | 0.7159 | 0.5735 | 0.9987 | 0.7286 | 0.8089 | 0.6194 | 0.1691 | 661 | 560 | 1 | 753 |
| agent_8_false_positive | False-Positive Control | random_forest | group | 7834 | 1975 | 5 | 1.2480 | 0.7159 | 0.5735 | 0.9987 | 0.7286 | 0.8089 | 0.6194 | 0.1692 | 661 | 560 | 1 | 753 |
| agent_8_false_positive | False-Positive Control | extra_trees | group | 7834 | 1975 | 5 | 0.5650 | 0.7159 | 0.5735 | 0.9987 | 0.7286 | 0.8089 | 0.6194 | 0.1692 | 661 | 560 | 1 | 753 |
| agent_8_false_positive | False-Positive Control | hist_gradient_boosting | group | 7834 | 1975 | 5 | 0.2570 | 0.7159 | 0.5735 | 0.9987 | 0.7286 | 0.8089 | 0.6194 | 0.1593 | 661 | 560 | 1 | 753 |
| agent_8_false_positive | False-Positive Control | lightgbm | group | 7834 | 1975 | 5 | 1.4890 | 0.7159 | 0.5735 | 0.9987 | 0.7286 | 0.8089 | 0.6194 | 0.1692 | 661 | 560 | 1 | 753 |
| agent_8_false_positive | False-Positive Control | xgboost | group | 7834 | 1975 | 5 | 9.7250 | 0.7159 | 0.5735 | 0.9987 | 0.7286 | 0.8089 | 0.6194 | 0.1593 | 661 | 560 | 1 | 753 |
| agent_8_false_positive | False-Positive Control | catboost | group | 7834 | 1975 | 5 | 0.6670 | 0.7159 | 0.5735 | 0.9987 | 0.7286 | 0.8089 | 0.6194 | 0.1692 | 661 | 560 | 1 | 753 |
| agent_8_false_positive | False-Positive Control | knn | group | 7834 | 1975 | 5 | 0.0930 | 0.7342 | 0.6398 | 0.6950 | 0.6662 | 0.7713 | 0.5868 | 0.2521 | 926 | 295 | 230 | 524 |
