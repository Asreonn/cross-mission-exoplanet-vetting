# Case 03 Meta-Ensemble Summary

Split strategy: `group`

## Test Metrics

| model | split | n_train | n_test | train_eval_seconds | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mean_probability | group | 7834 | 1975 | 523.8320 | 0.5000 | 0.8856 | 0.8084 | 0.9178 | 0.8596 | 0.9567 | 0.9254 | 0.1214 | 1057 | 164 | 62 | 692 |
| logistic_meta | group | 7834 | 1975 | 523.8320 | 0.5000 | 0.9109 | 0.8384 | 0.9496 | 0.8905 | 0.9737 | 0.9496 | 0.0659 | 1083 | 138 | 38 | 716 |
| lightgbm_meta | group | 7834 | 1975 | 523.8320 | 0.5000 | 0.9190 | 0.8553 | 0.9483 | 0.8994 | 0.9773 | 0.9571 | 0.0585 | 1100 | 121 | 39 | 715 |

## Meta Feature Importance

| meta_model | agent | importance |
| --- | --- | --- |
| logistic_meta | agent_1_orbital_periodicity | 2.0647 |
| logistic_meta | agent_2_transit_photometry | 1.2582 |
| logistic_meta | agent_3_host_star | 2.0545 |
| logistic_meta | agent_4_planet_plausibility | 2.4139 |
| logistic_meta | agent_5_contamination | 0.0509 |
| logistic_meta | agent_6_multi_system | 2.3668 |
| logistic_meta | agent_7_signal_quality | 0.8893 |
| logistic_meta | agent_8_false_positive | 6.4478 |
| lightgbm_meta | agent_1_orbital_periodicity | 911.0000 |
| lightgbm_meta | agent_2_transit_photometry | 909.0000 |
| lightgbm_meta | agent_3_host_star | 1187.0000 |
| lightgbm_meta | agent_4_planet_plausibility | 1098.0000 |
| lightgbm_meta | agent_5_contamination | 985.0000 |
| lightgbm_meta | agent_6_multi_system | 816.0000 |
| lightgbm_meta | agent_7_signal_quality | 837.0000 |
| lightgbm_meta | agent_8_false_positive | 757.0000 |
