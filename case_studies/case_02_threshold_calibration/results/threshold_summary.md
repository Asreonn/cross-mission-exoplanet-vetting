# Case 02 Threshold Calibration Summary

Split strategy: `group`

## Best-F1 Validation Thresholds

| agent | threshold | f1 | precision | recall | roc_auc | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agent_1_orbital_periodicity | 0.3286 | 0.7489 | 0.6507 | 0.8820 | 0.8645 | 864 | 357 | 89 | 665 |
| agent_2_transit_photometry | 0.1796 | 0.7475 | 0.6186 | 0.9443 | 0.8711 | 782 | 439 | 42 | 712 |
| agent_3_host_star | 0.2479 | 0.6843 | 0.5860 | 0.8223 | 0.8162 | 783 | 438 | 134 | 620 |
| agent_4_planet_plausibility | 0.3086 | 0.7694 | 0.6680 | 0.9072 | 0.8803 | 881 | 340 | 70 | 684 |
| agent_5_contamination | 0.1974 | 0.5675 | 0.4398 | 0.7997 | 0.6345 | 453 | 768 | 151 | 603 |
| agent_6_multi_system | 0.4037 | 0.5526 | 0.3818 | 1.0000 | 0.6809 | 0 | 1221 | 0 | 754 |
| agent_7_signal_quality | 0.4327 | 0.6641 | 0.5712 | 0.7931 | 0.7756 | 772 | 449 | 156 | 598 |
| agent_8_false_positive | 0.6407 | 0.7286 | 0.5735 | 0.9987 | 0.8089 | 661 | 560 | 1 | 753 |

## Agent 6 and Agent 8 Domain Rules

| agent | rule | accuracy | precision | recall | f1 | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agent_6_multi_system | multiplicity_boost_num_planets_gt_1 | 0.7382 | 0.8110 | 0.4098 | 0.5445 | 1149 | 72 | 445 | 309 |
| agent_6_multi_system | high_confidence_multiplicity_num_planets_ge_3 | 0.6957 | 0.9527 | 0.2135 | 0.3489 | 1213 | 8 | 593 | 161 |
| agent_8_false_positive | positive_if_no_false_positive_flags | 0.7159 | 0.5735 | 0.9987 | 0.7286 | 661 | 560 | 1 | 753 |
| agent_8_false_positive | false_positive_risk_if_any_flag | 0.7159 | 0.9985 | 0.5414 | 0.7021 | 753 | 1 | 560 | 661 |
