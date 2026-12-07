# Case 07 Agent Ablation Summary

Split strategy: `group`

Positive `delta_auc_vs_full` means performance dropped when that agent was removed.

## Results

| experiment | split | n_train | n_test | train_eval_seconds | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp | removed_agent | kept_agents | delta_auc_vs_full |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full_mean_ensemble | group | 7834 | 1975 | 77.5580 | 0.8851 | 0.8089 | 0.9151 | 0.8587 | 0.9564 | 0.9237 | 0.1213 | 1058 | 163 | 64 | 690 | nan | nan | nan |
| full_logistic_meta | group | 7834 | 1975 | 77.5580 | 0.8714 | 0.8709 | 0.7785 | 0.8221 | 0.9461 | 0.9056 | 0.1037 | 1134 | 87 | 167 | 587 | nan | nan | nan |
| remove_agent_1_orbital_periodicity | group | 7834 | 1975 | 77.5580 | 0.8633 | 0.8678 | 0.7573 | 0.8088 | 0.9453 | 0.8965 | 0.1044 | 1134 | 87 | 183 | 571 | agent_1_orbital_periodicity | agent_2_transit_photometry,agent_3_host_star,agent_4_planet_plausibility,agent_5_contamination,agent_6_multi_system,agent_7_signal_quality,agent_8_false_positive | 0.0008 |
| remove_agent_2_transit_photometry | group | 7834 | 1975 | 77.5580 | 0.8643 | 0.8660 | 0.7626 | 0.8110 | 0.9438 | 0.9023 | 0.1065 | 1132 | 89 | 179 | 575 | agent_2_transit_photometry | agent_1_orbital_periodicity,agent_3_host_star,agent_4_planet_plausibility,agent_5_contamination,agent_6_multi_system,agent_7_signal_quality,agent_8_false_positive | 0.0022 |
| remove_agent_3_host_star | group | 7834 | 1975 | 77.5580 | 0.8643 | 0.8542 | 0.7772 | 0.8139 | 0.9403 | 0.9015 | 0.1073 | 1121 | 100 | 168 | 586 | agent_3_host_star | agent_1_orbital_periodicity,agent_2_transit_photometry,agent_4_planet_plausibility,agent_5_contamination,agent_6_multi_system,agent_7_signal_quality,agent_8_false_positive | 0.0058 |
| remove_agent_4_planet_plausibility | group | 7834 | 1975 | 77.5580 | 0.8506 | 0.8483 | 0.7414 | 0.7912 | 0.9317 | 0.8785 | 0.1184 | 1121 | 100 | 195 | 559 | agent_4_planet_plausibility | agent_1_orbital_periodicity,agent_2_transit_photometry,agent_3_host_star,agent_5_contamination,agent_6_multi_system,agent_7_signal_quality,agent_8_false_positive | 0.0144 |
| remove_agent_5_contamination | group | 7834 | 1975 | 77.5580 | 0.8896 | 0.8775 | 0.8263 | 0.8511 | 0.9553 | 0.9186 | 0.0893 | 1134 | 87 | 131 | 623 | agent_5_contamination | agent_1_orbital_periodicity,agent_2_transit_photometry,agent_3_host_star,agent_4_planet_plausibility,agent_6_multi_system,agent_7_signal_quality,agent_8_false_positive | -0.0092 |
| remove_agent_6_multi_system | group | 7834 | 1975 | 77.5580 | 0.8658 | 0.8655 | 0.7679 | 0.8138 | 0.9442 | 0.9012 | 0.1059 | 1131 | 90 | 175 | 579 | agent_6_multi_system | agent_1_orbital_periodicity,agent_2_transit_photometry,agent_3_host_star,agent_4_planet_plausibility,agent_5_contamination,agent_7_signal_quality,agent_8_false_positive | 0.0019 |
| remove_agent_7_signal_quality | group | 7834 | 1975 | 77.5580 | 0.8684 | 0.8676 | 0.7732 | 0.8177 | 0.9471 | 0.9076 | 0.1029 | 1132 | 89 | 171 | 583 | agent_7_signal_quality | agent_1_orbital_periodicity,agent_2_transit_photometry,agent_3_host_star,agent_4_planet_plausibility,agent_5_contamination,agent_6_multi_system,agent_8_false_positive | -0.0010 |
| remove_agent_8_false_positive | group | 7834 | 1975 | 77.5580 | 0.8603 | 0.8599 | 0.7573 | 0.8054 | 0.9348 | 0.8843 | 0.1137 | 1128 | 93 | 183 | 571 | agent_8_false_positive | agent_1_orbital_periodicity,agent_2_transit_photometry,agent_3_host_star,agent_4_planet_plausibility,agent_5_contamination,agent_6_multi_system,agent_7_signal_quality | 0.0113 |
