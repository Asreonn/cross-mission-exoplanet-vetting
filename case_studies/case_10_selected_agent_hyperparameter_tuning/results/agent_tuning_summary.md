# Case 10 Selected Agent Hyperparameter Tuning Summary

This study tunes the selected Pipeline 2 agent architectures only.

Grid: `paper`
Folds: `5`
Optimization metric: `roc_auc`

## Best Params By Agent

| agent | model | threshold | accuracy | precision | recall | f1 | roc_auc | avg_precision | low_signal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agent_1_orbital_periodicity | catboost | 0.4729 | 0.7954 | 0.6820 | 0.8626 | 0.7618 | 0.8838 | 0.7859 | False |
| agent_2_transit_photometry | catboost | 0.4752 | 0.7691 | 0.6340 | 0.9255 | 0.7525 | 0.8859 | 0.7984 | False |
| agent_3_host_star | catboost | 0.4686 | 0.7594 | 0.6446 | 0.8151 | 0.7198 | 0.8440 | 0.7501 | False |
| agent_4_planet_plausibility | catboost | 0.4740 | 0.8004 | 0.6808 | 0.8919 | 0.7722 | 0.8849 | 0.7815 | False |
| agent_5_contamination | catboost | 0.3673 | 0.5131 | 0.4332 | 0.9204 | 0.5891 | 0.6743 | 0.5715 | True |
| agent_6_multi_system | random_forest | 0.3983 | 0.3792 | 0.3792 | 1.0000 | 0.5499 | 0.6563 | 0.5911 | False |
| agent_7_signal_quality | catboost | 0.4703 | 0.7138 | 0.5857 | 0.8384 | 0.6897 | 0.8015 | 0.6609 | False |
| agent_8_false_positive | logistic_regression | 0.6222 | 0.7233 | 0.5787 | 0.9946 | 0.7317 | 0.7962 | 0.6041 | False |

Agent 5 remains marked as low-signal; tuning it does not automatically include it in the final meta-model.
Agent 9 is external and light-curve based, so this tabular tuning case does not optimize it.
