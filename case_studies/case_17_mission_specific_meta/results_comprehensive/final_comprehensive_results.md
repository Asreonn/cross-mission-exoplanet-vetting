# Final Comprehensive Mission Results

Model suite: comprehensive CPU meta-model tuning.
Hardware-aware setting: n_jobs=20 on i7-14700HX / 15 GiB RAM; CUDA was unavailable via nvidia-smi.

## Selected Results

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
