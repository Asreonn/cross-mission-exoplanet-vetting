# 2026-12-07_catalog_v4_physical_host

Physical-host nested evaluation of the locked rank blend. Outer GroupKFold(5) on physical_host_group_id; 9537 host groups; agents: configured fixed-weight ensembles (Table 4), nested inner GroupKFold(5) on physical_host_group_id within outer-train; refit on outer-train for outer-test. Eight seeds.

## Rank blend (eight-seed mean vector)

| scope | ROC-AUC | PR-AUC | R@P0.98 | R@P0.99 | TP | FP | best F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALL | 0.9817 | 0.9740 | 0.6853 | 0.5044 | 2311 | 23 | 0.9191 |
| Kepler | 0.9870 | 0.9767 | 0.7276 | 0.5375 | 1476 | 14 | 0.9289 |
| K2 | 0.9977 | 0.9990 | 0.9877 | 0.9824 | 559 | 5 | 0.9869 |
| TESS | 0.9436 | 0.9408 | 0.4033 | 0.2147 | 272 | 2 | 0.8744 |

Baseline LightGBM pooled: TP 2204 / FP 22; rank blend recovers +107 planets at P>=0.99.

## Paired eight-seed tests versus the baseline (pooled)

| variant | ΔR@P0.99 | t | ΔPR-AUC | t | ΔTESS R@P0.99 |
|---|---:|---:|---:|---:|---:|
| C1C5 | -0.0375 | -2.19 | -0.0001 | -0.96 | -0.0101 |
| C1_hardfn | +0.0032 | 0.34 | +0.0001 | 0.50 | +0.0038 |
| C2_posw | +0.0048 | 1.01 | +0.0000 | 0.67 | +0.0077 |
| C3C1 | -0.0144 | -1.88 | +0.0001 | 0.84 | +0.0149 |
| C3C5 | -0.0105 | -1.05 | +0.0002 | 2.12 | +0.0028 |
| C3_depth | -0.0067 | -0.87 | +0.0001 | 0.65 | -0.0179 |
| C4_cat | +0.0231 | 1.76 | -0.0002 | -2.84 | +0.0523 |
| C4_et | +0.0324 | 4.06 | -0.0020 | -14.46 | +0.0193 |
| C4_lgbm31 | -0.0022 | -0.40 | +0.0003 | 4.17 | -0.0028 |
| C4_xgb | -0.0131 | -1.60 | +0.0002 | 1.26 | -0.0296 |
| C5_tuned | -0.0228 | -2.22 | +0.0001 | 1.31 | -0.0011 |
| branch_a | +0.0454 | 7.26 | +0.0015 | 15.02 | +0.0383 |
| branch_b | -0.0144 | -1.88 | +0.0001 | 0.84 | +0.0149 |
| common_feats | -0.0973 | -25.33 | -0.0045 | -41.15 | -0.0840 |
| no_agent | +0.0227 | 4.98 | +0.0016 | 14.22 | +0.1046 |
| no_masks | +0.0136 | 3.16 | +0.0018 | 21.21 | +0.0053 |
| rank_blend | +0.0176 | 2.13 | +0.0018 | 18.14 | +0.0124 |

Shuffled-label control (seed 42): ROC-AUC 0.4931

Full numbers: `summary.json`.
