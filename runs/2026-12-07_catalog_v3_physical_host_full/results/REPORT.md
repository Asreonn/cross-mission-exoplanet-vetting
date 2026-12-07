# 2026-12-07_catalog_v3_physical_host_full

Physical-host nested evaluation of the locked rank blend. Outer GroupKFold(5) on physical_host_group_id; 9537 host groups; agents: configured fixed-weight ensembles (Table 4), nested inner GroupKFold(5) on physical_host_group_id within outer-train; refit on outer-train for outer-test. Eight seeds.

## Rank blend (eight-seed mean vector)

| scope | ROC-AUC | PR-AUC | R@P0.98 | R@P0.99 | TP | FP | best F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALL | 0.9812 | 0.9736 | 0.6786 | 0.5523 | 2536 | 25 | 0.9193 |
| Kepler | 0.9864 | 0.9760 | 0.6846 | 0.5808 | 1595 | 16 | 0.9286 |
| K2 | 0.9977 | 0.9990 | 0.9896 | 0.9758 | 565 | 5 | 0.9861 |
| TESS | 0.9435 | 0.9404 | 0.3528 | 0.2581 | 327 | 3 | 0.8709 |

Baseline LightGBM pooled: TP 2476 / FP 25; rank blend recovers +60 planets at P>=0.99.

## Paired eight-seed tests versus the baseline (pooled)

| variant | ΔR@P0.99 | t | ΔPR-AUC | t | ΔTESS R@P0.99 |
|---|---:|---:|---:|---:|---:|
| C1C5 | -0.0429 | -5.33 | -0.0009 | -10.77 | -0.0681 |
| C1_hardfn | +0.0136 | 2.93 | +0.0000 | 0.29 | +0.0201 |
| C2_posw | -0.0005 | -0.11 | +0.0000 | 0.65 | +0.0024 |
| C3C1 | +0.0063 | 1.19 | +0.0001 | 0.95 | +0.0269 |
| C3C5 | -0.0050 | -0.82 | -0.0003 | -4.00 | -0.0487 |
| C3_depth | -0.0022 | -0.43 | +0.0001 | 0.86 | +0.0044 |
| C4_cat | -0.0059 | -0.88 | +0.0002 | 1.60 | -0.0355 |
| C4_et | -0.0214 | -7.79 | -0.0024 | -27.20 | +0.0022 |
| C4_lgbm31 | -0.0026 | -0.67 | +0.0001 | 3.37 | +0.0007 |
| C4_xgb | -0.0012 | -0.22 | +0.0001 | 1.02 | -0.0035 |
| C5_tuned | -0.0079 | -1.65 | -0.0002 | -1.39 | -0.0360 |
| branch_a | +0.0216 | 7.95 | +0.0013 | 17.31 | +0.0117 |
| branch_b | +0.0063 | 1.19 | +0.0001 | 0.95 | +0.0269 |
| common_feats | -0.0901 | -30.07 | -0.0046 | -69.87 | +0.0279 |
| no_agent | -0.0198 | -3.16 | +0.0012 | 12.62 | +0.0050 |
| no_masks | +0.0235 | 4.81 | +0.0012 | 13.82 | +0.0087 |
| rank_blend | +0.0248 | 6.33 | +0.0013 | 15.87 | +0.0139 |

Shuffled-label control (seed 42): ROC-AUC 0.4995

Full numbers: `summary.json`.
