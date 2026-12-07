# 2026-09-19_catalog_v3_physical_host — single-learner physical-host nested check (development stage)

Agent features were rebuilt within each outer training partition grouped by physical_host_group_id.
Development-stage check. The manuscript reports runs/2026-12-07_catalog_v4_physical_host.

## baseline

| scope | ROC-AUC | AP | R@P0.98 | R@P0.99 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALL | 0.9803 | 0.9717 | 0.6365 | 0.5196 | 2386 | 24 | 2206 |
| Kepler | 0.9858 | 0.9738 | 0.6682 | 0.4745 | 1303 | 13 | 1443 |
| K2 | 0.9974 | 0.9988 | 0.9845 | 0.9724 | 563 | 5 | 16 |
| TESS | 0.9411 | 0.9382 | 0.3489 | 0.2447 | 310 | 3 | 957 |

## rank_blend

| scope | ROC-AUC | AP | R@P0.98 | R@P0.99 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALL | 0.9810 | 0.9731 | 0.6559 | 0.5394 | 2477 | 25 | 2115 |
| Kepler | 0.9862 | 0.9752 | 0.6712 | 0.5524 | 1517 | 15 | 1229 |
| K2 | 0.9977 | 0.9990 | 0.9879 | 0.9706 | 562 | 5 | 17 |
| TESS | 0.9436 | 0.9408 | 0.4420 | 0.2099 | 266 | 2 | 1001 |

Paired 8-seed Δ vs nested baseline (ALL):
- roc_auc: mean=+0.0009  2SE=0.0001  t=23.56  pass=True
- pr_auc: mean=+0.0016  2SE=0.0002  t=18.03  pass=True
- recall_at_p980: mean=+0.0132  2SE=0.0104  t=2.52  pass=True
- recall_at_p990: mean=+0.0166  2SE=0.0144  t=2.30  pass=True

Host-blocked bootstrap 95% CI for Δ (mean vectors, ALL):
- Δ roc_auc: [+0.0005, +0.0010]
- Δ pr_auc: [+0.0007, +0.0021]
- Δ recall_at_p980: [-0.0165, +0.0476]
- Δ recall_at_p990: [-0.0410, +0.0876]

## no_agent

| scope | ROC-AUC | AP | R@P0.98 | R@P0.99 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALL | 0.9812 | 0.9735 | 0.6784 | 0.5087 | 2336 | 23 | 2256 |
| Kepler | 0.9859 | 0.9753 | 0.7043 | 0.5251 | 1442 | 14 | 1304 |
| K2 | 0.9960 | 0.9981 | 0.9862 | 0.9845 | 570 | 5 | 9 |
| TESS | 0.9466 | 0.9434 | 0.4294 | 0.2415 | 306 | 3 | 961 |

Paired 8-seed Δ vs nested baseline (ALL):
- roc_auc: mean=+0.0012  2SE=0.0001  t=22.85  pass=True
- pr_auc: mean=+0.0021  2SE=0.0001  t=29.04  pass=True
- recall_at_p980: mean=+0.0272  2SE=0.0073  t=7.41  pass=True
- recall_at_p990: mean=-0.0081  2SE=0.0135  t=-1.20  pass=False

Host-blocked bootstrap 95% CI for Δ (mean vectors, ALL):
- Δ roc_auc: [+0.0002, +0.0017]
- Δ pr_auc: [+0.0003, +0.0032]
- Δ recall_at_p980: [-0.0074, +0.0684]
- Δ recall_at_p990: [-0.0745, +0.0906]

## This run minus the development-stage mission-ID evaluation (mean vectors)

| scope | ΔROC | ΔAP | ΔR98 | ΔR99 |
|---|---:|---:|---:|---:|
| ALL | -0.0005 | -0.0010 | -0.0226 | -0.0166 |
| Kepler | -0.0004 | -0.0011 | -0.0350 | -0.0084 |
| K2 | -0.0005 | -0.0002 | -0.0017 | -0.0104 |
| TESS | -0.0007 | -0.0008 | +0.0379 | -0.0624 |
