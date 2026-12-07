# 2026-09-19_catalog_v3_nested — mission-ID nested check

Agent features were rebuilt within each outer training partition grouped by host_star_id.
Development-stage check. The manuscript reports runs/2026-12-07_catalog_v4_physical_host.

## baseline

| scope | ROC-AUC | AP | R@P0.98 | R@P0.99 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALL | 0.9806 | 0.9723 | 0.6426 | 0.4911 | 2255 | 22 | 2337 |
| Kepler | 0.9863 | 0.9753 | 0.6897 | 0.5331 | 1464 | 14 | 1282 |
| K2 | 0.9963 | 0.9983 | 0.9862 | 0.9309 | 539 | 5 | 40 |
| TESS | 0.9409 | 0.9358 | 0.3007 | 0.1610 | 204 | 2 | 1063 |

## rank_blend

| scope | ROC-AUC | AP | R@P0.98 | R@P0.99 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALL | 0.9809 | 0.9727 | 0.6664 | 0.4891 | 2246 | 22 | 2346 |
| Kepler | 0.9864 | 0.9757 | 0.7010 | 0.5266 | 1446 | 14 | 1300 |
| K2 | 0.9970 | 0.9986 | 0.9862 | 0.9551 | 553 | 5 | 26 |
| TESS | 0.9417 | 0.9361 | 0.2447 | 0.1168 | 148 | 1 | 1119 |

Paired 8-seed Δ vs nested baseline (ALL):
- roc_auc: mean=+0.0003  2SE=nan  t=nan  pass=False
- pr_auc: mean=+0.0004  2SE=nan  t=nan  pass=False
- recall_at_p980: mean=+0.0237  2SE=nan  t=nan  pass=False
- recall_at_p990: mean=-0.0020  2SE=nan  t=nan  pass=False

Host-blocked bootstrap 95% CI for Δ (mean vectors, ALL):
- Δ roc_auc: [+0.0000, +0.0005]
- Δ pr_auc: [-0.0002, +0.0010]
- Δ recall_at_p980: [-0.0040, +0.0592]
- Δ recall_at_p990: [-0.0400, +0.0502]

## no_agent

| scope | ROC-AUC | AP | R@P0.98 | R@P0.99 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALL | 0.9805 | 0.9723 | 0.6463 | 0.4917 | 2258 | 22 | 2334 |
| Kepler | 0.9858 | 0.9753 | 0.6748 | 0.5168 | 1419 | 14 | 1327 |
| K2 | 0.9942 | 0.9971 | 0.9827 | 0.9516 | 551 | 5 | 28 |
| TESS | 0.9437 | 0.9388 | 0.3260 | 0.1152 | 146 | 1 | 1121 |

Paired 8-seed Δ vs nested baseline (ALL):
- roc_auc: mean=-0.0002  2SE=nan  t=nan  pass=False
- pr_auc: mean=+0.0000  2SE=nan  t=nan  pass=False
- recall_at_p980: mean=+0.0037  2SE=nan  t=nan  pass=False
- recall_at_p990: mean=+0.0007  2SE=nan  t=nan  pass=False

Host-blocked bootstrap 95% CI for Δ (mean vectors, ALL):
- Δ roc_auc: [-0.0010, +0.0005]
- Δ pr_auc: [-0.0014, +0.0013]
- Δ recall_at_p980: [-0.0383, +0.0547]
- Δ recall_at_p990: [-0.0843, +0.0640]

## This run minus the development-stage mission-ID evaluation (mean vectors)

| scope | ΔROC | ΔAP | ΔR98 | ΔR99 |
|---|---:|---:|---:|---:|
| ALL | -0.0007 | -0.0014 | -0.0122 | -0.0669 |
| Kepler | -0.0002 | -0.0006 | -0.0051 | -0.0342 |
| K2 | -0.0012 | -0.0006 | -0.0035 | -0.0259 |
| TESS | -0.0026 | -0.0055 | -0.1594 | -0.1555 |
