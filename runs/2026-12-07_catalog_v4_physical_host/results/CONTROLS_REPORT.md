# 2026-12-07_catalog_v4_physical_host — availability and agent-layer controls

Locked recipe on the same outer folds, seeds and nested agent features. Eight-seed mean-vector metrics; paired differences are variant minus reference.

| variant | ROC-AUC | PR-AUC | R@P0.98 | R@P0.99 | Kepler R@P0.99 | TESS R@P0.98 |
|---|---:|---:|---:|---:|---:|---:|
| rank_blend | 0.9817 | 0.9740 | 0.6853 | 0.5044 | 0.5375 | 0.4033 |
| no_masks | 0.9817 | 0.9740 | 0.6844 | 0.5050 | 0.5259 | 0.4033 |
| no_avail | 0.9814 | 0.9732 | 0.6759 | 0.4860 | 0.5280 | 0.3923 |
| no_avail_no_agent | 0.9809 | 0.9722 | 0.6438 | 0.4692 | 0.5120 | 0.3923 |
| agent_perm | 0.9809 | 0.9724 | 0.6539 | 0.4583 | 0.4694 | 0.3591 |
| agents_only | 0.9756 | 0.9653 | 0.6048 | 0.4546 | 0.4876 | 0.1942 |
| no_agent | 0.9817 | 0.9738 | 0.6722 | 0.5194 | 0.4822 | 0.4451 |
| C0_base | 0.9810 | 0.9725 | 0.6700 | 0.4810 | 0.5011 | 0.3496 |

| comparison | ΔROC | t | ΔPR | t | ΔR@P0.98 | t | ΔR@P0.99 | t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no_avail_vs_rank_blend | -0.0003 | -16.97 | -0.0008 | -16.18 | -0.0094 | -3.51 | -0.0112 | -1.85 |
| no_avail_no_agent_vs_no_agent | -0.0008 | -58.03 | -0.0015 | -29.70 | -0.0252 | -6.67 | -0.0381 | -6.27 |
| no_masks_vs_rank_blend | -0.0000 | -1.35 | -0.0000 | -0.17 | -0.0018 | -0.59 | -0.0040 | -0.75 |
| agent_perm_vs_rank_blend | -0.0011 | -18.01 | -0.0020 | -20.69 | -0.0333 | -9.59 | -0.0375 | -4.20 |
| no_agent_vs_rank_blend | +0.0001 | 4.36 | -0.0001 | -1.35 | -0.0074 | -1.98 | +0.0051 | 0.91 |
| agent_perm_vs_no_agent | -0.0012 | -26.37 | -0.0019 | -22.31 | -0.0258 | -4.99 | -0.0426 | -4.34 |
| agents_only_vs_C0_base | -0.0056 | -143.34 | -0.0074 | -97.87 | -0.0679 | -12.16 | -0.0372 | -3.85 |
| agents_only_branch_a_vs_no_agent_branch_a | -0.0089 | -164.44 | -0.0123 | -74.03 | -0.0883 | -27.88 | -0.1143 | -12.30 |
