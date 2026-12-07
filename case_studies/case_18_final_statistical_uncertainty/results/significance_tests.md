# Case 18: paired significance tests

- Paired rows: 10,976
- McNemar (exact binomial) on paired OOF predictions; only discordant cells count.
- Wilcoxon signed-rank: per-mission paired |error|.
- Multiple comparisons: Bonferroni (x10) and Benjamini-Hochberg FDR.

| comparison | discordant | p_value | p_bonferroni | q_bh_fdr | significant_bh_0.05 |
| --- | --- | --- | --- | --- | --- |
| flat_baseline vs logistic_meta | 574 | 4.005e-07 | 4.005e-06 | 1.001e-06 | True |
| flat_baseline vs lightgbm_meta | 461 | 0.2636 | 1 | 0.3766 | False |
| flat_baseline vs extra_trees_meta | 529 | 0.00172 | 0.0172 | 0.003439 | True |
| flat_baseline vs mean_tree_meta | 446 | 0.8129 | 1 | 0.8129 | False |
| flat_baseline vs auc_weighted_meta | 467 | 0.4591 | 1 | 0.5101 | False |
| flat_baseline vs rank_mean_meta | 470 | 0.2129 | 1 | 0.3549 | False |
| flat_baseline vs stacked_meta_blend | 457 | 0.3034 | 1 | 0.3793 | False |
| [Wilcoxon |err|] K2: flat vs lightgbm_meta | 829 | 4.743e-97 | 4.743e-96 | 1.581e-96 | True |
| [Wilcoxon |err|] Kepler: flat vs lightgbm_meta | 7585 | 0 | 0 | 0 | True |
| [Wilcoxon |err|] TESS: flat vs lightgbm_meta | 2562 | 2.226e-108 | 2.226e-107 | 1.113e-107 | True |
