# Case 07: agent-contribution ablation

GroupKFold(5) / host_star_id / seed 42; the same LightGBM in every arm.

| arm | n_features | roc_auc | avg_precision | f1 | accuracy | recall_at_p99 |
| --- | --- | --- | --- | --- | --- | --- |
| a0_catalog_only | 94 | 0.9805 | 0.9721 | 0.9204 | 0.9319 | 0.5425 |
| a_engineered_only | 102 | 0.9795 | 0.9705 | 0.9167 | 0.9287 | 0.4789 |
| b_agents_only | 8 | 0.9713 | 0.9594 | 0.8942 | 0.9102 | 0.3896 |
| b2_agents_plus_derived | 16 | 0.9722 | 0.9606 | 0.8963 | 0.9111 | 0.4375 |
| c_agents_plus_engineered | 110 | 0.9802 | 0.9717 | 0.9188 | 0.9306 | 0.5094 |
| ref_flat_baseline | 40 | 0.9789 | 0.9698 | 0.9160 | nan | 0.4985 |
