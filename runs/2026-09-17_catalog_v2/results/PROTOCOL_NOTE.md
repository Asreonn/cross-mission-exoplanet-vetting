# Protocol note

Development-stage run. Its catalog, engineered, system-context and domain-evidence columns
(94 label-free columns of `meta_dataset_oof.csv`) are reused by the reported evaluation; its
agent columns are not.

The agent OOF columns in this run were generated once on the full sample with
`GroupKFold(5)` on mission-native `host_star_id`, and the meta folds of the development
search reused them. The manuscript reports `runs/2026-12-07_catalog_v4_physical_host`,
which folds on reconciled physical hosts and rebuilds the agents inside every outer
training partition.

`agent_mission_summary.csv` (standalone agent ROC-AUC under mission-native host grouping)
and `label_adjacent_flag_ablation.csv` (flag sensitivity on mission-native host folds) are
development-stage records; the reported versions are in the physical-host run.
