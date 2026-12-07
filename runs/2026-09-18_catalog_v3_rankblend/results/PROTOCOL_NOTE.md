# Protocol note

Development-stage (model-selection) evaluation of the rank blend. The five meta folds are
`GroupKFold(5)` on mission-native `host_star_id`, and the agent OOF columns of
`2026-09-17_catalog_v2` were generated once on the full sample and reused across the meta
folds. A physical star observed by two missions carries two catalog IDs and can fall on both
sides of these folds.

The manuscript reports `runs/2026-12-07_catalog_v4_physical_host`: the same locked
recipe on `GroupKFold(5)` over `physical_host_group_id`, with the agents rebuilt inside every
outer training partition.
