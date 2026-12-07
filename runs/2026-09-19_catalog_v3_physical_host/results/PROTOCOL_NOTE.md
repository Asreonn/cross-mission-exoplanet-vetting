# Catalog-v3 physical-host nested check, single-learner agents (development stage)

This run groups the five outer folds by `physical_host_group_id`. For each fold, it builds
out-of-fold agent features inside the outer training partition, refits the agents on that
partition and scores the outer test hosts. Each configured agent ensemble is represented by
its highest-weight learner. Eight seeds.

Superseded by `runs/2026-12-07_catalog_v4_physical_host`, which uses the same folds with the
configured agent ensembles (Table 4), the corrections listed in `runs/README.md`, and every
reported ablation.
