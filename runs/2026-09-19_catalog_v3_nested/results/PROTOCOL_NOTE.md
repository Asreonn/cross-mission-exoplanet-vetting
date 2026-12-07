# Catalog-v3 mission-ID nested check (development stage)

This run groups the five outer folds by `host_star_id`. For each fold, it builds
out-of-fold agent features inside the outer training partition, refits the agents on that
partition and scores the outer test hosts. Each configured agent ensemble is represented by
its highest-weight learner. One seed (42).

The manuscript reports `runs/2026-12-07_catalog_v4_physical_host`.
