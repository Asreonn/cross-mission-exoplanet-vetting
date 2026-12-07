# Protocol note

Superseded by `runs/2026-12-07_catalog_v4_physical_host`, which the manuscript reports. This run
used the same outer folds, seeds and configured agent ensembles, but:

- the two branch scores were converted to percentiles within each outer-test fold, so a score
  depended on the other test candidates;
- the Branch B hard-false-negative mask came from an inner model that read the stacked matrix,
  including the out-of-fold agent columns;
- `num_planets_in_system` and the `sys_*` sibling features counted labelled rows only, so they
  depended on the dispositions of other candidates of the same host;
- the 10 K2 planets discovered by methods other than transit were included (10,976 rows);
- the fifth Branch B depth column was `depth/rp_rs`.

Kept as a record; it supplies no number of the manuscript.
