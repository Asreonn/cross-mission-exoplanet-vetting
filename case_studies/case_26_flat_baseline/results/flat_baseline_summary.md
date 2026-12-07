# Case 26: flat baseline (one LightGBM on the raw catalog columns)

- Data: `phase2_enriched.csv`, 10,976 rows x 40 features
- Split: `GroupKFold(n_splits=5)`, `groups=host_star_id` (as the meta-model)
- Seed: 42

## Results

| scope | n | positives | threshold | roc_auc | avg_precision | f1 | precision | recall | brier | recall_at_p99 | threshold_p99 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALL | 10976 | 4592 | 0.4123 | 0.9789 | 0.9698 | 0.9160 | 0.8981 | 0.9347 | 0.0581 | 0.4985 | 0.9993 |
| K2 | 829 | 579 | 0.4123 | 0.9969 | 0.9985 | 0.9854 | 0.9795 | 0.9914 | 0.0164 | 0.9741 | 0.9463 |
| Kepler | 7585 | 2746 | 0.4123 | 0.9846 | 0.9717 | 0.9242 | 0.9097 | 0.9392 | 0.0457 | 0.4097 | 0.9998 |
| TESS | 2562 | 1267 | 0.4123 | 0.9370 | 0.9337 | 0.8678 | 0.8387 | 0.8990 | 0.1083 | 0.1681 | 0.9998 |

The baseline runs without the agent layer; compare with `pipeline_2/results/meta_model_metrics.csv`.
