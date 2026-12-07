# Case 26: flat baseline (one LightGBM on the raw catalog columns)

- Data: `phase2_enriched.csv`, 10,976 rows x 44 features
- Split: `GroupKFold(n_splits=5)`, `groups=host_star_id` (as the meta-model)
- Seed: 42

## Results

| scope | n | positives | threshold | roc_auc | avg_precision | f1 | precision | recall | brier | recall_at_p99 | threshold_p99 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALL | 10976 | 4592 | 0.5901 | 0.9909 | 0.9868 | 0.9457 | 0.9425 | 0.9490 | 0.0393 | 0.7661 | 0.9995 |
| K2 | 829 | 579 | 0.5901 | 0.9970 | 0.9985 | 0.9880 | 0.9829 | 0.9931 | 0.0156 | 0.9689 | 0.9869 |
| Kepler | 7585 | 2746 | 0.5901 | 0.9971 | 0.9942 | 0.9762 | 0.9749 | 0.9774 | 0.0155 | 0.9213 | 0.9978 |
| TESS | 2562 | 1267 | 0.5901 | 0.9360 | 0.9320 | 0.8609 | 0.8546 | 0.8674 | 0.1176 | 0.1815 | 1.0000 |

The baseline runs without the agent layer; compare with `pipeline_2/results/meta_model_metrics.csv`.
