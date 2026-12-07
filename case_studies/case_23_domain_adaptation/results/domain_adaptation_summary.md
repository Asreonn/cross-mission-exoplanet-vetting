# Case 23 Domain Adaptation

| held_mission | mode | n_train | n_test | roc_auc | avg_precision | accuracy | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K2 | raw_features | 10147 | 829 | 0.994895 | 0.997613 | 0.969843 | 0.977586 | 0.979275 | 0.978430 |
| K2 | mission_rank_normalized | 10147 | 829 | 0.991323 | 0.995527 | 0.844391 | 0.993421 | 0.782383 | 0.875362 |
| Kepler | raw_features | 3391 | 7585 | 0.971910 | 0.952101 | 0.919974 | 0.862174 | 0.927167 | 0.893490 |
| Kepler | mission_rank_normalized | 3391 | 7585 | 0.957903 | 0.923421 | 0.798550 | 0.644244 | 0.990532 | 0.780712 |
| TESS | raw_features | 8414 | 2562 | 0.899773 | 0.893425 | 0.788056 | 0.718599 | 0.939227 | 0.814232 |
| TESS | mission_rank_normalized | 8414 | 2562 | 0.876878 | 0.873371 | 0.757221 | 0.687174 | 0.934491 | 0.791973 |
