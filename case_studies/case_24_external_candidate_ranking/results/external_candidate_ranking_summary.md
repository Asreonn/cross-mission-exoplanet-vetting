# Case 24 External Candidate Ranking Readiness

| mission | catalog_path | raw_rows | current_supervised_rows | candidate_like_rows | disposition_column | id_column | period_column | radius_column | depth_column | can_score_without_feature_rebuild | reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Kepler | raw_data/kepler.csv | 9564 | 7585 | 1979 | koi_disposition | kepid | koi_period | koi_prad | koi_depth | False | Raw candidate rows must pass the same phase1/phase2/phase3 feature builder before final model scoring. |
| K2 | raw_data/k2pandc.csv | 4045 | 829 | 1374 | disposition | tic_id | pl_orbper | pl_rade | pl_trandep | False | Raw candidate rows must pass the same phase1/phase2/phase3 feature builder before final model scoring. |
| TESS | raw_data/tess.csv | 7703 | 2562 | 5141 | tfopwg_disp | tid | pl_orbper | pl_rade | pl_trandep | False | Raw candidate rows must pass the same phase1/phase2/phase3 feature builder before final model scoring. |
