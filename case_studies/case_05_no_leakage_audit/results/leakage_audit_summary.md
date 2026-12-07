# Case 05 No-Leakage Audit Summary

This is an offline scientific audit. These scores must not be used as runtime decision-agent outputs.

## Highest-Risk Features

| feature | feature_family | label_proximity_auc | mutual_information | missing_rate | unique_values |
| --- | --- | --- | --- | --- | --- |
| fp_flag_ss | audit_sensitive | 0.6782 | 0.1176 | 0.0000 | 2 |
| fp_flag_co | audit_sensitive | 0.6533 | 0.1006 | 0.0000 | 2 |
| source_mission | audit_sensitive | 0.5685 | 0.0055 | 0.0000 | 2 |
| fp_flag_co_available | audit_sensitive | 0.5685 | 0.0178 | 0.0000 | 2 |
| fp_flag_ss_available | audit_sensitive | 0.5685 | 0.0160 | 0.0000 | 2 |
| star_density_available | audit_sensitive | 0.5519 | 0.0046 | 0.0000 | 2 |
| eccentricity_available | audit_sensitive | 0.5489 | 0.0173 | 0.0000 | 2 |
| rp_rs_ratio_available | audit_sensitive | 0.5489 | 0.0104 | 0.0000 | 2 |
| semi_major_axis_available | audit_sensitive | 0.5489 | 0.0097 | 0.0000 | 2 |
| star_mass_available | audit_sensitive | 0.5489 | 0.0078 | 0.0000 | 2 |
| impact_parameter_available | audit_sensitive | 0.5489 | 0.0032 | 0.0000 | 2 |
| snr_available | audit_sensitive | 0.5489 | 0.0025 | 0.0000 | 2 |
| a_rs_ratio_available | audit_sensitive | 0.5489 | 0.0000 | 0.0000 | 2 |
| star_metallicity_available | audit_sensitive | 0.5472 | 0.0017 | 0.0000 | 2 |
| ttv_flag_available | audit_sensitive | nan | 0.0082 | 0.0000 | 1 |

## Mission Target Distribution

| source_mission | total | confirmed | false_positive | confirmed_rate |
| --- | --- | --- | --- | --- |
| Kepler | 7366 | 2477 | 4889 | 0.3363 |
| TESS | 2443 | 1243 | 1200 | 0.5088 |

## Interpretation

- `label_proximity_auc` near 1.0 means a single feature almost separates confirmed and false-positive labels.
- `fp_flag_*`, `source_mission`, and availability flags require careful treatment in scientific claims.
- Leakage audit is evidence for methodological rigor, not an inference branch for unlabeled candidates.
