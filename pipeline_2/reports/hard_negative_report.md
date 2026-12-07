# Pipeline 2 Hard-Negative Mining Report

**Meta model OOF column:** `lightgbm_meta_oof`
**Overall OOF ROC AUC:** 0.993837
**Dataset size:** 10,976 rows
**Top-N analyzed:** 50

---

## 1. Hardest False Positives (Highest-scoring non-planets)

These are actual false-positive candidates that the model incorrectly assigns
a high planet probability to. They represent the most confusing impostors.

### Hard False Positives (50 cases)

**Mission distribution:**

- TESS: 23 (46.0%)
- Kepler: 22 (44.0%)
- K2: 5 (10.0%)

**Multi-planet system rate:** 32.0%

**Key feature statistics:**

| Feature | Mean | Median | Std | Min | Max |
| --- | --- | --- | --- | --- | --- |
| period | 24.4950 | 7.2929 | 65.5175 | 0.6384 | 431.5173 |
| depth | 0.4930 | 0.0873 | 0.8590 | 0.0022 | 4.4723 |
| planet_radius | 5.0734 | 2.6041 | 4.9131 | 0.5600 | 16.1018 |
| equilibrium_temp | 899.6839 | 862.5000 | 431.9102 | 272.4674 | 2058.0000 |
| snr | 16.9260 | 0.0000 | 49.3199 | 0.0000 | 288.6000 |
| star_temp | 5391.7804 | 5657.5000 | 886.4418 | 3278.0000 | 6963.8600 |
| star_radius | 1.0303 | 0.9215 | 0.4150 | 0.2562 | 1.9115 |
| star_logg | 4.4342 | 4.4870 | 0.2512 | 3.9560 | 4.9781 |
| num_planets_in_system | 1.4400 | 1.0000 | 0.7329 | 1.0000 | 4.0000 |
| sys_sibling_count | 1.4400 | 1.0000 | 0.7329 | 1.0000 | 4.0000 |
| sys_is_multi | 0.3200 | 0.0000 | 0.4712 | 0.0000 | 1.0000 |
| sys_max_snr | 30.8380 | 0.0000 | 107.1545 | 0.0000 | 690.3000 |
| transit_duty_cycle | 0.0240 | 0.0191 | 0.0271 | 0.0016 | 0.1865 |
| impact_parameter | 0.2045 | 0.0000 | 0.3184 | 0.0000 | 0.9740 |
| fp_flag_co | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| fp_flag_ss | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| distance | 284.5995 | 268.2895 | 173.2386 | 36.7224 | 847.2990 |

**Agent OOF score distribution:**

| Agent | Mean | Median | Std |
| --- | --- | --- | --- |
| agent_1_orbital_periodicity_oof_probability | 0.6852 | 0.6692 | 0.2120 |
| agent_2_transit_photometry_oof_probability | 0.7532 | 0.7953 | 0.1818 |
| agent_3_host_star_oof_probability | 0.6725 | 0.7270 | 0.2032 |
| agent_4_planet_plausibility_oof_probability | 0.7256 | 0.7515 | 0.2116 |
| agent_5_contamination_oof_probability | 0.5752 | 0.5922 | 0.2091 |
| agent_6_multi_system_oof_probability | 0.5454 | 0.3797 | 0.2260 |
| agent_7_signal_quality_oof_probability | 0.6745 | 0.6819 | 0.1809 |
| agent_8_false_positive_oof_probability | 0.6880 | 0.7076 | 0.0829 |
| agent_9_transit_diagnostic_oof_probability | 0.7360 | 0.7514 | 0.1725 |
| agent_10_centroid_pixel_contamination_oof_probability | 0.5119 | 0.5084 | 0.1492 |

**Meta OOF score (lightgbm_meta_oof):**

- Mean: 0.9874, Median: 0.9901, Std: 0.0095
- Range: [0.9704, 0.9999]

---

## 2. Hardest False Negatives (Lowest-scoring confirmed planets)

These are actual confirmed planets that the model assigns a low probability to.
They represent unusual or edge-case planets that challenge the model.

### Hard False Negatives (50 cases)

**Mission distribution:**

- Kepler: 25 (50.0%)
- TESS: 24 (48.0%)
- K2: 1 (2.0%)

**Multi-planet system rate:** 6.0%

**Key feature statistics:**

| Feature | Mean | Median | Std | Min | Max |
| --- | --- | --- | --- | --- | --- |
| period | 131.3344 | 5.8347 | 527.0240 | 0.3693 | 3650.0000 |
| depth | 1.4152 | 0.1252 | 6.8282 | 0.0061 | 48.4644 |
| planet_radius | 7.5356 | 4.6239 | 6.5543 | 0.8000 | 22.9500 |
| equilibrium_temp | 1254.5755 | 1214.6373 | 705.0493 | 178.0000 | 2700.0000 |
| snr | 77.7320 | 0.0000 | 232.9798 | 0.0000 | 1109.7000 |
| star_temp | 5804.4400 | 5780.0000 | 669.8441 | 3770.0000 | 7358.0000 |
| star_radius | 1.7115 | 1.2495 | 1.4460 | 0.5300 | 9.3270 |
| star_logg | 4.2061 | 4.3616 | 0.3866 | 2.9360 | 4.7100 |
| num_planets_in_system | 1.1000 | 1.0000 | 0.4629 | 1.0000 | 4.0000 |
| sys_sibling_count | 1.1000 | 1.0000 | 0.4629 | 1.0000 | 4.0000 |
| sys_is_multi | 0.0600 | 0.0000 | 0.2399 | 0.0000 | 1.0000 |
| sys_max_snr | 81.3960 | 0.0000 | 233.1169 | 0.0000 | 1109.7000 |
| transit_duty_cycle | 0.0354 | 0.0270 | 0.0346 | 0.0000 | 0.1218 |
| impact_parameter | 0.2499 | 0.0000 | 0.3761 | 0.0000 | 1.2280 |
| fp_flag_co | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| fp_flag_ss | 0.1200 | 0.0000 | 0.3283 | 0.0000 | 1.0000 |
| distance | 325.0453 | 268.2895 | 173.6305 | 24.7359 | 980.4870 |

**Agent OOF score distribution:**

| Agent | Mean | Median | Std |
| --- | --- | --- | --- |
| agent_1_orbital_periodicity_oof_probability | 0.3727 | 0.3730 | 0.2732 |
| agent_2_transit_photometry_oof_probability | 0.3311 | 0.3273 | 0.2257 |
| agent_3_host_star_oof_probability | 0.4177 | 0.4125 | 0.2428 |
| agent_4_planet_plausibility_oof_probability | 0.3080 | 0.2157 | 0.2643 |
| agent_5_contamination_oof_probability | 0.4473 | 0.4941 | 0.2072 |
| agent_6_multi_system_oof_probability | 0.4150 | 0.3794 | 0.1315 |
| agent_7_signal_quality_oof_probability | 0.3664 | 0.3958 | 0.2601 |
| agent_8_false_positive_oof_probability | 0.5594 | 0.6309 | 0.2430 |
| agent_9_transit_diagnostic_oof_probability | 0.4594 | 0.4619 | 0.2100 |
| agent_10_centroid_pixel_contamination_oof_probability | 0.5292 | 0.5000 | 0.1192 |

**Meta OOF score (lightgbm_meta_oof):**

- Mean: 0.0276, Median: 0.0193, Std: 0.0212
- Range: [0.0000, 0.0701]

---

## 3. Pattern Comparison

### Period Range Distribution

| Group | <1d | 1-10d | 10-100d | 100-1000d | >1000d |
| --- | --- | --- | --- | --- | --- |
| Hard FP | 6% | 52% | 38% | 4% | 0% |
| Hard FN | 12% | 54% | 20% | 12% | 2% |
| All Data | 11% | 51% | 28% | 9% | 0% |

### Planet Radius Distribution

| Group | <1 R⊕ | 1-4 R⊕ | 4-11 R⊕ | >11 R⊕ |
| --- | --- | --- | --- | --- |
| Hard FP | 8% | 58% | 14% | 20% |
| Hard FN | 4% | 44% | 20% | 32% |
| All Data | 7% | 67% | 12% | 14% |

---

## 4. Agent Disagreement Analysis

Which agents are most confused on hard cases?

### Hard FP: Agent Score Summary

| Agent | Mean Score | % Above 0.5 | % Below 0.5 |
| --- | --- | --- | --- |
| agent_1_orbital_periodicity | 0.6852 | 84% | 16% |
| agent_2_transit_photometry | 0.7532 | 90% | 10% |
| agent_3_host_star | 0.6725 | 80% | 20% |
| agent_4_planet_plausibility | 0.7256 | 86% | 14% |
| agent_5_contamination | 0.5752 | 58% | 42% |
| agent_6_multi_system | 0.5454 | 42% | 58% |
| agent_7_signal_quality | 0.6745 | 84% | 16% |
| agent_8_false_positive | 0.6880 | 96% | 4% |
| agent_9_transit_diagnostic | 0.7360 | 88% | 12% |
| agent_10_centroid_pixel_contamination | 0.5119 | 54% | 46% |

### Hard FN: Agent Score Summary

| Agent | Mean Score | % Above 0.5 | % Below 0.5 |
| --- | --- | --- | --- |
| agent_1_orbital_periodicity | 0.3727 | 42% | 58% |
| agent_2_transit_photometry | 0.3311 | 24% | 76% |
| agent_3_host_star | 0.4177 | 40% | 60% |
| agent_4_planet_plausibility | 0.3080 | 22% | 78% |
| agent_5_contamination | 0.4473 | 50% | 50% |
| agent_6_multi_system | 0.4150 | 8% | 92% |
| agent_7_signal_quality | 0.3664 | 34% | 66% |
| agent_8_false_positive | 0.5594 | 82% | 18% |
| agent_9_transit_diagnostic | 0.4594 | 42% | 58% |
| agent_10_centroid_pixel_contamination | 0.5292 | 48% | 52% |

---

## 5. Potential New Feature Suggestions

Based on the hard-case patterns above:

1. **Period-depth ratio anomaly**: Cases where depth is unusually high/low for the orbital period
2. **SNR consistency check**: Compare individual SNR to system mean SNR
3. **Stellar temperature-radius consistency**: Flag anomalous HR diagram positions
4. **Multiplicity confidence**: Weight multi-system evidence by system member count
5. **Centroid offset proxy**: Use magnitude differences as contamination indicators
6. **Mission-specific depth correction**: Kepler vs TESS depth calibration differences
