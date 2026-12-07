# Case 06 Mission Generalization Summary

Mission identity is used only for splitting train/test domains. It should not be used as a shortcut feature.

## Top Cross-Mission Results by Agent

| agent | train_mission | test_mission | roc_auc | f1 | precision | recall |
| --- | --- | --- | --- | --- | --- | --- |
| agent_1_orbital_periodicity | TESS | Kepler | 0.5801 | 0.5091 | 0.3991 | 0.7029 |
| agent_1_orbital_periodicity | Kepler | TESS | 0.5762 | 0.1611 | 0.6216 | 0.0925 |
| agent_2_transit_photometry | TESS | Kepler | 0.4545 | 0.3851 | 0.3390 | 0.4457 |
| agent_2_transit_photometry | Kepler | TESS | 0.4201 | 0.0000 | 0.0000 | 0.0000 |
| agent_3_host_star | TESS | Kepler | 0.6682 | 0.5426 | 0.4193 | 0.7683 |
| agent_3_host_star | Kepler | TESS | 0.6011 | 0.0000 | 0.0000 | 0.0000 |
| agent_4_planet_plausibility | TESS | Kepler | 0.7976 | 0.6641 | 0.5239 | 0.9067 |
| agent_4_planet_plausibility | Kepler | TESS | 0.7624 | 0.6805 | 0.7179 | 0.6468 |
| agent_5_contamination | Kepler | TESS | 0.5000 | 0.0000 | 0.0000 | 0.0000 |
| agent_5_contamination | TESS | Kepler | 0.5000 | 0.0000 | 0.0000 | 0.0000 |
| agent_6_multi_system | TESS | Kepler | 0.7070 | 0.5879 | 0.7513 | 0.4828 |
| agent_6_multi_system | Kepler | TESS | 0.5764 | 0.2802 | 0.9318 | 0.1649 |
| agent_7_signal_quality | Kepler | TESS | 0.4352 | 0.0096 | 0.6000 | 0.0048 |
| agent_7_signal_quality | TESS | Kepler | 0.4114 | 0.3768 | 0.2968 | 0.5159 |
| agent_8_false_positive | Kepler | TESS | 0.5000 | 0.6744 | 0.5088 | 1.0000 |
| agent_8_false_positive | TESS | Kepler | 0.5000 | 0.0000 | 0.0000 | 0.0000 |

## Full Results

| agent | agent_display | train_mission | test_mission | n_train | n_test | features_used | accuracy | precision | recall | f1 | roc_auc | avg_precision | brier | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agent_1_orbital_periodicity | Orbital Periodicity | Kepler | TESS | 7366 | 2443 | period,period_error,duration,semi_major_axis,eccentricity,eccentricity_available | 0.5096 | 0.6216 | 0.0925 | 0.1611 | 0.5762 | 0.5660 | 0.4252 | 1130 | 70 | 1128 | 115 |
| agent_1_orbital_periodicity | Orbital Periodicity | TESS | Kepler | 2443 | 7366 | period,period_error,duration,semi_major_axis,eccentricity,eccentricity_available | 0.5443 | 0.3991 | 0.7029 | 0.5091 | 0.5801 | 0.3595 | 0.3400 | 2268 | 2621 | 736 | 1741 |
| agent_2_transit_photometry | Transit Photometry | Kepler | TESS | 7366 | 2443 | depth,impact_parameter,rp_rs_ratio,a_rs_ratio,impact_parameter_available,rp_rs_ratio_available,a_rs_ratio_available | 0.4912 | 0.0000 | 0.0000 | 0.0000 | 0.4201 | 0.4675 | 0.4782 | 1200 | 0 | 1243 | 0 |
| agent_2_transit_photometry | Transit Photometry | TESS | Kepler | 2443 | 7366 | depth,impact_parameter,rp_rs_ratio,a_rs_ratio,impact_parameter_available,rp_rs_ratio_available,a_rs_ratio_available | 0.5213 | 0.3390 | 0.4457 | 0.3851 | 0.4545 | 0.3169 | 0.2934 | 2736 | 2153 | 1373 | 1104 |
| agent_3_host_star | Host Star | Kepler | TESS | 7366 | 2443 | star_temp,star_radius,star_logg,star_mass,star_density,star_metallicity,star_mass_available,star_metallicity_available,star_density_available | 0.4912 | 0.0000 | 0.0000 | 0.0000 | 0.6011 | 0.5666 | 0.4889 | 1200 | 0 | 1243 | 0 |
| agent_3_host_star | Host Star | TESS | Kepler | 2443 | 7366 | star_temp,star_radius,star_logg,star_mass,star_density,star_metallicity,star_mass_available,star_metallicity_available,star_density_available | 0.5643 | 0.4193 | 0.7683 | 0.5426 | 0.6682 | 0.4782 | 0.3050 | 2254 | 2635 | 574 | 1903 |
| agent_4_planet_plausibility | Planet Plausibility | Kepler | TESS | 7366 | 2443 | planet_radius,equilibrium_temp,insolation_flux | 0.6910 | 0.7179 | 0.6468 | 0.6805 | 0.7624 | 0.7480 | 0.2229 | 884 | 316 | 439 | 804 |
| agent_4_planet_plausibility | Planet Plausibility | TESS | Kepler | 2443 | 7366 | planet_radius,equilibrium_temp,insolation_flux | 0.6916 | 0.5239 | 0.9067 | 0.6641 | 0.7976 | 0.5864 | 0.2485 | 2848 | 2041 | 231 | 2246 |
| agent_5_contamination | Contamination | Kepler | TESS | 7366 | 2443 | g_magnitude,r_magnitude,j_magnitude,h_magnitude,k_magnitude,g_minus_r,j_minus_h,h_minus_k,distance | 0.4912 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.5088 | 0.2621 | 1200 | 0 | 1243 | 0 |
| agent_5_contamination | Contamination | TESS | Kepler | 2443 | 7366 | g_magnitude,r_magnitude,j_magnitude,h_magnitude,k_magnitude,g_minus_r,j_minus_h,h_minus_k,distance | 0.6637 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.3363 | 0.2365 | 4889 | 0 | 2477 | 0 |
| agent_6_multi_system | Multi-System | Kepler | TESS | 7366 | 2443 | num_planets_in_system,ttv_flag,ttv_flag_available | 0.5690 | 0.9318 | 0.1649 | 0.2802 | 0.5764 | 0.5793 | 0.2437 | 1185 | 15 | 1038 | 205 |
| agent_6_multi_system | Multi-System | TESS | Kepler | 2443 | 7366 | num_planets_in_system,ttv_flag,ttv_flag_available | 0.7723 | 0.7513 | 0.4828 | 0.5879 | 0.7070 | 0.5672 | 0.2256 | 4493 | 396 | 1281 | 1196 |
| agent_7_signal_quality | Signal Quality | Kepler | TESS | 7366 | 2443 | snr,snr_available,period_error | 0.4920 | 0.6000 | 0.0048 | 0.0096 | 0.4352 | 0.4723 | 0.4711 | 1196 | 4 | 1237 | 6 |
| agent_7_signal_quality | Signal Quality | TESS | Kepler | 2443 | 7366 | snr,snr_available,period_error | 0.4261 | 0.2968 | 0.5159 | 0.3768 | 0.4114 | 0.2826 | 0.3313 | 1861 | 3028 | 1199 | 1278 |
| agent_8_false_positive | False-Positive Control | Kepler | TESS | 7366 | 2443 | fp_flag_co,fp_flag_ss,fp_flag_co_available,fp_flag_ss_available | 0.5088 | 0.5088 | 1.0000 | 0.6744 | 0.5000 | 0.5088 | 0.3153 | 0 | 1200 | 0 | 1243 |
| agent_8_false_positive | False-Positive Control | TESS | Kepler | 2443 | 7366 | fp_flag_co,fp_flag_ss,fp_flag_co_available,fp_flag_ss_available | 0.6637 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.3363 | 0.2500 | 4889 | 0 | 2477 | 0 |
