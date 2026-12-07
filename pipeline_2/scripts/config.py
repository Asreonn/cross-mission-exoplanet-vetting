"""Shared configuration for Pipeline 2."""

from __future__ import annotations

import os
from pathlib import Path


PIPELINE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PIPELINE_DIR.parent
SOURCE_AGENTS_DIR = REPO_ROOT / "agents"
PROCESSED_DATA_PATH = REPO_ROOT / "processed_data" / "phase2_enriched.csv"

PIPELINE_AGENTS_DIR = PIPELINE_DIR / "agents"
PIPELINE_RESULTS_DIR = PIPELINE_DIR / "results"
PIPELINE_MODELS_DIR = PIPELINE_DIR / "models"
PIPELINE_REPORTS_DIR = PIPELINE_DIR / "reports"
TRANSIT_DIAGNOSTIC_CONTRACT_PATH = (
    SOURCE_AGENTS_DIR / "agent_9_transit_diagnostic" / "agent_9_transit_diagnostic_contract.json"
)

RANDOM_STATE = 42
N_FOLDS = 5
N_REPEATS = 5
REPEAT_SEEDS = [42, 1337, 2023, 7, 314]
PIPELINE_DISABLED_AGENTS = set()

# Worker threads per model fit (override with VETTING_THREADS). The default is kept small so
# that several folds can run side by side; see experiments/run_physical_host_full.sh.
N_JOBS = int(os.environ.get("VETTING_THREADS", "2"))

# Robovetter disposition products. `fp_flag_co` is raised on 1,889 Kepler rows whose planet
# rate is exactly 0.0000 and is identically zero for every K2 and TESS row, so a model that
# reads it is partly reading the label it is being scored against. Excluded from the agents,
# from the meta input and from the flat baseline alike; `tests/test_no_leakage.py` asserts
# that nothing reintroduces them.
EXCLUDED_LABEL_ADJACENT_FEATURES = [
    "fp_flag_co",
    "fp_flag_ss",
    "fp_flag_co_available",
    "fp_flag_ss_available",
    "fp_any_flag",
    "fp_flag_count",
    "fp_known_count",
    "fp_unknown_fraction",
    "fp_clean_known_fraction",
    "agent_8_false_positive_flag_risk",
    "agent_8_false_positive_clean_evidence",
    "agent_8_false_positive_unknown_flag_count",
]

# Raw catalog measurements handed to the meta-model alongside the agent scores. This makes the
# meta input a strict superset of the flat baseline's feature set, so the baseline cannot beat
# the stack by seeing a column the stack never gets.
RAW_CATALOG_META_FEATURES = [
    "period",
    "period_error",
    "duration",
    "depth",
    "planet_radius",
    "equilibrium_temp",
    "insolation_flux",
    "semi_major_axis",
    "impact_parameter",
    "rp_rs_ratio",
    "a_rs_ratio",
    "eccentricity",
    "star_temp",
    "star_logg",
    "star_radius",
    "star_mass",
    "star_metallicity",
    "star_density",
    "j_magnitude",
    "h_magnitude",
    "k_magnitude",
    "g_magnitude",
    "r_magnitude",
    "snr",
    "distance",
    "ttv_flag",
    "num_planets_in_system",
    "g_minus_r",
    "j_minus_h",
    "h_minus_k",
    "impact_parameter_available",
    "eccentricity_available",
    "star_mass_available",
    "star_metallicity_available",
    "ttv_flag_available",
    "snr_available",
    "semi_major_axis_available",
    "rp_rs_ratio_available",
    "a_rs_ratio_available",
    "star_density_available",
]

AGENT_CONFIGS = {
    "agent_1_orbital_periodicity": {
        "display": "Orbital Periodicity",
        "model": "weighted_ensemble",
        "model_params": {
            "iterations": 800,
            "learning_rate": 0.03,
            "depth": 8,
            "l2_leaf_reg": 3,
        },
        "ensemble_models": [
            {
                "name": "catboost_orbital",
                "model": "catboost",
                "weight": 0.45,
                "model_params": {
                    "iterations": 800,
                    "learning_rate": 0.03,
                    "depth": 8,
                    "l2_leaf_reg": 3,
                },
            },
            {
                "name": "lightgbm_orbital",
                "model": "lightgbm",
                "weight": 0.35,
                "model_params": {
                    "n_estimators": 900,
                    "learning_rate": 0.02,
                    "num_leaves": 31,
                    "max_depth": 8,
                    "min_child_samples": 15,
                    "subsample": 0.9,
                    "colsample_bytree": 0.9,
                    "reg_lambda": 0.2,
                },
            },
            {
                "name": "extra_trees_orbital",
                "model": "extra_trees",
                "weight": 0.20,
                "model_params": {
                    "n_estimators": 700,
                    "max_depth": None,
                    "min_samples_leaf": 2,
                    "max_features": "sqrt",
                },
            },
        ],
        "features": [
            "period",
            "period_error",
            "duration",
            "semi_major_axis",
            "eccentricity",
            "eccentricity_available",
            "log_period",
            "log_duration",
            "transit_duty_cycle",
            "sys_sibling_count",
            "sys_period_ratio_min",
            "sys_period_ratio_max",
        ],
    },
    "agent_2_transit_photometry": {
        "display": "Transit Photometry",
        "model": "weighted_ensemble",
        "model_params": {
            "iterations": 500,
            "learning_rate": 0.015,
            "depth": 8,
            "l2_leaf_reg": 6,
        },
        "ensemble_models": [
            {
                "name": "catboost_photometry",
                "model": "catboost",
                "weight": 0.45,
                "model_params": {
                    "iterations": 700,
                    "learning_rate": 0.015,
                    "depth": 8,
                    "l2_leaf_reg": 6,
                },
            },
            {
                "name": "lightgbm_photometry",
                "model": "lightgbm",
                "weight": 0.35,
                "model_params": {
                    "n_estimators": 900,
                    "learning_rate": 0.02,
                    "num_leaves": 31,
                    "max_depth": 6,
                    "min_child_samples": 15,
                    "subsample": 0.9,
                    "colsample_bytree": 0.9,
                    "reg_lambda": 0.25,
                },
            },
            {
                "name": "extra_trees_photometry",
                "model": "extra_trees",
                "weight": 0.20,
                "model_params": {
                    "n_estimators": 700,
                    "max_depth": None,
                    "min_samples_leaf": 2,
                    "max_features": "sqrt",
                },
            },
        ],
        "features": [
            "depth",
            "impact_parameter",
            "rp_rs_ratio",
            "a_rs_ratio",
            "impact_parameter_available",
            "rp_rs_ratio_available",
            "a_rs_ratio_available",
            "log_depth",
            "transit_duty_cycle",
            "log_transit_duty_cycle",
            "depth_rprs_residual_abs",
            "radius_rprs_residual_abs",
            "impact_grazing_risk",
            "impact_plausibility_margin",
            "a_rs_plausibility_margin",
        ],
    },
    "agent_3_host_star": {
        "display": "Host Star",
        "model": "catboost",
        "model_params": {
            "iterations": 800,
            "learning_rate": 0.015,
            "depth": 8,
            "l2_leaf_reg": 3,
        },
        "features": [
            "star_temp",
            "star_radius",
            "star_logg",
            "star_mass",
            "star_density",
            "star_metallicity",
            "star_mass_available",
            "star_metallicity_available",
            "star_density_available",
            "stellar_density_duration_residual_abs",
        ],
    },
    "agent_4_planet_plausibility": {
        "display": "Planet Plausibility",
        "model": "weighted_ensemble",
        "model_params": {
            "iterations": 800,
            "learning_rate": 0.015,
            "depth": 8,
            "l2_leaf_reg": 3,
        },
        "ensemble_models": [
            {
                "name": "catboost_plausibility",
                "model": "catboost",
                "weight": 0.45,
                "model_params": {
                    "iterations": 800,
                    "learning_rate": 0.015,
                    "depth": 8,
                    "l2_leaf_reg": 3,
                },
            },
            {
                "name": "lightgbm_plausibility",
                "model": "lightgbm",
                "weight": 0.35,
                "model_params": {
                    "n_estimators": 900,
                    "learning_rate": 0.02,
                    "num_leaves": 31,
                    "max_depth": 8,
                    "min_child_samples": 15,
                    "subsample": 0.9,
                    "colsample_bytree": 0.9,
                    "reg_lambda": 0.2,
                },
            },
            {
                "name": "extra_trees_plausibility",
                "model": "extra_trees",
                "weight": 0.20,
                "model_params": {
                    "n_estimators": 700,
                    "max_depth": None,
                    "min_samples_leaf": 2,
                    "max_features": "sqrt",
                },
            },
        ],
        "features": [
            "planet_radius",
            "equilibrium_temp",
            "insolation_flux",
            "log_planet_radius",
            "log_equilibrium_temp",
            "log_insolation_flux",
            "insolation_temp_residual_abs",
            "planet_density_log",
            "planet_density_plausible",
            "giant_radius_flag",
            "sys_min_radius",
            "sys_radius_range",
        ],
    },
    "agent_5_contamination": {
        "display": "Contamination",
        "model": "weighted_ensemble",
        "model_params": {
            "iterations": 500,
            "learning_rate": 0.015,
            "depth": 8,
            "l2_leaf_reg": 6,
        },
        "ensemble_models": [
            {
                "name": "catboost_contamination",
                "model": "catboost",
                "weight": 0.45,
                "model_params": {
                    "iterations": 700,
                    "learning_rate": 0.015,
                    "depth": 8,
                    "l2_leaf_reg": 6,
                },
            },
            {
                "name": "lightgbm_contamination",
                "model": "lightgbm",
                "weight": 0.35,
                "model_params": {
                    "n_estimators": 900,
                    "learning_rate": 0.02,
                    "num_leaves": 31,
                    "max_depth": 6,
                    "min_child_samples": 20,
                    "subsample": 0.9,
                    "colsample_bytree": 0.9,
                    "reg_lambda": 0.35,
                },
            },
            {
                "name": "extra_trees_contamination",
                "model": "extra_trees",
                "weight": 0.20,
                "model_params": {
                    "n_estimators": 700,
                    "max_depth": None,
                    "min_samples_leaf": 3,
                    "max_features": "sqrt",
                },
            },
        ],
        "low_signal": True,
        "features": [
            "g_magnitude",
            "r_magnitude",
            "j_magnitude",
            "h_magnitude",
            "k_magnitude",
            "g_minus_r",
            "j_minus_h",
            "h_minus_k",
            "distance",
            "g_minus_k",
            "r_minus_k",
            "j_minus_k",
            "optical_ir_color_span",
            "color_curvature_gr_jh",
            "mean_optical_mag",
            "mean_ir_mag",
            "optical_ir_excess",
            "log_distance",
            "abs_g_proxy",
            "abs_k_proxy",
            "faint_distance_risk",
            "star_temp",
            "star_radius",
        ],
    },
    "agent_6_multi_system": {
        "display": "Multi-System",
        "model": "weighted_ensemble",
        "model_params": {
            "n_estimators": 1200,
            "max_depth": None,
            "min_samples_leaf": 4,
            "max_features": "sqrt",
        },
        "ensemble_models": [
            {
                "name": "rf_multi_system",
                "model": "random_forest",
                "weight": 0.45,
                "model_params": {
                    "n_estimators": 1200,
                    "max_depth": None,
                    "min_samples_leaf": 4,
                    "max_features": "sqrt",
                },
            },
            {
                "name": "extra_trees_multi_system",
                "model": "extra_trees",
                "weight": 0.35,
                "model_params": {
                    "n_estimators": 900,
                    "max_depth": None,
                    "min_samples_leaf": 3,
                    "max_features": "sqrt",
                },
            },
            {
                "name": "logistic_multi_system",
                "model": "logistic_regression",
                "weight": 0.20,
                "model_params": {
                    "C": 0.5,
                },
            },
        ],
        "role": "multiplicity_evidence",
        "features": [
            "num_planets_in_system",
            "ttv_flag",
            "ttv_flag_available",
            "agent_6_multi_system_count_evidence",
            "agent_6_multi_system_ttv_evidence",
            "agent_6_multi_system_singleton_risk",
            "sys_sibling_count",
            "sys_is_multi",
            "sys_log_sibling_count",
            "sys_period_ratio_min",
            "sys_period_ratio_max",
            "sys_period_ratio_min_log",
            "sys_period_ratio_max_log",
            "sys_period_rank_pct",
            "sys_radius_range",
        ],
    },
    "agent_7_signal_quality": {
        "display": "Signal Quality",
        "model": "weighted_ensemble",
        "model_params": {
            "iterations": 800,
            "learning_rate": 0.015,
            "depth": 6,
            "l2_leaf_reg": 3,
        },
        "ensemble_models": [
            {
                "name": "catboost_signal",
                "model": "catboost",
                "weight": 0.45,
                "model_params": {
                    "iterations": 800,
                    "learning_rate": 0.015,
                    "depth": 6,
                    "l2_leaf_reg": 3,
                },
            },
            {
                "name": "lightgbm_signal",
                "model": "lightgbm",
                "weight": 0.35,
                "model_params": {
                    "n_estimators": 900,
                    "learning_rate": 0.02,
                    "num_leaves": 31,
                    "max_depth": 6,
                    "min_child_samples": 15,
                    "subsample": 0.9,
                    "colsample_bytree": 0.9,
                    "reg_lambda": 0.2,
                },
            },
            {
                "name": "extra_trees_signal",
                "model": "extra_trees",
                "weight": 0.20,
                "model_params": {
                    "n_estimators": 700,
                    "max_depth": None,
                    "min_samples_leaf": 2,
                    "max_features": "sqrt",
                },
            },
        ],
        "features": [
            "snr",
            "snr_available",
            "period_error",
            "log_snr",
            "snr_depth_ratio_log",
            "sys_max_snr",
            "log_period_error",
            "relative_period_error_log",
            "period_precision_score",
            "snr_duration_ratio_log",
            "snr_period_error_ratio_log",
            "snr_duty_cycle_ratio_log",
            "depth_snr_interaction_log",
            "sys_snr_to_max",
            "sys_depth_to_mean",
            "sys_duration_to_mean",
        ],
    },
    "agent_8_false_positive": {
        "display": "Physical False-Positive Evidence",
        "model": "weighted_ensemble",
        "model_params": {
            "C": 0.25,
        },
        "ensemble_models": [
            {
                "name": "logistic_false_positive",
                "model": "logistic_regression",
                "weight": 0.20,
                "model_params": {
                    "C": 0.25,
                },
            },
            {
                "name": "lightgbm_false_positive",
                "model": "lightgbm",
                "weight": 0.45,
                "model_params": {
                    "n_estimators": 700,
                    "learning_rate": 0.03,
                    "num_leaves": 31,
                    "max_depth": 6,
                    "min_child_samples": 20,
                    "subsample": 1.0,
                    "colsample_bytree": 0.9,
                    "reg_lambda": 0.5,
                },
            },
            {
                "name": "extra_trees_false_positive",
                "model": "extra_trees",
                "weight": 0.35,
                "model_params": {
                    "n_estimators": 500,
                    "max_depth": None,
                    "min_samples_leaf": 3,
                    "max_features": "sqrt",
                },
            },
        ],
        "role": "false_positive_risk_evidence",
        # source_mission is intentionally excluded to reduce mission shortcut risk.
        #
        # This agent used to read the Robovetter centroid-offset and stellar-eclipse flags.
        # Those are disposition products, and because they are populated for Kepler only the
        # agent scored 0.5817 ROC-AUC on TESS -- barely above chance. It now carries the
        # physical false-positive evidence a catalog row actually supports: the stellar
        # density implied by the transit duration against the catalogued density (the classic
        # eclipsing-binary discriminant), grazing geometry, depth/Rp-R* inconsistency
        # (blends and dilution), implausible planet density and radius, and optical-infrared
        # colour excess from a contaminating companion. All three missions populate these.
        "features": [
            "stellar_density_duration_residual_abs",
            "impact_grazing_risk",
            "impact_plausibility_margin",
            "depth_rprs_residual_abs",
            "radius_rprs_residual_abs",
            "a_rs_plausibility_margin",
            "planet_density_log",
            "planet_density_plausible",
            "giant_radius_flag",
            "optical_ir_excess",
            "faint_distance_risk",
            "log_depth",
            "rp_rs_ratio",
            "a_rs_ratio",
            "impact_parameter",
        ],
    },
    "agent_9_transit_diagnostic": {
        "display": "Transit Diagnostic",
        "model": "external_light_curve_cnn",
        "role": "raw_light_curve_morphology_evidence",
        "external_predictions": True,
        "requires_light_curve_data": True,
        "prediction_contract": str(TRANSIT_DIAGNOSTIC_CONTRACT_PATH),
        # Agent 9 intentionally has no catalog features. It consumes raw or
        # phase-folded light-curve diagnostics produced by case_08.
        "features": [],
        "extra_prediction_features": [
            "agent_9_lc_odd_even_delta",
            "agent_9_lc_secondary_depth_ratio",
            "agent_9_lc_primary_depth",
            "agent_9_lc_transit_points_log",
            "agent_9_lc_duration_phase",
            "agent_9_lc_global_depth",
            "agent_9_lc_global_center_depth",
            "agent_9_lc_global_snr_proxy",
            "agent_9_lc_local_depth",
            "agent_9_lc_local_center_depth",
            "agent_9_lc_local_snr_proxy",
            "agent_9_lc_local_half_depth_width",
            "agent_9_lc_local_asymmetry",
            "agent_9_lc_local_edge_contrast",
            "agent_9_lc_secondary_depth",
            "agent_9_lc_secondary_center_depth",
            "agent_9_lc_secondary_snr_proxy",
            "agent_9_lc_secondary_to_primary",
            "agent_9_lc_secondary_to_global",
            "agent_9_lc_local_global_depth_agreement",
            "agent_9_lc_per_transit_consistency_proxy",
            "agent_9_lc_v_shape_proxy",
            "agent_9_lc_morphology_quality_score",
            "agent_8_lc_false_positive_risk",
            "agent_5_lc_contamination_proxy",
            "agent_7_lc_signal_quality_score",
            "agent_2_lc_photometry_shape_score",
            "agent_9_lc_kepler_evidence",
            "agent_9_lc_k2_evidence",
            "agent_9_lc_tess_evidence",
            "agent_9_lc_mission_rank_score",
            "agent_9_transit_diagnostic_has_light_curve",
            "agent_9_selected_threshold",
        ],
        "expected_oof_column": "agent_9_transit_diagnostic_oof_probability",
        "expected_full_column": "agent_9_transit_diagnostic_full_probability",
    },
    "agent_10_centroid_pixel_contamination": {
        "display": "Centroid & Pixel Contamination",
        "model": "external_centroid_diagnostic",
        "role": "spatial_contamination_evidence",
        "external_predictions": True,
        "requires_light_curve_data": True,
        "features": [],
        "extra_prediction_features": [
            "agent_10_has_local_centroid",
            "agent_10_local_raw_fits_count",
            "agent_10_crowdsap_mean",
            "agent_10_flfrcsap_mean",
            "agent_10_quality_bad_fraction",
            "agent_10_in_transit_points",
            "agent_10_centroid_shift_px",
            "agent_10_centroid_shift_sigma",
            "agent_10_centroid_scatter_px",
            "agent_10_off_target_risk",
            "agent_10_pixel_contamination_score",
            "agent_10_centroid_consistency_score",
            "agent_10_difference_image_confidence",
            "agent_10_missing_raw_fits_flag",
        ],
        "expected_oof_column": "agent_10_centroid_pixel_contamination_oof_probability",
        "expected_full_column": "agent_10_centroid_pixel_contamination_full_probability",
    },
}

DEFAULT_EXCLUDED_META_AGENTS = []

META_MODEL_CONFIGS = {
    "lightgbm_meta": {
        # Case 33 (5 CV seeds): subsampling beats the previous setting on both
        # ROC-AUC (+0.00050) and R@P0.99 (+0.0153), with lower variance on both.
        "subsample": 0.8,
        "subsample_freq": 1,
        "n_estimators": 1500,
        "learning_rate": 0.015,
        "num_leaves": 15,
        "max_depth": 5,
        "min_child_samples": 10,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.05,
        "reg_lambda": 0.1,
    },
    "extra_trees_meta": {
        "n_estimators": 500,
        "max_depth": None,
        "min_samples_leaf": 2,
        "max_features": "log2",
    },
}
