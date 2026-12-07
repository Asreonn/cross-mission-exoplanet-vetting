"""Leak-aware feature engineering helpers for Pipeline 2.

These features are derived only from candidate/catalog measurement columns.
They intentionally avoid disposition labels, mission shortcut labels, and
post-validation metadata.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


EARTH_RADII_PER_SOLAR_RADIUS = 109.076
EARTH_DENSITY_G_CM3 = 5.514
MIN_PHYSICAL_DENSITY_G_CM3 = 0.1
MAX_PHYSICAL_DENSITY_G_CM3 = 30.0

META_ENGINEERED_FEATURES = [
    "log_period",
    "log_depth",
    "log_snr",
    "transit_duty_cycle",
    "log_transit_duty_cycle",
    "depth_rprs_residual_abs",
    "radius_rprs_residual_abs",
    "impact_grazing_risk",
    "impact_plausibility_margin",
    "a_rs_plausibility_margin",
    "stellar_density_duration_residual_abs",
    "insolation_temp_residual_abs",
    "planet_density_log",
    "planet_density_plausible",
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
    "log_period_error",
    "relative_period_error_log",
    "period_precision_score",
    "snr_duration_ratio_log",
    "snr_period_error_ratio_log",
    "snr_duty_cycle_ratio_log",
    "depth_snr_interaction_log",
]

SYSTEM_CONTEXT_FEATURES = [
    "sys_sibling_count",
    "sys_is_multi",
    "sys_max_snr",
    "sys_min_radius",
    "sys_period_ratio_min",
    "sys_period_ratio_max",
    "sys_depth_std",
    "sys_radius_range",
    "sys_mean_depth",
    "sys_mean_duration",
    "sys_log_sibling_count",
    "sys_period_ratio_min_log",
    "sys_period_ratio_max_log",
    "sys_snr_to_max",
    "sys_depth_to_mean",
    "sys_duration_to_mean",
    "sys_radius_to_min",
    "sys_period_rank_pct",
]

AGENT_DOMAIN_EVIDENCE_FEATURES = [
    "agent_6_multi_system_count_evidence",
    "agent_6_multi_system_ttv_evidence",
    "agent_6_multi_system_singleton_risk",
]

PREDICTION_EVIDENCE_SUFFIXES = (
    "_oof_centered_evidence",
    "_oof_uncertainty",
    "_oof_risk",
    "_oof_confidence",
    "_oof_agreement",
    "_oof_fusion",
    "_oof_joint_evidence",
    "_oof_disagreement",
    "_oof_mismatch_risk",
    "_oof_gated_evidence",
    "_oof_veto_risk",
)


def _numeric(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce").astype(float)


def _positive(series: pd.Series) -> pd.Series:
    return series.where(series > 0)


def _safe_log1p(series: pd.Series) -> pd.Series:
    return np.log1p(series.clip(lower=0))


def estimate_mass_earth_radii(radius_re: pd.Series) -> pd.Series:
    radius = _positive(radius_re)
    mass = pd.Series(np.nan, index=radius.index, dtype=float)
    mask = radius.notna() & (radius < 1.23)
    mass.loc[mask] = 0.9718 * radius.loc[mask].pow(3.58)
    mask = radius.notna() & (radius >= 1.23) & (radius < 14.26)
    mass.loc[mask] = 1.436 * radius.loc[mask].pow(1.70)
    mask = radius.notna() & (radius >= 14.26) & (radius < 27.0)
    mass.loc[mask] = 0.486 * radius.loc[mask].pow(1.01)
    return mass


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    period = _numeric(out, "period")
    duration = _numeric(out, "duration")
    depth = _numeric(out, "depth")
    snr = _numeric(out, "snr")
    rp_rs = _numeric(out, "rp_rs_ratio")
    a_rs = _numeric(out, "a_rs_ratio")
    impact = _numeric(out, "impact_parameter")
    planet_radius = _numeric(out, "planet_radius")
    star_radius = _numeric(out, "star_radius")
    star_density = _numeric(out, "star_density")
    equilibrium_temp = _numeric(out, "equilibrium_temp")
    insolation = _numeric(out, "insolation_flux")
    period_error = _numeric(out, "period_error")
    g_mag = _numeric(out, "g_magnitude")
    r_mag = _numeric(out, "r_magnitude")
    j_mag = _numeric(out, "j_magnitude")
    h_mag = _numeric(out, "h_magnitude")
    k_mag = _numeric(out, "k_magnitude")
    distance = _numeric(out, "distance")

    out["log_period"] = _safe_log1p(period)
    out["log_duration"] = _safe_log1p(duration)
    out["log_depth"] = _safe_log1p(depth)
    out["log_snr"] = _safe_log1p(snr)
    out["log_period_error"] = _safe_log1p(period_error)
    out["log_planet_radius"] = _safe_log1p(planet_radius)
    out["log_equilibrium_temp"] = _safe_log1p(equilibrium_temp)
    out["log_insolation_flux"] = _safe_log1p(insolation)

    duty = duration / (period * 24.0)
    out["transit_duty_cycle"] = duty.replace([np.inf, -np.inf], np.nan).clip(lower=0, upper=1)
    out["log_transit_duty_cycle"] = _safe_log1p(out["transit_duty_cycle"])
    relative_period_error = period_error / period.clip(lower=1e-12)
    out["relative_period_error_log"] = _safe_log1p(relative_period_error.replace([np.inf, -np.inf], np.nan))
    out["period_precision_score"] = -np.log10(relative_period_error.clip(lower=1e-12)).replace(
        [np.inf, -np.inf], np.nan
    )
    out["snr_duration_ratio_log"] = _safe_log1p(snr / duration.clip(lower=1e-6))
    out["snr_period_error_ratio_log"] = _safe_log1p(snr / period_error.clip(lower=1e-12))
    out["snr_duty_cycle_ratio_log"] = _safe_log1p(snr / out["transit_duty_cycle"].clip(lower=1e-8))
    out["depth_snr_interaction_log"] = _safe_log1p(depth * snr)

    expected_depth_percent = 100.0 * rp_rs.pow(2)
    out["depth_rprs_residual_abs"] = (
        _safe_log1p(depth) - _safe_log1p(expected_depth_percent)
    ).abs()

    expected_radius = rp_rs * star_radius * EARTH_RADII_PER_SOLAR_RADIUS
    out["radius_rprs_residual_abs"] = (
        _safe_log1p(planet_radius) - _safe_log1p(expected_radius)
    ).abs()

    out["impact_grazing_risk"] = (impact > 1.0).astype("float64")
    out["impact_plausibility_margin"] = (1.0 + rp_rs - impact).replace([np.inf, -np.inf], np.nan)
    out["a_rs_plausibility_margin"] = (a_rs - (1.0 + rp_rs)).replace([np.inf, -np.inf], np.nan)

    density_term = np.cbrt(_positive(star_density))
    duration_proxy = np.cbrt(_positive(period)) / density_term
    out["stellar_density_duration_residual_abs"] = (
        _safe_log1p(duration) - _safe_log1p(duration_proxy)
    ).abs()

    expected_temp = 278.0 * _positive(insolation).pow(0.25)
    out["insolation_temp_residual_abs"] = (
        np.log(_positive(equilibrium_temp)) - np.log(_positive(expected_temp))
    ).abs().replace([np.inf, -np.inf], np.nan)

    mass_est = estimate_mass_earth_radii(planet_radius)
    density = (mass_est / planet_radius.pow(3)) * EARTH_DENSITY_G_CM3
    density = density.replace([np.inf, -np.inf], np.nan)
    out["planet_density_log"] = _safe_log1p(density)
    plausible = pd.Series(np.nan, index=out.index, dtype=float)
    valid = density.notna()
    plausible.loc[valid] = (
        (density.loc[valid] >= MIN_PHYSICAL_DENSITY_G_CM3)
        & (density.loc[valid] <= MAX_PHYSICAL_DENSITY_G_CM3)
    ).astype(float)
    out["planet_density_plausible"] = plausible
    out["giant_radius_flag"] = (planet_radius > 14.0).astype("float64")
    out["snr_depth_ratio_log"] = _safe_log1p(snr / depth.clip(lower=1e-6))

    out["g_minus_k"] = g_mag - k_mag
    out["r_minus_k"] = r_mag - k_mag
    out["j_minus_k"] = j_mag - k_mag
    out["optical_ir_color_span"] = g_mag - k_mag
    out["color_curvature_gr_jh"] = (g_mag - r_mag) - (j_mag - h_mag)
    out["mean_optical_mag"] = pd.concat([g_mag, r_mag], axis=1).mean(axis=1)
    out["mean_ir_mag"] = pd.concat([j_mag, h_mag, k_mag], axis=1).mean(axis=1)
    out["optical_ir_excess"] = out["mean_optical_mag"] - out["mean_ir_mag"]
    out["log_distance"] = _safe_log1p(distance)
    distance_modulus = 5.0 * np.log10(distance.clip(lower=1e-6)) - 5.0
    out["abs_g_proxy"] = g_mag - distance_modulus
    out["abs_k_proxy"] = k_mag - distance_modulus
    out["faint_distance_risk"] = _safe_log1p(g_mag.clip(lower=0) * distance.clip(lower=0))

    # The Robovetter centroid-offset and stellar-eclipse flags used to be aggregated here into
    # fp_any_flag / fp_flag_count / fp_known_count / fp_unknown_fraction /
    # fp_clean_known_fraction. They are disposition products populated for Kepler only, so a
    # model reading them is partly reading its own label; see EXCLUDED_LABEL_ADJACENT_FEATURES
    # in config.py. Their physical replacements are the residual and plausibility margins
    # computed above.

    return out


def _period_ratios_for_group(periods: pd.Series) -> tuple[float, float]:
    """Return (min_ratio, max_ratio) for adjacent sorted periods within a host."""
    vals = periods.dropna().sort_values().values
    if len(vals) < 2:
        return np.nan, np.nan
    ratios = vals[1:] / np.maximum(vals[:-1], 1e-12)
    return float(np.min(ratios)), float(np.max(ratios))


def add_system_context_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add label-free features derived from sibling candidates in the same host system.

    All features are computed from catalog measurement columns only (no target usage).
    """
    out = df.copy()
    host = out["host_star_id"].astype(str)
    period = _numeric(out, "period")
    depth = _numeric(out, "depth")
    snr = _numeric(out, "snr")
    radius = _numeric(out, "planet_radius")
    duration = _numeric(out, "duration")

    # Sibling count
    out["sys_sibling_count"] = host.map(host.value_counts()).astype(float)
    out["sys_is_multi"] = (out["sys_sibling_count"] > 1).astype(float)

    # Group-level statistics
    out["sys_max_snr"] = host.map(
        pd.DataFrame({"host": host, "val": snr}).groupby("host")["val"].max()
    ).astype(float)
    out["sys_min_radius"] = host.map(
        pd.DataFrame({"host": host, "val": radius}).groupby("host")["val"].min()
    ).astype(float)
    out["sys_depth_std"] = host.map(
        pd.DataFrame({"host": host, "val": depth}).groupby("host")["val"].std()
    ).fillna(0).astype(float)
    out["sys_radius_range"] = host.map(
        pd.DataFrame({"host": host, "val": radius}).groupby("host")["val"].apply(
            lambda s: s.max() - s.min() if len(s) > 1 else 0.0
        )
    ).astype(float)
    out["sys_mean_depth"] = host.map(
        pd.DataFrame({"host": host, "val": depth}).groupby("host")["val"].mean()
    ).astype(float)
    out["sys_mean_duration"] = host.map(
        pd.DataFrame({"host": host, "val": duration}).groupby("host")["val"].mean()
    ).astype(float)
    out["sys_log_sibling_count"] = _safe_log1p(out["sys_sibling_count"])

    # Period ratios (MMR proxy)
    period_ratios = (
        pd.DataFrame({"host": host, "period": period})
        .groupby("host")["period"]
        .apply(lambda s: _period_ratios_for_group(s))
    )
    ratio_df = pd.DataFrame(
        period_ratios.tolist(), index=period_ratios.index, columns=["ratio_min", "ratio_max"]
    )
    out["sys_period_ratio_min"] = host.map(ratio_df["ratio_min"]).astype(float)
    out["sys_period_ratio_max"] = host.map(ratio_df["ratio_max"]).astype(float)
    out["sys_period_ratio_min_log"] = _safe_log1p(out["sys_period_ratio_min"])
    out["sys_period_ratio_max_log"] = _safe_log1p(out["sys_period_ratio_max"])
    out["sys_snr_to_max"] = (snr / out["sys_max_snr"].clip(lower=1e-6)).replace([np.inf, -np.inf], np.nan)
    out["sys_depth_to_mean"] = (depth / out["sys_mean_depth"].clip(lower=1e-6)).replace([np.inf, -np.inf], np.nan)
    out["sys_duration_to_mean"] = (duration / out["sys_mean_duration"].clip(lower=1e-6)).replace(
        [np.inf, -np.inf], np.nan
    )
    out["sys_radius_to_min"] = (radius / out["sys_min_radius"].clip(lower=1e-6)).replace([np.inf, -np.inf], np.nan)
    out["sys_period_rank_pct"] = pd.DataFrame({"host": host, "period": period}).groupby("host")["period"].rank(pct=True)

    return out


def add_system_context_features_split_aware(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> pd.DataFrame:
    """Compute system context within each split partition without using labels.

    Validation candidates can use sibling candidate measurements from the same
    validation host because those catalog measurements are available at runtime;
    target labels are never used.
    """
    out = df.copy()
    for col in SYSTEM_CONTEXT_FEATURES:
        out[col] = np.nan

    for idx in (train_idx, val_idx):
        if len(idx) == 0:
            continue
        subset = add_system_context_features(df.iloc[idx].copy())
        out.loc[df.index[idx], SYSTEM_CONTEXT_FEATURES] = subset[SYSTEM_CONTEXT_FEATURES].to_numpy()
    return out


def add_system_context_features_fold_aware(
    df: pd.DataFrame,
    train_idx: np.ndarray,
) -> pd.DataFrame:
    """Compute system-context features using only train-set rows, then map to full df.

    This avoids subtle leakage where validation-set candidates influence
    group statistics for their host star.
    """
    out = df.copy()
    host_full = out["host_star_id"].astype(str)
    train_mask = np.zeros(len(df), dtype=bool)
    train_mask[train_idx] = True

    train_df = df.iloc[train_idx].copy()
    host_train = train_df["host_star_id"].astype(str)

    period_t = _numeric(train_df, "period")
    depth_t = _numeric(train_df, "depth")
    snr_t = _numeric(train_df, "snr")
    radius_t = _numeric(train_df, "planet_radius")
    duration_t = _numeric(train_df, "duration")

    # Build stats from train-only rows
    counts = host_train.value_counts()
    grp = pd.DataFrame({"host": host_train})
    grp["snr"] = snr_t.values
    grp["radius"] = radius_t.values
    grp["depth"] = depth_t.values
    grp["duration"] = duration_t.values
    grp["period"] = period_t.values
    g = grp.groupby("host")

    stats = pd.DataFrame(index=counts.index)
    stats["sys_sibling_count"] = counts.astype(float)
    stats["sys_is_multi"] = (counts > 1).astype(float)
    stats["sys_max_snr"] = g["snr"].max()
    stats["sys_min_radius"] = g["radius"].min()
    stats["sys_depth_std"] = g["depth"].std().fillna(0)
    stats["sys_radius_range"] = g["radius"].apply(
        lambda s: s.max() - s.min() if len(s) > 1 else 0.0
    )
    stats["sys_mean_depth"] = g["depth"].mean()
    stats["sys_mean_duration"] = g["duration"].mean()

    pr = g["period"].apply(lambda s: _period_ratios_for_group(s))
    ratio_df = pd.DataFrame(pr.tolist(), index=pr.index, columns=["ratio_min", "ratio_max"])
    stats["sys_period_ratio_min"] = ratio_df["ratio_min"]
    stats["sys_period_ratio_max"] = ratio_df["ratio_max"]

    # Map train stats to all rows (val rows whose host isn't in train get NaN → filled)
    for col in SYSTEM_CONTEXT_FEATURES:
        out[col] = host_full.map(stats[col]).astype(float)

    return out


def add_agent_domain_evidence_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    n_planets = _numeric(out, "num_planets_in_system")
    ttv = _numeric(out, "ttv_flag").fillna(0)
    ttv_available = _numeric(out, "ttv_flag_available").fillna(0)
    out["agent_6_multi_system_count_evidence"] = ((n_planets - 1.0) / 4.0).clip(lower=0, upper=1)
    out["agent_6_multi_system_ttv_evidence"] = (ttv * ttv_available).clip(lower=0, upper=1)
    out["agent_6_multi_system_singleton_risk"] = (n_planets <= 1).astype("float64")

    # Agent 8's gate and veto used to be read off the Robovetter flags. They are now the two
    # physical false-positive signatures a catalog row supports on all three missions:
    # grazing geometry (a V-shaped eclipse rather than a flat-bottomed transit) and a planet
    # bulk density outside the physically allowed range.
    return out


def add_prediction_evidence_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    def probability(column: str) -> pd.Series | None:
        if column not in out.columns:
            return None
        values = pd.to_numeric(out[column], errors="coerce")
        return values.where((values >= 0.0) & (values <= 1.0)).clip(lower=0.0, upper=1.0)

    def evidence(column: str, default: float = 0.0) -> pd.Series:
        values = probability(column)
        if values is None:
            return pd.Series(default, index=out.index, dtype=float)
        return values.fillna(default)

    for kind in ("oof", "full"):
        agent6 = f"agent_6_multi_system_{kind}_probability"
        if agent6 in out.columns:
            prob = probability(agent6)
            out[f"agent_6_multi_system_{kind}_centered_evidence"] = prob - 0.5
            out[f"agent_6_multi_system_{kind}_uncertainty"] = 1.0 - (prob - 0.5).abs() * 2.0
            multiplicity_gate = pd.concat(
                [
                    evidence("agent_6_multi_system_count_evidence"),
                    evidence("agent_6_multi_system_ttv_evidence"),
                    evidence("sys_is_multi"),
                ],
                axis=1,
            ).max(axis=1)
            singleton_risk = evidence("agent_6_multi_system_singleton_risk")
            out[f"agent_6_multi_system_{kind}_gated_evidence"] = prob * multiplicity_gate
            out[f"agent_6_multi_system_singleton_{kind}_veto_risk"] = (1.0 - prob) * singleton_risk

        agent8 = f"agent_8_false_positive_{kind}_probability"
        if agent8 in out.columns:
            prob = probability(agent8)
            out[f"agent_8_false_positive_{kind}_risk"] = 1.0 - prob
            out[f"agent_8_false_positive_{kind}_confidence"] = (prob - 0.5).abs() * 2.0
            grazing_risk = evidence("impact_grazing_risk")
            density_plausible = evidence("planet_density_plausible", default=0.5)
            out[f"agent_8_false_positive_{kind}_gated_evidence"] = prob * density_plausible
            out[f"agent_8_false_positive_{kind}_veto_risk"] = (1.0 - prob) * grazing_risk

        agent9 = f"agent_9_transit_diagnostic_{kind}_probability"
        if agent9 in out.columns:
            prob = probability(agent9)
            out[f"agent_9_transit_diagnostic_{kind}_centered_evidence"] = prob - 0.5
            out[f"agent_9_transit_diagnostic_{kind}_uncertainty"] = 1.0 - (prob - 0.5).abs() * 2.0
            out[f"agent_9_transit_diagnostic_{kind}_confidence"] = (prob - 0.5).abs() * 2.0

        agent2 = f"agent_2_transit_photometry_{kind}_probability"
        if agent2 in out.columns and agent9 in out.columns:
            agent2_prob = probability(agent2)
            agent9_prob = probability(agent9)
            has_lc = evidence("agent_9_transit_diagnostic_has_light_curve")
            agent9_for_fusion = agent9_prob.where(has_lc > 0, agent2_prob)
            lc_weight = 0.55 * has_lc.clip(lower=0.0, upper=1.0)
            fusion = agent2_prob * (1.0 - lc_weight) + agent9_for_fusion * lc_weight
            disagreement = (agent2_prob - agent9_for_fusion).abs()
            out[f"agent_2_9_photometry_transit_{kind}_fusion"] = fusion
            out[f"agent_2_9_photometry_transit_{kind}_centered_evidence"] = fusion - 0.5
            out[f"agent_2_9_photometry_transit_{kind}_confidence"] = (fusion - 0.5).abs() * 2.0
            out[f"agent_2_9_photometry_transit_{kind}_agreement"] = 1.0 - disagreement
            out[f"agent_2_9_photometry_transit_{kind}_disagreement"] = disagreement
            out[f"agent_2_9_photometry_transit_{kind}_joint_evidence"] = agent2_prob * agent9_for_fusion
            out[f"agent_2_9_photometry_transit_catalog_high_lc_low_{kind}_mismatch_risk"] = (
                agent2_prob * (1.0 - agent9_for_fusion) * has_lc
            )
            out[f"agent_2_9_photometry_transit_lc_high_catalog_low_{kind}_mismatch_risk"] = (
                agent9_for_fusion * (1.0 - agent2_prob) * has_lc
            )

        agent10 = f"agent_10_centroid_pixel_contamination_{kind}_probability"
        if agent10 in out.columns:
            prob = probability(agent10)
            out[f"agent_10_centroid_pixel_contamination_{kind}_clean_evidence"] = prob
            out[f"agent_10_centroid_pixel_contamination_{kind}_risk"] = 1.0 - prob
            out[f"agent_10_centroid_pixel_contamination_{kind}_confidence"] = (prob - 0.5).abs() * 2.0

            if agent9 in out.columns:
                agent9_prob = probability(agent9)
                out[f"agent_9_good_agent_10_spatial_{kind}_risk"] = agent9_prob * (1.0 - prob)
                out[f"agent_9_agent_10_{kind}_agreement"] = 1.0 - (agent9_prob - prob).abs()

            agent5 = f"agent_5_contamination_{kind}_probability"
            if agent5 in out.columns:
                agent5_prob = probability(agent5)
                out[f"agent_5_agent_10_contamination_{kind}_agreement"] = 1.0 - (agent5_prob - prob).abs()

            if agent8 in out.columns:
                agent8_prob = probability(agent8)
                out[f"agent_8_clean_agent_10_spatial_{kind}_risk"] = agent8_prob * (1.0 - prob)
                out[f"agent_8_agent_10_{kind}_agreement"] = 1.0 - (agent8_prob - prob).abs()
    return out


def clean_model_features(df: pd.DataFrame, columns: list[str], fill_value: float = -1.0) -> pd.DataFrame:
    cleaned = df[columns].copy()
    for column in columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    return cleaned.replace([np.inf, -np.inf], np.nan).fillna(fill_value)
