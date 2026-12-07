"""W4 candidate catalog features.

Legitimate catalog-only transforms on top of the canonical 110-feature meta input.
Nothing here uses light curves, pixels, dispositions, or labels. Raw columns carry a
-1 sentinel for "missing"; every derived quantity masks non-physical inputs first.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

G_CGS = 6.6743e-8
M_SUN_G = 1.989e33
R_SUN_CM = 6.957e10
LOG10_GM_SUN_OVER_RSUN2 = 4.43812  # log10 surface gravity of the Sun, cgs
EARTH_RADII_PER_SOLAR_RADIUS = 109.076

# raw catalog columns that are strictly positive when present
_POSITIVE = (
    "period", "duration", "depth", "planet_radius", "equilibrium_temp",
    "insolation_flux", "semi_major_axis", "impact_parameter", "rp_rs_ratio",
    "a_rs_ratio", "star_temp", "star_radius", "star_mass", "star_density",
    "snr", "distance",
)
# raw catalog columns where -1 is the sentinel (value may legitimately be <= 0)
_SENTINEL = ("star_logg", "star_metallicity", "eccentricity", "j_magnitude",
             "h_magnitude", "k_magnitude", "g_magnitude", "r_magnitude",
             "g_minus_r", "j_minus_h", "h_minus_k", "ttv_flag")


def _num(df: pd.DataFrame, name: str) -> pd.Series:
    return pd.to_numeric(df[name], errors="coerce").astype(float)


def _pos(df: pd.DataFrame, name: str) -> pd.Series:
    return _num(df, name).where(lambda s: s > 0)


def _slog(series: pd.Series) -> pd.Series:
    return np.log(series.where(series > 0))


def build_extra(df: pd.DataFrame) -> pd.DataFrame:
    """Return a row_index-keyed frame of candidate features."""
    out = pd.DataFrame({"row_index": _num(df, "row_index").astype(int)})
    n = len(df)

    period = _pos(df, "period")
    period_error = _pos(df, "period_error")
    duration = _pos(df, "duration")
    depth = _pos(df, "depth")
    snr = _pos(df, "snr")
    rp_rs = _pos(df, "rp_rs_ratio")
    a_rs = _pos(df, "a_rs_ratio")
    impact = _pos(df, "impact_parameter")
    star_radius = _pos(df, "star_radius")
    star_mass = _pos(df, "star_mass")
    star_density = _pos(df, "star_density")
    star_temp = _pos(df, "star_temp")
    star_logg = _num(df, "star_logg").where(lambda s: s != -1.0)
    star_metal = _num(df, "star_metallicity").where(lambda s: s != -1.0)
    ecc = _num(df, "eccentricity").where(lambda s: s >= 0)
    num_pl = _num(df, "num_planets_in_system").where(lambda s: s >= 1)
    g_mag = _num(df, "g_magnitude").where(lambda s: s != -1.0)
    r_mag = _num(df, "r_magnitude").where(lambda s: s != -1.0)
    j_mag = _num(df, "j_magnitude").where(lambda s: s != -1.0)
    h_mag = _num(df, "h_magnitude").where(lambda s: s != -1.0)
    k_mag = _num(df, "k_magnitude").where(lambda s: s != -1.0)
    g_minus_r = _num(df, "g_minus_r").where(lambda s: s != -1.0)

    P_s = period * 86400.0
    k = rp_rs
    b = impact
    aRs_rho = np.cbrt(G_CGS * star_density * P_s.pow(2) / (3.0 * np.pi))
    aRs_mass = (
        np.cbrt(G_CGS * M_SUN_G * star_mass * P_s.pow(2) / (4.0 * np.pi ** 2))
        / (R_SUN_CM * star_radius)
    )

    # ---- period / timing precision -------------------------------------------------
    out["w4_p_err_over_dur"] = (period_error / duration).replace([np.inf, -np.inf], np.nan)
    out["w4_p_err_over_numpl"] = (period_error / num_pl).replace([np.inf, -np.inf], np.nan)
    out["w4_p_err_times_snr"] = period_error * snr
    out["w4_p_err_over_snr"] = (period_error / snr).replace([np.inf, -np.inf], np.nan)
    out["w4_p_err_over_period_sq"] = (period_error / period.pow(2)).replace([np.inf, -np.inf], np.nan)

    # ---- depth vs radius -----------------------------------------------------------
    log_depth = _slog(depth)
    out["w4_d_depth_rprs_signed"] = log_depth - _slog(100.0 * rp_rs.pow(2))
    out["w4_d_radius_rprs_signed"] = (
        _slog(_pos(df, "planet_radius")) - _slog(rp_rs * star_radius * EARTH_RADII_PER_SOLAR_RADIUS)
    )
    out["w4_d_snr_over_depth"] = (snr / depth).replace([np.inf, -np.inf], np.nan)
    out["w4_d_depth_times_dur"] = depth * duration
    out["w4_d_depth_over_rprs"] = (depth / rp_rs).replace([np.inf, -np.inf], np.nan)
    # depth / (Rp/R*)^2: the consistency ratio used by the reported evaluation (depth in %)
    out["w4_d_depth_over_rprs_sq"] = (depth / (100.0 * rp_rs.pow(2))).replace(
        [np.inf, -np.inf], np.nan)

    # ---- duration vs stellar density / geometry ------------------------------------
    sin_arg = ((1.0 + k).pow(2) - b.pow(2)).where(lambda s: s > 0)
    expected_dur_h = (period / np.pi) * np.arcsin((np.sqrt(sin_arg) / a_rs).clip(upper=1.0)) * 24.0
    out["w4_t_dur_geom_signed"] = _slog(duration) - _slog(expected_dur_h)
    out["w4_t_dur_geom_abs"] = out["w4_t_dur_geom_signed"].abs()
    dur_proxy = np.cbrt(period) / np.cbrt(star_density)
    out["w4_t_density_dur_signed"] = _slog(duration) - _slog(dur_proxy)

    # ---- snr-like ------------------------------------------------------------------
    out["w4_s_snr_over_sqrt_npl"] = (snr / np.sqrt(num_pl)).replace([np.inf, -np.inf], np.nan)
    out["w4_s_snr_over_npl"] = (snr / num_pl).replace([np.inf, -np.inf], np.nan)
    out["w4_s_snr_over_sqrt_dur"] = (snr / np.sqrt(duration)).replace([np.inf, -np.inf], np.nan)
    out["w4_s_snr_over_rprs"] = (snr / rp_rs).replace([np.inf, -np.inf], np.nan)
    out["w4_s_snr_times_rprs"] = snr * rp_rs
    out["w4_s_snr_times_dur"] = snr * duration

    # ---- stellar consistency -------------------------------------------------------
    logg_pred = (LOG10_GM_SUN_OVER_RSUN2 + np.log10(star_mass) - 2.0 * np.log10(star_radius))
    out["w4_r_logg_residual_signed"] = star_logg - logg_pred
    out["w4_r_density_mr_signed"] = _slog(star_density) - _slog(star_mass / star_radius.pow(3))
    out["w4_r_mass_radius_ratio"] = (star_mass / star_radius).replace([np.inf, -np.inf], np.nan)
    out["w4_r_lum_proxy_log"] = 2.0 * np.log(star_radius) + 4.0 * np.log(star_temp)
    out["w4_r_temp_over_gr"] = (star_temp / g_minus_r).replace([np.inf, -np.inf], np.nan)
    out["w4_r_temp_times_gr"] = star_temp * g_minus_r

    # ---- geometry ------------------------------------------------------------------
    out["w4_g_a_rs_resid_signed"] = _slog(a_rs) - _slog(aRs_rho)
    out["w4_g_a_rs_mass_resid_signed"] = _slog(a_rs) - _slog(aRs_mass)
    out["w4_g_impact_sq"] = impact.pow(2)
    chord = ((1.0 + k).pow(2) - b.pow(2)).where(lambda s: s > 0)
    out["w4_g_chord_frac"] = np.sqrt(chord) / (1.0 + k)
    out["w4_g_a_rs_1me2"] = a_rs * (1.0 - ecc.pow(2))

    # ---- missingness ---------------------------------------------------------------
    miss_cols = list(_POSITIVE) + list(_SENTINEL)
    miss = pd.DataFrame({c: (pd.to_numeric(df[c], errors="coerce") == -1.0).astype(float)
                         for c in miss_cols})
    out["w4_m_n_missing"] = miss.sum(axis=1)
    avail_cols = [c for c in df.columns if c.endswith("_available")]
    avail = pd.DataFrame({c: (pd.to_numeric(df[c], errors="coerce").fillna(0) > 0).astype(float)
                          for c in avail_cols})
    out["w4_m_n_avail"] = avail.sum(axis=1)
    out["w4_m_avail_frac"] = out["w4_m_n_avail"] / max(len(avail_cols), 1)
    out["w4_m_avail_mask"] = sum(avail[c] * (2 ** i) for i, c in enumerate(sorted(avail_cols)))
    host = df["host_star_id"].astype(str)
    out["w4_m_host_missing_mean"] = host.map(
        pd.DataFrame({"h": host, "v": out["w4_m_n_missing"]}).groupby("h")["v"].mean()
    ).astype(float)
    out["w4_m_impact_x_ecc_avail"] = (
        avail.get("impact_parameter_available", pd.Series(0.0, index=df.index))
        * avail.get("eccentricity_available", pd.Series(0.0, index=df.index))
    )
    out["w4_m_snr_x_density_avail"] = (
        avail.get("snr_available", pd.Series(0.0, index=df.index))
        * avail.get("star_density_available", pd.Series(0.0, index=df.index))
    )
    core = ("period", "duration", "depth", "snr", "star_radius", "star_mass")
    out["w4_m_core_missing"] = pd.DataFrame(
        {c: (pd.to_numeric(df[c], errors="coerce") <= 0).astype(float) for c in core}
    ).sum(axis=1)

    assert len(out) == n
    return out.replace([np.inf, -np.inf], np.nan)


THEMES: dict[str, list[str]] = {
    "period": ["w4_p_err_over_dur", "w4_p_err_over_numpl", "w4_p_err_times_snr",
               "w4_p_err_over_snr", "w4_p_err_over_period_sq"],
    "depth": ["w4_d_depth_rprs_signed", "w4_d_radius_rprs_signed", "w4_d_snr_over_depth",
              "w4_d_depth_times_dur", "w4_d_depth_over_rprs"],
    # the five Branch B columns of the reported evaluation (depth / (Rp/R*)^2, as in Table 2)
    "depth_v4": ["w4_d_depth_rprs_signed", "w4_d_radius_rprs_signed", "w4_d_snr_over_depth",
                 "w4_d_depth_times_dur", "w4_d_depth_over_rprs_sq"],
    "duration": ["w4_t_dur_geom_signed", "w4_t_dur_geom_abs", "w4_t_density_dur_signed"],
    "snr": ["w4_s_snr_over_sqrt_npl", "w4_s_snr_over_npl", "w4_s_snr_over_sqrt_dur",
            "w4_s_snr_over_rprs", "w4_s_snr_times_rprs", "w4_s_snr_times_dur"],
    "stellar": ["w4_r_logg_residual_signed", "w4_r_density_mr_signed", "w4_r_mass_radius_ratio",
                "w4_r_lum_proxy_log", "w4_r_temp_over_gr", "w4_r_temp_times_gr"],
    "geometry": ["w4_g_a_rs_resid_signed", "w4_g_a_rs_mass_resid_signed", "w4_g_impact_sq",
                 "w4_g_chord_frac", "w4_g_a_rs_1me2"],
    "missing": ["w4_m_n_missing", "w4_m_n_avail", "w4_m_avail_frac", "w4_m_avail_mask",
                "w4_m_host_missing_mean", "w4_m_impact_x_ecc_avail", "w4_m_snr_x_density_avail",
                "w4_m_core_missing"],
}

ALL_NEW = [c for theme in THEMES.values() for c in theme]


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent / "harness"))
    from harness import META_OOF  # noqa: E402

    meta = pd.read_csv(META_OOF)
    ex = build_extra(meta)
    print("candidate count:", len(ALL_NEW))
    print("\nmissing fraction (nan) per candidate:")
    print(ex[ALL_NEW].isna().mean().round(3).to_string())
    print("\nn unique values:")
    print(ex[ALL_NEW].nunique().to_string())
    print("\ncorrelation with nearest existing feature (|r|>0.9 flagged):")
    base = meta.drop(columns=["row_index", "host_star_id", "source_mission", "target"])
    for c in ALL_NEW:
        s = ex[c]
        if s.notna().sum() < 100:
            print(f"  {c}: too few values")
            continue
        cors = base.corrwith(s, method="pearson").abs()
        top = cors.idxmax()
        print(f"  {c:34s} top={top:38s} r={cors.max():.3f}")

    # calibrate expected duration units
    dur = pd.to_numeric(meta["duration"], errors="coerce").where(lambda s: s > 0)
    ratio = (dur / (ex["w4_t_dur_geom_signed"].pipe(lambda r: np.exp(
        np.log(dur.where(dur > 0)) - r)))).dropna()
    print("\ngeom duration ratio (catalog/expected): median=%.3f  q05=%.3f q95=%.3f" % (
        ratio.median(), ratio.quantile(0.05), ratio.quantile(0.95)))
