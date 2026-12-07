#!/usr/bin/env python3
from __future__ import annotations

"""Phase 0 data preprocessing.

This script rebuilds the Phase 0 datasets (01–09) directly from the raw mission
catalogues under ``raw_data/``.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import json
import math

import numpy as np
import pandas as pd

RAW_DATA_DIR = Path("raw_data")
DATASETS_DIR = Path("datasets")
CNN_MANIFEST_DIR = DATASETS_DIR / "10_cnn_manifest"
CNN_MANIFEST_PATH = CNN_MANIFEST_DIR / "data.csv"

EARTH_RADIUS_M = 6.371e6
JUPITER_RADIUS_M = 7.1492e7
EARTH_MASS_KG = 5.972e24
JUPITER_MASS_KG = 1.898e27
SOLAR_MASS_KG = 1.98847e30
DENSITY_MIN_THRESHOLD_G_CC = 0.1
DENSITY_MAX_THRESHOLD_G_CC = 30.0

GLOBAL_EXTRA_COLUMNS: Tuple[str, ...] = ("planet_density_g_cc", "impossible_density_flag")
GLOBAL_NUMERIC_FEATURES: Tuple[str, ...] = GLOBAL_EXTRA_COLUMNS
SCALE_REGISTRY: Dict[str, Dict[str, Dict[str, float]]] = {}
MEDIAN_REGISTRY: Dict[str, Dict[str, float]] = {}


@dataclass(frozen=True)
class DatasetConfig:
    folder: str
    numeric_features: Tuple[str, ...]
    categorical_features: Tuple[str, ...] = ("dataset",)
    extra_columns: Tuple[str, ...] = ("disposition",)

    @property
    def target_columns(self) -> Tuple[str, ...]:
        """Columns that must appear (id + features + disposition + dataset)."""
        cols: List[str] = ["candidate_id"]
        cols.extend(self.numeric_features)
        for cat in self.categorical_features:
            if cat not in cols:
                cols.append(cat)
        for extra in self.extra_columns:
            if extra not in cols:
                cols.append(extra)
        for extra in GLOBAL_EXTRA_COLUMNS:
            if extra not in cols:
                cols.append(extra)
        return tuple(cols)


DATASET_CONFIGS: Tuple[DatasetConfig, ...] = (
    DatasetConfig(
        folder="01_signal_quality",
        numeric_features=("signal_to_noise", "depth_ppm", "duration_hr", "period_days"),
    ),
    DatasetConfig(
        folder="02_fraud_detector",
        numeric_features=(
            "not_transit_like_flag",
            "stellar_eclipse_flag",
            "centroid_offset_flag",
            "contamination_flag",
        ),
    ),
    DatasetConfig(
        folder="03_symmetry_inspector",
        numeric_features=(
            "impact_parameter",
            "duration_hr",
            "depth_ppm",
            "planet_to_star_radius_ratio",
            "a_over_rstar",
        ),
    ),
    DatasetConfig(
        folder="04_clockwork_specialist",
        numeric_features=("period_days", "period_error", "ttv_flag"),
    ),
    DatasetConfig(
        folder="05_portrait_artist",
        numeric_features=(
            "star_radius_solar_radii",
            "star_temp_k",
            "depth_ppm",
            "planet_radius_earth_radii",
            "equilibrium_temp_k",
        ),
    ),
    DatasetConfig(
        folder="06_star_analyst",
        numeric_features=(
            "star_temp_k",
            "star_logg",
            "star_mass_solar_mass",
            "star_radius_solar_radii",
            "star_metallicity_dex",
            "star_luminosity_logsol",
            "star_density_g_cc",
        ),
    ),
    DatasetConfig(
        folder="07_architect",
        numeric_features=("host_star_id", "planet_count_in_system", "period_days"),
    ),
    DatasetConfig(
        folder="08_data_source_reliability",
        numeric_features=("period_days", "koi_score", "tess_disp_code"),
        categorical_features=("dataset", "tess_disp"),
    ),
    DatasetConfig(
        folder="09_anomaly_detector",
        numeric_features=(
            "signal_to_noise",
            "impact_parameter",
            "period_days",
            "duration_hr",
            "planet_to_star_radius_ratio",
            "a_over_rstar",
        ),
    ),
)

def _safe_read_csv(path: Path, **kwargs: object) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, comment="#", **kwargs)
    except Exception:
        return pd.DataFrame()

def _normalise_period_columns(df: pd.DataFrame) -> pd.DataFrame:
    period_cols = [c for c in df.columns if c.startswith("period_days")]
    if not period_cols:
        return df
    base = df.get("period_days")
    if base is None:
        df["period_days"] = pd.NA
    for col in period_cols:
        if col == "period_days":
            continue
        df["period_days"] = df["period_days"].fillna(df[col])
    drop_cols = [c for c in period_cols if c != "period_days"]
    df = df.drop(columns=drop_cols, errors="ignore")
    return df

def _load_kepler_catalog() -> pd.DataFrame:
    path = RAW_DATA_DIR / "kepler.csv"
    df = _safe_read_csv(path)
    if df.empty:
        return df
    rename_map = {
        "kepid": "host_star_id",
        "kepoi_name": "candidate_id",
        "koi_disposition": "disposition",
        "koi_period": "period_days",
        "koi_duration": "duration_hr",
        "koi_depth": "depth_ppm",
        "koi_model_snr": "signal_to_noise",
        "koi_impact": "impact_parameter",
        "koi_fpflag_nt": "not_transit_like_flag",
        "koi_fpflag_ss": "stellar_eclipse_flag",
        "koi_fpflag_co": "centroid_offset_flag",
        "koi_fpflag_ec": "contamination_flag",
        "koi_period_err1": "period_error_up",
        "koi_period_err2": "period_error_down",
        "koi_score": "koi_score",
        "koi_steff": "star_temp_k",
        "koi_slogg": "star_logg",
        "koi_smass": "star_mass_solar_mass",
        "koi_srad": "star_radius_solar_radii",
        "koi_teq": "equilibrium_temp_k",
        "koi_prad": "planet_radius_earth_radii",
        "koi_ror": "planet_to_star_radius_ratio",
        "koi_srho": "star_density_g_cc",
    }
    keep = [c for c in rename_map if c in df.columns]
    if not keep or "disposition" not in [rename_map.get(c) for c in keep]:
        return pd.DataFrame()
    out = df[keep].rename(columns={k: rename_map[k] for k in keep}).copy()
    out["candidate_id"] = out["candidate_id"].astype(str).str.strip()
    out["disposition"] = out["disposition"].replace({'CANDIDATE': 'PLANET', 'CONFIRMED': 'PLANET'})
    out = out[out["disposition"].isin(["PLANET", "FALSE POSITIVE"])].copy()
    out["disposition"] = out["disposition"].replace({'FALSE POSITIVE': 'FALSE_POSITIVE'})
    for col in out.columns:
        if col in ("candidate_id", "disposition"):
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if "star_mass_solar_mass" in out.columns and "planet_mass_solar_mass" not in out.columns:
        out["planet_mass_solar_mass"] = out["star_mass_solar_mass"]
    if {"period_error_up", "period_error_down"}.issubset(out.columns):
        up = out["period_error_up"].abs()
        down = out["period_error_down"].abs()
        out["period_error"] = pd.concat([up, down], axis=1).mean(axis=1)
    out["dataset"] = "Kepler"
    return _normalise_period_columns(out)

def _load_tess_catalog() -> pd.DataFrame:
    path = RAW_DATA_DIR / "tess.csv"
    df = _safe_read_csv(path, dtype={"toi": str})
    if df.empty:
        return df
    rename_map = {
        "tid": "host_star_id",
        "toi": "candidate_id",
        "tfopwg_disp": "tess_disp", # Keep as tess_disp for feature use
        "pl_orbper": "period_days",
        "pl_trandurh": "duration_hr",
        "pl_trandep": "depth_ppm",
        "pl_rade": "planet_radius_earth_radii",
        "pl_eqt": "equilibrium_temp_k",
        "st_teff": "star_temp_k",
        "st_logg": "star_logg",
        "st_mass": "star_mass_solar_mass",
        "st_rad": "star_radius_solar_radii",
        "st_metfe": "star_metallicity_dex",
        "st_lum": "star_luminosity_logsol",
        "st_dens": "star_density_g_cc",
        "pl_imppar": "impact_parameter",
        "pl_ratdor": "a_over_rstar",
    }
    keep = [k for k in rename_map if k in df.columns]
    if not keep or "tess_disp" not in [rename_map.get(c) for c in keep]:
        return pd.DataFrame()
    out = df[keep].rename(columns={k: rename_map[k] for k in keep}).copy()
    out["candidate_id"] = out["candidate_id"].astype(str).str.strip()
    prefixed = out.copy()
    prefixed["candidate_id"] = "TOI-" + prefixed["candidate_id"]
    out = pd.concat([out, prefixed], ignore_index=True)

    # Create standardized 'disposition' column from 'tess_disp' for labels
    out["disposition"] = out["tess_disp"].replace({'CANDIDATE': 'PLANET', 'CP': 'PLANET', 'KP': 'PLANET', 'PC': 'PLANET'})
    out = out[out["disposition"].isin(["PLANET", "FALSE POSITIVE"])].copy()
    out["disposition"] = out["disposition"].replace({'FALSE POSITIVE': 'FALSE_POSITIVE'})

    for col in out.columns:
        if col in ("candidate_id", "disposition", "tess_disp"):
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["dataset"] = "TESS"
    disp_map = {"PLANET": 2, "FALSE_POSITIVE": 0}
    out["tess_disp_code"] = out["disposition"].str.upper().map(disp_map)
    return _normalise_period_columns(out)

def _load_k2_catalog() -> pd.DataFrame:
    path = RAW_DATA_DIR / "k2.csv"
    df = _safe_read_csv(path)
    if df.empty:
        return df
    rename_map = {
        "epic_candname": "candidate_id",
        "epic_hostname": "host_star_id",
        "disposition": "disposition",
        "pl_orbper": "period_days",
        "pl_trandur": "duration_hr",
        "pl_trandep": "depth_ppm",
        "pl_imppar": "impact_parameter",
        "pl_rade": "planet_radius_earth_radii",
        "pl_eqt": "equilibrium_temp_k",
        "st_teff": "star_temp_k",
        "st_logg": "star_logg",
        "st_mass": "star_mass_solar_mass",
        "st_rad": "star_radius_solar_radii",
        "st_met": "star_metallicity_dex",
        "pl_ratror": "planet_to_star_radius_ratio",
        "pl_ratdor": "a_over_rstar",
    }
    keep = [k for k in rename_map if k in df.columns]
    if not keep or "disposition" not in [rename_map.get(c) for c in keep]:
        print("Uyarı: k2.csv içinde etiket kolonu bulunamadı. K2 verisi atlanıyor.")
        return pd.DataFrame()
    out = df[keep].rename(columns={k: rename_map[k] for k in keep}).copy()
    out["candidate_id"] = out["candidate_id"].astype(str).str.strip()
    out["disposition"] = out["disposition"].replace({'CANDIDATE': 'PLANET', 'CONFIRMED': 'PLANET'})
    out = out[out["disposition"].isin(["PLANET", "FALSE POSITIVE"])].copy()
    out["disposition"] = out["disposition"].replace({'FALSE POSITIVE': 'FALSE_POSITIVE'})
    for col in out.columns:
        if col in ("candidate_id", "disposition"):
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["dataset"] = "K2"
    return _normalise_period_columns(out)

def _build_feature_union() -> pd.DataFrame:
    frames = [
        _load_kepler_catalog(),
        _load_tess_catalog(),
        _load_k2_catalog(),
    ]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=["candidate_id"])
    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined["candidate_id"] = combined["candidate_id"].astype(str).str.strip()
    combined = combined.sort_values("candidate_id").drop_duplicates("candidate_id", keep="first")
    if {"period_error_up", "period_error_down"}.issubset(combined.columns):
        up = combined.get("period_error_up", pd.Series(dtype=float)).abs()
        down = combined.get("period_error_down", pd.Series(dtype=float)).abs()
        combined["period_error"] = pd.concat([up, down], axis=1).mean(axis=1)
    combined = combined.drop(columns=["period_error_up", "period_error_down"], errors="ignore")
    combined = _compute_density_features(combined)
    return combined

def _compute_density_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    mass_kg = pd.Series(np.nan, index=result.index, dtype=float)
    if "planet_mass_jupiter" in result.columns:
        mass_kg = result["planet_mass_jupiter"].multiply(JUPITER_MASS_KG)
    if "planet_mass_earth" in result.columns:
        mass_kg = mass_kg.combine_first(result["planet_mass_earth"].multiply(EARTH_MASS_KG))
    if "planet_mass_solar_mass" in result.columns:
        mass_kg = mass_kg.combine_first(result["planet_mass_solar_mass"].multiply(SOLAR_MASS_KG))

    radius_m = pd.Series(np.nan, index=result.index, dtype=float)
    if "planet_radius_earth_radii" in result.columns:
        radius_m = result["planet_radius_earth_radii"].multiply(EARTH_RADIUS_M)
    if "planet_radius_jupiter_radii" in result.columns:
        radius_m = radius_m.combine_first(result["planet_radius_jupiter_radii"].multiply(JUPITER_RADIUS_M))

    volume_m3 = (4.0 / 3.0) * math.pi * (radius_m ** 3)
    density_kg_m3 = mass_kg / volume_m3
    density_kg_m3 = density_kg_m3.replace([np.inf, -np.inf], np.nan)
    density_g_cc = density_kg_m3 / 1000.0
    result["planet_density_g_cc"] = density_g_cc

    impossible = (density_g_cc > DENSITY_MAX_THRESHOLD_G_CC) | (density_g_cc < DENSITY_MIN_THRESHOLD_G_CC)
    flag = impossible.astype(float)
    flag = flag.fillna(0.0)
    result["impossible_density_flag"] = flag
    return result

def _ensure_lc_paths(manifest: pd.DataFrame) -> pd.DataFrame:
    df = manifest.copy()
    df = _normalise_period_columns(df)
    if "lc_path" not in df.columns:
        df["lc_path"] = pd.NA
    base = CNN_MANIFEST_DIR / "lightcurves"
    df["lc_path"] = df.apply(
        lambda row: row["lc_path"]
        if pd.notna(row.get("lc_path")) and str(row["lc_path"]).strip()
        else str(base / f"{row['candidate_id']}.csv"),
        axis=1,
    )
    return df

def _planet_counts(manifest: pd.DataFrame) -> pd.DataFrame:
    if not {"dataset", "host_star_id"}.issubset(manifest.columns):
        return pd.DataFrame(columns=["dataset", "host_star_id", "planet_count_in_system"])
    counts = (
        manifest
        .dropna(subset=["host_star_id"])
        .groupby(["dataset", "host_star_id"], dropna=False)["candidate_id"]
        .nunique()
        .reset_index()
    )
    counts = counts.rename(columns={"candidate_id": "planet_count_in_system"})
    return counts

def _prepare_dataset(manifest: pd.DataFrame, features: pd.DataFrame, config: DatasetConfig, counts: pd.DataFrame) -> pd.DataFrame:
    merged = manifest.merge(features, on="candidate_id", how="left", suffixes=("", "_feat"))
    if config.folder == "07_architect":
        merged = merged.merge(counts, on=["dataset", "host_star_id"], how="left")
    missing_cols = [c for c in config.numeric_features if c not in merged.columns]
    if missing_cols:
        for col in missing_cols:
            merged[col] = pd.NA
    for col in GLOBAL_EXTRA_COLUMNS:
        if col not in merged.columns:
            merged[col] = pd.NA
    merged = merged[list(dict.fromkeys(config.target_columns))].copy()
    merged = merged.drop_duplicates(subset=["candidate_id"], keep="first")
    dupes = merged.duplicated(subset=["candidate_id"])
    if dupes.any():
        merged = merged[~dupes]
    return merged

def _minmax_scale(df: pd.DataFrame, numeric_cols: Iterable[str], dataset_name: str) -> pd.DataFrame:
    result = df.copy()
    numeric_cols = [c for c in numeric_cols if c in result.columns]
    if not numeric_cols:
        return result
    numeric = result[numeric_cols].apply(pd.to_numeric, errors="coerce")
    medians = numeric.median(skipna=True)
    numeric = numeric.fillna(medians)
    col_min = numeric.min()
    col_max = numeric.max()
    ranges = col_max - col_min
    scaled = (numeric - col_min) / ranges.replace(0, np.nan)
    scaled = scaled.fillna(0.0)
    for col in numeric_cols:
        result[col] = scaled[col]
        SCALE_REGISTRY.setdefault(dataset_name, {})[col] = {
            "min": float(col_min[col]) if col in col_min else 0.0,
            "max": float(col_max[col]) if col in col_max else 1.0,
        }
        MEDIAN_REGISTRY.setdefault(dataset_name, {})[col] = float(medians[col]) if col in medians else 0.0
    return result

def _encode_categoricals(df: pd.DataFrame, categorical_cols: Iterable[str]) -> pd.DataFrame:
    result = df.copy()
    cat_cols = [c for c in categorical_cols if c in result.columns]
    if not cat_cols:
        return result
    encoded_frames = []
    for col in cat_cols:
        series = result[col].astype(str).replace({"nan": "UNKNOWN", "None": "UNKNOWN"})
        dummies = pd.get_dummies(series, prefix=f"cat__{col}", dtype=int)
        encoded_frames.append(dummies)
    if encoded_frames:
        encoded = pd.concat(encoded_frames, axis=1)
        result = pd.concat([result, encoded], axis=1)
    return result

def _write_dataset(folder: Path, df: pd.DataFrame) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    output = df.sort_values("candidate_id")
    csv_text = output.to_csv(index=False)
    (folder / "data.csv").write_text(csv_text, encoding="utf-8")
    legacy = folder / "data_with_id.csv"
    if legacy.exists():
        legacy.unlink()

def main() -> int:
    feature_union = _build_feature_union()
    if feature_union.empty:
        raise RuntimeError("No mission catalogues could be loaded from raw_data.")

    manifest_cols = ["candidate_id", "disposition", "dataset", "host_star_id"]
    manifest = feature_union[[c for c in manifest_cols if c in feature_union.columns]].copy()
    manifest = _ensure_lc_paths(manifest)

    counts = _planet_counts(manifest)
    summary: List[str] = []

    for config in DATASET_CONFIGS:
        folder = DATASETS_DIR / config.folder
        prepared = _prepare_dataset(manifest, feature_union, config, counts)
        numeric_for_scaling = tuple(list(config.numeric_features) + [c for c in GLOBAL_NUMERIC_FEATURES if c in prepared.columns])
        processed = _encode_categoricals(_minmax_scale(prepared, numeric_for_scaling, config.folder), config.categorical_features)
        if processed["candidate_id"].duplicated().any():
            raise RuntimeError(f"Duplicate candidate_id detected in {config.folder}")
        _write_dataset(folder, processed)
        summary.append(f"{config.folder}: {len(processed)} rows, features={len(config.numeric_features)}")

    CNN_MANIFEST_DIR.mkdir(exist_ok=True)
    manifest.to_csv(CNN_MANIFEST_PATH, index=False)

    print("Phase 0 preprocessing complete.")
    for line in summary:
        print(" -", line)
    print(f"10_cnn_manifest/data.csv created: {len(manifest)} rows")

    scale_payload = {
        "scales": SCALE_REGISTRY,
        "medians": MEDIAN_REGISTRY,
    }
    with open(DATASETS_DIR / "scale_params.json", "w", encoding="utf-8") as f:
        json.dump(scale_payload, f, ensure_ascii=False, indent=2)
    print("Scale params yazıldı: datasets/scale_params.json")

    # Create the samples.json file for the API
    _write_samples_json(feature_union)

    return 0

def _write_samples_json(feature_union: pd.DataFrame) -> None:
    """Uses the final feature union to create a samples.json for the API."""
    print("\n--- Örnek veri dosyası oluşturuluyor (samples.json) ---")
    
    # Get all unique numeric features from all expert configs
    all_features = set()
    for config in DATASET_CONFIGS:
        all_features.update(config.numeric_features)
    
    # Define the columns we want to have in our final samples file
    cols_to_keep = list(all_features)
    cols_to_keep.extend(["candidate_id", "disposition"])

    # Filter the feature union to only include columns that exist
    final_cols = [col for col in cols_to_keep if col in feature_union.columns]
    
    # Take 10 random samples from the processed data
    samples_df = feature_union[final_cols].sample(n=10, random_state=42)
    
    # Rename 'disposition' for the frontend
    samples_df.rename(columns={"disposition": "ground_truth"}, inplace=True)
    
    # Handle any NaN/NaT values for clean JSON
    samples_df = samples_df.where(pd.notnull(samples_df), None)

    # Write to JSON
    output_path = DATASETS_DIR / "samples.json"
    samples_df.to_json(output_path, orient="records", indent=2)
    print(f"✅ Örnek veri dosyası kaydedildi: {output_path}")

if __name__ == "__main__":
    raise SystemExit(main())