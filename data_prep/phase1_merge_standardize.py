#!/usr/bin/env python3
"""
Stage 1: merge and standardize.
Merges the Kepler, K2 and TESS archive tables into one row-per-candidate schema.
"""

import pandas as pd
import numpy as np
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = REPO_ROOT / "raw_data"
OUTPUT_DIR = REPO_ROOT / "processed_data"

# Output directory
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("STAGE 1: MERGE AND STANDARDIZE")
print("=" * 80)

# 1. Load the archive tables (skip comment lines)
print("\n[1/4] Loading tables...")
kepler_df = pd.read_csv(RAW_DATA_DIR / "kepler.csv", comment="#", low_memory=False)
# k2pandc.csv is the K2 catalog. There used to be a k2.csv fallback here, but
# that file was never K2 data -- it was a mis-extensioned PDF, and the fallback
# would have silently produced a broken merge if k2pandc.csv ever went missing.
k2_path = RAW_DATA_DIR / "k2pandc.csv"
k2_df = pd.read_csv(k2_path, comment="#", low_memory=False)
tess_df = pd.read_csv(RAW_DATA_DIR / "tess.csv", comment="#", low_memory=False)

if "default_flag" in k2_df.columns:
    before_k2 = len(k2_df)
    k2_df = k2_df[k2_df["default_flag"].eq(1)].copy()
    print(f"  K2 default_flag=1 filter: {before_k2} -> {len(k2_df)} rows")

print(f"  Kepler: {len(kepler_df)} rows, {len(kepler_df.columns)} columns")
print(f"  K2: {len(k2_df)} rows, {len(k2_df.columns)} columns")
print(f"  TESS: {len(tess_df)} rows, {len(tess_df.columns)} columns")

# 2. Source mission column
print("\n[2/4] Adding source mission...")
kepler_df["source_mission"] = "Kepler"
k2_df["source_mission"] = "K2"
tess_df["source_mission"] = "TESS"

print("  Building training targets...")
kepler_target_map = {
    "CONFIRMED": 1,
    "FALSE POSITIVE": 0,
}
k2_target_map = {
    "CONFIRMED": 1,
    "FALSE POSITIVE": 0,
    "REFUTED": 0,
}
tess_target_map = {
    "CP": 1,
    "KP": 1,
    "FP": 0,
    "FA": 0,
    "EB": 0,
    "IS": 0,
    "V": 0,
    "O": 0,
}

if "koi_disposition" in kepler_df.columns:
    kepler_df["target"] = kepler_df["koi_disposition"].map(kepler_target_map)
if "disposition" in k2_df.columns:
    k2_df["target"] = k2_df["disposition"].map(k2_target_map)
if "tfopwg_disp" in tess_df.columns:
    tess_df["target"] = tess_df["tfopwg_disp"].map(tess_target_map)

# 3. Column mapping
print("\n[3/4] Standardizing columns...")

# Standard column map
column_mapping = {
    "kepler": {
        "kepid": "host_star_id",
        "koi_period": "period",
        "koi_period_err1": "period_error",
        "koi_duration": "duration",
        "koi_depth": "depth",  # ppm, converted to % below
        "koi_prad": "planet_radius",
        "koi_teq": "equilibrium_temp",
        "koi_insol": "insolation_flux",
        "koi_sma": "semi_major_axis",
        "koi_impact": "impact_parameter",
        "koi_ror": "rp_rs_ratio",
        "koi_dor": "a_rs_ratio",
        "koi_eccen": "eccentricity",
        "koi_steff": "star_temp",
        "koi_slogg": "star_logg",
        "koi_srad": "star_radius",
        "koi_smass": "star_mass",
        "koi_smet": "star_metallicity",
        "koi_srho": "star_density",
        "koi_jmag": "j_magnitude",
        "koi_hmag": "h_magnitude",
        "koi_kmag": "k_magnitude",
        "koi_gmag": "g_magnitude",
        "koi_rmag": "r_magnitude",
        # Kepler-only columns
        "koi_fpflag_co": "fp_flag_co",
        "koi_fpflag_ss": "fp_flag_ss",
        "koi_model_snr": "snr",
        "target": "target",
    },
    "k2": {
        "epic_hostname": "host_star_id",
        "pl_orbper": "period",
        "pl_orbpererr1": "period_error",
        "pl_trandur": "duration",
        "pl_trandep": "depth",  # already in %
        "pl_rade": "planet_radius",
        "pl_eqt": "equilibrium_temp",
        "pl_insol": "insolation_flux",
        "pl_orbsmax": "semi_major_axis",
        "pl_imppar": "impact_parameter",
        "pl_ratror": "rp_rs_ratio",
        "pl_ratdor": "a_rs_ratio",
        "pl_orbeccen": "eccentricity",
        "st_teff": "star_temp",
        "st_logg": "star_logg",
        "st_rad": "star_radius",
        "st_mass": "star_mass",
        "st_met": "star_metallicity",
        "st_dens": "star_density",
        "sy_dist": "distance",
        "sy_jmag": "j_magnitude",
        "sy_hmag": "h_magnitude",
        "sy_kmag": "k_magnitude",
        "sy_gmag": "g_magnitude",
        "sy_rmag": "r_magnitude",
        # K2-only columns
        "ttv_flag": "ttv_flag",
        "target": "target",
    },
    "tess": {
        "tid": "host_star_id",
        "pl_orbper": "period",
        "pl_orbpererr1": "period_error",
        "pl_trandurh": "duration",
        "pl_trandep": "depth",  # ppm, converted to % below
        "pl_rade": "planet_radius",
        "pl_eqt": "equilibrium_temp",
        "pl_insol": "insolation_flux",
        "st_teff": "star_temp",
        "st_logg": "star_logg",
        "st_rad": "star_radius",
        "st_dist": "distance",
        "target": "target",
    },
}


# Standardize each table
def standardize_dataframe(df, mission_name):
    """Rename a table to the standard column names."""
    mapping = column_mapping[mission_name.lower()]

    # Keep mapped columns and rename
    available_columns = {old: new for old, new in mapping.items() if old in df.columns}
    df_std = df[list(available_columns.keys()) + ["source_mission"]].copy()
    df_std.rename(columns=available_columns, inplace=True)

    if mission_name.lower() == "k2" and "host_star_id" in df_std.columns:
        df_std["host_star_id"] = (
            df_std["host_star_id"].astype(str).str.extract(r"(\d+)", expand=False)
        )

    return df_std


kepler_std = standardize_dataframe(kepler_df, "Kepler")
k2_std = standardize_dataframe(k2_df, "K2")
tess_std = standardize_dataframe(tess_df, "TESS")

print(f"  Kepler: {len(kepler_std.columns)} columns")
print(f"  K2: {len(k2_std.columns)} columns")
print(f"  TESS: {len(tess_std.columns)} columns")

# 4. Unit conversions
print("\n[4/4] Converting units...")

# Kepler depth: ppm -> % (divide by 10,000)
if "depth" in kepler_std.columns:
    kepler_std["depth"] = kepler_std["depth"] / 10000.0
    print("  Kepler depth: ppm -> %")

# TESS depth: ppm -> % (divide by 10,000)
if "depth" in tess_std.columns:
    tess_std["depth"] = tess_std["depth"] / 10000.0
    print("  TESS depth: ppm -> %")

# 5. Merge
print("\n[5/5] Merging...")
merged_df = pd.concat([kepler_std, k2_std, tess_std], axis=0, ignore_index=True)

# Discovery method per row (K2 lists radial-velocity and other non-transit discoveries;
# the Kepler and TESS tables are transit candidates by construction).
discovery_method = pd.concat(
    [
        pd.Series("Transit", index=range(len(kepler_std))),
        k2_df["discoverymethod"].fillna("Transit").reset_index(drop=True)
        if "discoverymethod" in k2_df.columns
        else pd.Series("Transit", index=range(len(k2_std))),
        pd.Series("Transit", index=range(len(tess_std))),
    ],
    ignore_index=True,
)

# Every catalog row with a host identifier, adjudicated or not. Host-level (sibling)
# features are computed over this table so that they do not depend on which siblings
# have already been adjudicated.
all_candidates = merged_df.assign(discovery_method=discovery_method.values)
all_candidates = all_candidates.dropna(subset=["host_star_id"]).copy()
labeled_mask = all_candidates["target"].notna() if "target" in all_candidates else None
all_candidates["labeled_row_index"] = -1
if labeled_mask is not None:
    all_candidates.loc[labeled_mask, "labeled_row_index"] = range(int(labeled_mask.sum()))
all_candidates_file = OUTPUT_DIR / "phase1_all_candidates.csv"
all_candidates.to_csv(all_candidates_file, index=False)
print(f"  all catalog rows (adjudicated or not): {len(all_candidates)} -> {all_candidates_file.name}")

if "target" in merged_df.columns:
    rows_before_target_filter = len(merged_df)
    merged_df = merged_df.dropna(subset=["target"]).copy()
    merged_df["target"] = merged_df["target"].astype(int)
    print(
        f"  CANDIDATE/UNKNOWN rows removed: "
        f"{rows_before_target_filter} -> {len(merged_df)}"
    )

rows_before_host_filter = len(merged_df)
merged_df = merged_df.dropna(subset=["host_star_id"]).copy()
if len(merged_df) != rows_before_host_filter:
    print(
        f"  rows without host_star_id removed: "
        f"{rows_before_host_filter} -> {len(merged_df)}"
    )

print(f"\n{'=' * 80}")
print("MERGE COMPLETE")
print(f"{'=' * 80}")
print(f"Rows: {len(merged_df)}")
print(f"Columns: {len(merged_df.columns)}")
print("\nRows per mission:")
print(merged_df["source_mission"].value_counts())

# 6. Save
output_file = OUTPUT_DIR / "phase1_merged.csv"
merged_df.to_csv(output_file, index=False)
print(f"\nSaved: {output_file}")

# 7. Summary
print(f"\n{'=' * 80}")
print("COLUMNS:")
print(f"{'=' * 80}")
print(f"\nColumns: {len(merged_df.columns)}")
print("\nMissing values per column:")
print("-" * 80)
for col in sorted(merged_df.columns):
    null_pct = (merged_df[col].isna().sum() / len(merged_df)) * 100
    null_count = merged_df[col].isna().sum()
    print(f"  {col:30s} : {null_count:6d} missing ({null_pct:5.1f}%)")

print(f"\n{'=' * 80}")
print("STAGE 1 COMPLETE")
print(f"{'=' * 80}")
