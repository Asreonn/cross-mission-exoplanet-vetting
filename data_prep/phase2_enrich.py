#!/usr/bin/env python3
"""
Stage 2: enrichment.
Adds derived columns (system multiplicity, colour indices, availability masks) to the merged table.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Paths
PROCESSED_DATA_DIR = Path(__file__).resolve().parents[1] / "processed_data"
INPUT_FILE = PROCESSED_DATA_DIR / "phase1_merged.csv"
OUTPUT_FILE = PROCESSED_DATA_DIR / "phase2_enriched.csv"

print("=" * 80)
print("STAGE 2: ENRICHMENT")
print("=" * 80)

# 1. Load
print("\n[1/4] Loading merged table...")
df = pd.read_csv(INPUT_FILE, low_memory=False)
print(f"  {len(df)} rows, {len(df.columns)} columns loaded")

# 2. Number of candidates per host
print("\n[2/4] Counting candidates per host...")
planet_counts = df['host_star_id'].value_counts().to_dict()
df['num_planets_in_system'] = df['host_star_id'].map(planet_counts)
print("  num_planets_in_system added")
print(f"    - Min: {df['num_planets_in_system'].min()}")
print(f"    - Max: {df['num_planets_in_system'].max()}")
print(f"    - Mean: {df['num_planets_in_system'].mean():.2f}")

# 3. Colour indices
print("\n[3/4] Computing colour indices...")

# g_minus_r
if 'g_magnitude' in df.columns and 'r_magnitude' in df.columns:
    df['g_minus_r'] = df['g_magnitude'] - df['r_magnitude']
    non_null = df['g_minus_r'].notna().sum()
    print(f"  g_minus_r ({non_null} values)")

# j_minus_h
if 'j_magnitude' in df.columns and 'h_magnitude' in df.columns:
    df['j_minus_h'] = df['j_magnitude'] - df['h_magnitude']
    non_null = df['j_minus_h'].notna().sum()
    print(f"  j_minus_h ({non_null} values)")

# h_minus_k
if 'h_magnitude' in df.columns and 'k_magnitude' in df.columns:
    df['h_minus_k'] = df['h_magnitude'] - df['k_magnitude']
    non_null = df['h_minus_k'].notna().sum()
    print(f"  h_minus_k ({non_null} values)")

# 4. Availability masks (_available)
print("\n[4/4] Adding availability masks (_available)...")

availability_columns = {
    'impact_parameter': 'impact_parameter_available',
    'eccentricity': 'eccentricity_available',
    'star_mass': 'star_mass_available',
    'star_metallicity': 'star_metallicity_available',
    'ttv_flag': 'ttv_flag_available',
    'fp_flag_co': 'fp_flag_co_available',
    'fp_flag_ss': 'fp_flag_ss_available',
    'snr': 'snr_available',
    'semi_major_axis': 'semi_major_axis_available',
    'rp_rs_ratio': 'rp_rs_ratio_available',
    'a_rs_ratio': 'a_rs_ratio_available',
    'star_density': 'star_density_available',
}

created_flags = []
for original_col, flag_col in availability_columns.items():
    if original_col in df.columns:
        df[flag_col] = df[original_col].notna().astype(int)
        available_count = df[flag_col].sum()
        available_pct = (available_count / len(df)) * 100
        print(f"  {flag_col:35s} : {available_count:5d} present ({available_pct:5.1f}%)")
        created_flags.append(flag_col)
    else:
        print(f"  WARNING {original_col:35s} : column not found, skipped")

# 5. Save
print(f"\n{'=' * 80}")
print("SAVING...")
print(f"{'=' * 80}")

df.to_csv(OUTPUT_FILE, index=False)

print(f"\nSaved: {OUTPUT_FILE}")
print(f"\n{'=' * 80}")
print("SUMMARY")
print(f"{'=' * 80}")
print(f"Rows: {len(df)}")
print(f"Input columns: {len(df.columns) - len(created_flags) - 4}")  # -4 for color indices and num_planets
print(f"Added columns: {len(created_flags) + 4}")
print(f"Columns: {len(df.columns)}")

print(f"\n{'=' * 80}")
print("ADDED COLUMNS:")
print(f"{'=' * 80}")
print("\nDerived features:")
print("  - num_planets_in_system")
print("  - g_minus_r (renk indeksi)")
print("  - j_minus_h (renk indeksi)")
print("  - h_minus_k (renk indeksi)")

print(f"\nAvailability masks ({len(created_flags)}):")
for flag in created_flags:
    print(f"  - {flag}")

print(f"\n{'=' * 80}")
print("MISSING VALUES PER COLUMN:")
print(f"{'=' * 80}")
for col in sorted(df.columns):
    null_count = df[col].isna().sum()
    null_pct = (null_count / len(df)) * 100
    print(f"  {col:40s} : {null_count:6d} missing ({null_pct:5.1f}%)")

print(f"\n{'=' * 80}")
print("STAGE 2 COMPLETE")
print(f"{'=' * 80}")
