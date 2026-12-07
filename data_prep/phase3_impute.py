#!/usr/bin/env python3
"""
Stage 3: table-level imputation.
Writes phase3_final.csv, a fully imputed copy of the cleaned table kept for the lineage check;
the models read phase2_enriched.csv and handle gaps inside each training partition.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Paths
PROCESSED_DATA_DIR = Path(__file__).resolve().parents[1] / "processed_data"
INPUT_FILE = PROCESSED_DATA_DIR / "phase2_cleaned.csv"  # outlier-cleaned table
OUTPUT_FILE = PROCESSED_DATA_DIR / "phase3_final.csv"

print("=" * 80)
print("STAGE 3: TABLE-LEVEL IMPUTATION")
print("=" * 80)

# 1. Load
print("\n[1/4] Loading cleaned table...")
df = pd.read_csv(INPUT_FILE, low_memory=False)
initial_null_count = df.isna().sum().sum()
print(f"  {len(df)} rows, {len(df.columns)} columns loaded")
print(f"  Missing values: {initial_null_count:,}")

# 2. Strategy 1: mission-specific fields with an availability mask are filled with 0
print("\n[2/4] Strategy 1: mission-specific fields -> 0...")
print("  (these columns carry an _available mask)")

# fill the measured column with 0 where its _available mask exists
task_specific_columns = [
    'impact_parameter',
    'eccentricity',
    'star_mass',
    'star_metallicity',
    'ttv_flag',
    'fp_flag_co',
    'fp_flag_ss',
    'snr',
    'semi_major_axis',
    'rp_rs_ratio',
    'a_rs_ratio',
    'star_density',
]

filled_count_strategy1 = 0
for col in task_specific_columns:
    if col in df.columns:
        null_before = df[col].isna().sum()
        if null_before > 0:
            df[col].fillna(0, inplace=True)
            filled_count_strategy1 += null_before
            print(f"  {col:30s} : {null_before:6d} values -> 0")

print(f"\n  Strategy 1 total: {filled_count_strategy1:,} values")

# 3. Strategy 2: median for fields every mission publishes
print("\n[3/4] Strategy 2: shared fields -> median...")

# columns filled with the median
median_fill_columns = [
    'period',
    'period_error',
    'duration',
    'depth',
    'planet_radius',
    'equilibrium_temp',
    'insolation_flux',
    'star_temp',
    'star_logg',
    'star_radius',
    'distance',
    # magnitudes
    'j_magnitude',
    'h_magnitude',
    'k_magnitude',
    'g_magnitude',
    'r_magnitude',
    # Renk indeksleri
    'g_minus_r',
    'j_minus_h',
    'h_minus_k',
]

filled_count_strategy2 = 0
median_values = {}
for col in median_fill_columns:
    if col in df.columns:
        null_before = df[col].isna().sum()
        if null_before > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            filled_count_strategy2 += null_before
            median_values[col] = median_val
            print(f"  {col:30s} : {null_before:6d} values -> median ({median_val:.4f})")

print(f"\n  Strategy 2 total: {filled_count_strategy2:,} values")

# 4. Remaining gaps
print("\n[4/4] Checking remaining gaps...")

remaining_nulls = df.isna().sum()
columns_with_nulls = remaining_nulls[remaining_nulls > 0]

if len(columns_with_nulls) > 0:
    print(f"\n  {len(columns_with_nulls)} columns still have missing values:")
    for col, count in columns_with_nulls.items():
        print(f"    - {col:30s} : {count:6d} missing")

    print("\n  Filling them by type...")

    for col in columns_with_nulls.index:
        dtype = df[col].dtype
        null_count = df[col].isna().sum()

        if dtype in ['float64', 'int64']:
            # numeric: median
            median_val = df[col].median()
            if pd.isna(median_val):
                # all-NaN column: 0
                median_val = 0
            df[col].fillna(median_val, inplace=True)
            print(f"      {col:30s} : median {median_val:.4f}")
        else:
            # categorical: mode, else 'unknown'
            mode_val = df[col].mode()
            if len(mode_val) > 0:
                df[col].fillna(mode_val[0], inplace=True)
                print(f"      {col:30s} : mode '{mode_val[0]}'")
            else:
                df[col].fillna('unknown', inplace=True)
                print(f"      {col:30s} : 'unknown'")
else:
    print("  all gaps filled")

# 5. Final check
final_null_count = df.isna().sum().sum()
print(f"\n{'=' * 80}")
print("CHECK AND SAVE")
print(f"{'=' * 80}")
print("\nMissing values:")
print(f"  - before:      {initial_null_count:,}")
print(f"  - strategy 1:  {filled_count_strategy1:,} filled")
print(f"  - strategy 2:  {filled_count_strategy2:,} filled")
print(f"  - after:       {final_null_count:,}")

if final_null_count == 0:
    print("\n  OK: no missing values remain")
else:
    print(f"\n  WARNING: {final_null_count} missing values remain")

# 6. Save
df.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved: {OUTPUT_FILE}")

# 7. Summary
print(f"\n{'=' * 80}")
print("SUMMARY")
print(f"{'=' * 80}")
print(f"\nGenel Bilgiler:")
print(f"  - rows: {len(df):,}")
print(f"  - columns: {len(df.columns)}")
print(f"  - cells: {len(df) * len(df.columns):,}")
print(f"  - missing cells: {final_null_count}")
print(f"  - filled fraction: {((len(df) * len(df.columns) - final_null_count) / (len(df) * len(df.columns)) * 100):.2f}%")

print("\nRows per mission:")
print(df['source_mission'].value_counts().to_string())

print("\nNumeric column statistics (first 10):")
numeric_cols = df.select_dtypes(include=[np.number]).columns[:10]
print(df[numeric_cols].describe().to_string())

print(f"\n{'=' * 80}")
print("STAGE 3 COMPLETE")
print(f"{'=' * 80}")
print("\nDone.")
print(f"   File: {OUTPUT_FILE}")
