#!/usr/bin/env python3
"""
Stage 0: outlier and invalid-value cleaning.
Physically impossible values are set to NaN so that they do not distort later medians.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Paths
PROCESSED_DATA_DIR = Path(__file__).resolve().parents[1] / "processed_data"
INPUT_FILE = PROCESSED_DATA_DIR / "phase2_enriched.csv"
OUTPUT_FILE = PROCESSED_DATA_DIR / "phase2_cleaned.csv"

print("=" * 80)
print("STAGE 0: OUTLIER AND INVALID-VALUE CLEANING")
print("=" * 80)

# Load
print("\n[1/3] Loading data...")
df = pd.read_csv(INPUT_FILE, low_memory=False)
print(f"  {len(df)} rows, {len(df.columns)} columns loaded")

# Physical limits
print("\n[2/3] Flagging physically impossible values...")

outlier_rules = {
    'star_temp': {
        'min': 2000,    # coolest M dwarfs are ~2300 K
        'max': 50000,   # hottest O stars are ~50,000 K
        'unit': 'K'
    },
    'star_radius': {
        'min': 0.08,    # brown-dwarf lower limit
        'max': 1000,    # supergiant upper limit (R_sun)
        'unit': 'R☉'
    },
    'star_mass': {
        'min': 0.08,    # hydrogen-burning limit
        'max': 150,     # theoretical upper limit (M_sun)
        'unit': 'M☉'
    },
    'planet_radius': {
        'min': 0.3,     # smallest known planets (Mercury ~0.38 R_earth)
        'max': 25,      # Jupiter ~11 R_earth; above ~2 R_Jup is unphysical
        'unit': 'R⊕'
    },
    'equilibrium_temp': {
        'min': 50,      # coldest planets
        'max': 5000,    # even lava worlds are ~3000 K
        'unit': 'K'
    },
    'period': {
        'min': 0.1,     # ultra-short-period planets
        'max': 10000,   # ~27 yr, beyond any observing baseline
        'unit': 'd'
    },
    'duration': {
        'min': 0.1,     # minimum transit duration
        'max': 50,      # maximum plausible transit duration (h)
        'unit': 'h'
    },
    'depth': {
        'min': 0.0001,  # Minimum tespit edilebilir derinlik
        'max': 50,      # depths above 50% are unphysical
        'unit': '%'
    },
    'star_logg': {
        'min': 0.0,     # supergiants
        'max': 9.0,     # white-dwarf upper limit
        'unit': 'log(cm/s²)'
    },
    'eccentricity': {
        'min': 0.0,     # circular orbit
        'max': 0.99,    # highly eccentric but bound (1.0 = unbound)
        'unit': '-'
    },
}

cleaned_count = {}
total_cleaned = 0

for col, limits in outlier_rules.items():
    if col in df.columns:
        # keep the original values
        initial_nulls = df[col].isna().sum()

        # values outside [min, max]
        min_violations = (df[col] < limits['min']).sum()
        max_violations = (df[col] > limits['max']).sum()

        if min_violations > 0 or max_violations > 0:
            # set outliers to NaN
            df.loc[df[col] < limits['min'], col] = np.nan
            df.loc[df[col] > limits['max'], col] = np.nan

            # store the cleaned values
            final_nulls = df[col].isna().sum()
            cleaned = final_nulls - initial_nulls
            cleaned_count[col] = cleaned
            total_cleaned += cleaned

            print(f"  {col:25s} : {cleaned:5d} invalid values removed")
            print(f"      Min limit: {limits['min']:>10.2f} {limits['unit']:10s} "
                  f"({min_violations} ihlal)")
            print(f"      Max limit: {limits['max']:>10.2f} {limits['unit']:10s} "
                  f"({max_violations} ihlal)")
        else:
            print(f"  ○ {col:25s} : Sorun tespit edilmedi")

print(f"\n  Total: {total_cleaned} invalid values removed")

# Save
print("\n[3/3] Saving cleaned data...")
df.to_csv(OUTPUT_FILE, index=False)
print(f"  Saved: {OUTPUT_FILE}")

# Summary
print(f"\n{'=' * 80}")
print("CLEANING SUMMARY")
print(f"{'=' * 80}")
print(f"\nColumns cleaned: {len(cleaned_count)}")
print(f"Values removed: {total_cleaned}")
print("\nColumns with the most removals:")
for col, count in sorted(cleaned_count.items(), key=lambda x: x[1], reverse=True)[:5]:
    print(f"  {col:30s} : {count:5d} values")

print(f"\n{'=' * 80}")
print("STAGE 0 COMPLETE")
print("Stage 3 imputation can now run on medians unaffected by invalid values.")
print(f"{'=' * 80}")
