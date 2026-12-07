import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "harness"))
from harness import META_OOF, RAW_CATALOG  # noqa: E402

print("META_OOF:", META_OOF)
print("RAW_CATALOG:", RAW_CATALOG)

meta = pd.read_csv(META_OOF)
print("meta shape:", meta.shape)
print("meta columns:")
for c in meta.columns:
    print("  ", c)

raw = pd.read_csv(RAW_CATALOG)
print("\nraw shape:", raw.shape)
print("raw columns:")
for c in raw.columns:
    print("  ", c)

# missingness of the raw catalog columns present in meta
from harness import assert_features_allowed
schema_cols = [c for c in meta.columns if c not in ("row_index", "host_star_id", "source_mission", "target")]
print("\nN meta features:", len(schema_cols))

# packages
for mod in ("shap", "lightgbm", "catboost", "xgboost", "sklearn"):
    try:
        m = __import__(mod)
        print(f"pkg {mod}: {getattr(m, '__version__', '?')}")
    except Exception as e:
        print(f"pkg {mod}: MISSING ({e})")

print("\nmeta dtypes/nan fraction for raw catalog cols:")
for c in ["period", "period_error", "duration", "depth", "planet_radius", "equilibrium_temp",
          "insolation_flux", "semi_major_axis", "impact_parameter", "rp_rs_ratio", "a_rs_ratio",
          "eccentricity", "star_temp", "star_logg", "star_radius", "star_mass",
          "star_metallicity", "star_density", "j_magnitude", "h_magnitude", "k_magnitude",
          "g_magnitude", "r_magnitude", "snr", "distance", "ttv_flag",
          "num_planets_in_system", "g_minus_r", "j_minus_h", "h_minus_k"]:
    if c in meta.columns:
        print(f"  {c:28s} dtype={str(meta[c].dtype):10s} nan={meta[c].isna().mean():.3f} "
              f"min={meta[c].min():.4g} max={meta[c].max():.4g}")

print("\nmission counts:", meta["source_mission"].value_counts().to_dict())
print("target rate:", meta["target"].mean())
print("hosts:", meta["host_star_id"].nunique())
