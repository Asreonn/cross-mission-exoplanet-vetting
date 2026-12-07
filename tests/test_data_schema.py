"""Dataset contract.

Column names, dtypes and grouping keys are the interface between the phases.
When they drift, downstream code usually keeps running and produces subtly
wrong numbers rather than crashing, so they are asserted explicitly here.

Run:
    python3.12 -m pytest tests/test_data_schema.py -v
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE3 = REPO_ROOT / "processed_data" / "phase3_final.csv"
META_OOF = REPO_ROOT / "pipeline_2" / "results" / "meta_dataset_oof.csv"

EXPECTED_ROWS = 10976
MISSIONS = {"Kepler", "K2", "TESS"}

# The 44 modelling features plus the three identity columns.
IDENTITY_COLUMNS = {"host_star_id", "target", "source_mission"}
EXPECTED_FEATURE_COUNT = 44

# Columns whose missingness is informative; each must carry its flag.
AVAILABILITY_BACKED = [
    "impact_parameter",
    "eccentricity",
    "star_mass",
    "star_metallicity",
    "ttv_flag",
    "fp_flag_co",
    "fp_flag_ss",
    "snr",
    "semi_major_axis",
    "rp_rs_ratio",
    "a_rs_ratio",
    "star_density",
]

CORE_MEASUREMENTS = [
    "period",
    "duration",
    "depth",
    "planet_radius",
    "star_temp",
    "star_radius",
]


@pytest.fixture(scope="module")
def phase3() -> pd.DataFrame:
    if not PHASE3.exists():
        pytest.skip(f"missing {PHASE3.relative_to(REPO_ROOT)}")
    return pd.read_csv(PHASE3, low_memory=False)


def test_row_count_is_the_documented_snapshot(phase3: pd.DataFrame):
    assert len(phase3) == EXPECTED_ROWS


def test_feature_count_is_stable(phase3: pd.DataFrame):
    features = [c for c in phase3.columns if c not in IDENTITY_COLUMNS]
    assert len(features) == EXPECTED_FEATURE_COUNT


def test_identity_columns_present(phase3: pd.DataFrame):
    assert IDENTITY_COLUMNS <= set(phase3.columns)


def test_core_measurements_are_numeric(phase3: pd.DataFrame):
    for column in CORE_MEASUREMENTS:
        assert column in phase3.columns, f"{column} is missing"
        assert pd.api.types.is_numeric_dtype(phase3[column]), f"{column} is not numeric"


def test_availability_flags_are_binary_and_complete(phase3: pd.DataFrame):
    for column in AVAILABILITY_BACKED:
        flag = f"{column}_available"
        assert flag in phase3.columns, f"{flag} is missing"
        assert set(phase3[flag].unique()) <= {0, 1}, f"{flag} is not binary"


def test_target_is_binary_and_complete(phase3: pd.DataFrame):
    assert phase3["target"].isna().sum() == 0
    assert set(phase3["target"].unique()) == {0, 1}


def test_host_star_id_is_a_usable_grouping_key(phase3: pd.DataFrame):
    """Grouped CV depends on this: no nulls, and genuinely fewer hosts than rows."""
    assert phase3["host_star_id"].isna().sum() == 0
    n_hosts = phase3["host_star_id"].nunique()
    assert n_hosts < len(phase3), (
        "every row is its own host -- grouping would be a no-op"
    )
    assert n_hosts > len(phase3) * 0.5, "suspiciously few hosts for this dataset"


def test_all_three_missions_present(phase3: pd.DataFrame):
    assert set(phase3["source_mission"].unique()) == MISSIONS


def test_no_missing_values_after_imputation(phase3: pd.DataFrame):
    assert int(phase3.isna().sum().sum()) == 0


def test_meta_dataset_keeps_phase3_identity_columns():
    if not META_OOF.exists():
        pytest.skip("meta dataset not available")
    meta = pd.read_csv(META_OOF, nrows=200)
    assert {"row_index", "host_star_id", "source_mission", "target"} <= set(
        meta.columns
    )
    assert set(meta["source_mission"].unique()) <= MISSIONS
