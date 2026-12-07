"""Smoke tests for the pipeline contracts, without retraining.

  - phase3_final.csv is imputed                    -> test_phase3_is_imputed
  - phase3 is not a copy of phase2_cleaned          -> test_phase3_is_not_a_copy_of_phase2
  - metric rows cover the full dataset              -> test_meta_metrics_row_count_matches_dataset
  - no host on both sides of the held-out split     -> test_holdout_has_no_group_leakage
  - pipeline modules import cleanly                 -> test_pipeline_scripts_import

    python3.12 -m pytest tests/ -v

The tests write nothing; the ML path is exercised on a small in-memory subsample.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "pipeline_2" / "scripts"))

PHASE2 = REPO_ROOT / "processed_data" / "phase2_cleaned.csv"
PHASE3 = REPO_ROOT / "processed_data" / "phase3_final.csv"
META_METRICS = REPO_ROOT / "pipeline_2" / "results" / "meta_model_metrics.csv"
META_OOF = REPO_ROOT / "pipeline_2" / "results" / "meta_dataset_oof.csv"
HOLDOUT = REPO_ROOT / "pipeline_2" / "results" / "holdout_split.csv"

EXPECTED_ROWS = 10976
EXPECTED_FEATURES = 44


@pytest.fixture(scope="module")
def phase3() -> pd.DataFrame:
    if not PHASE3.exists():
        pytest.skip(f"missing {PHASE3}")
    return pd.read_csv(PHASE3, low_memory=False)


# --------------------------------------------------------------------------- config


def test_config_constants_are_sane():
    from config import N_FOLDS, N_REPEATS, RANDOM_STATE, REPEAT_SEEDS

    assert RANDOM_STATE == 42
    assert N_FOLDS >= 2
    assert len(REPEAT_SEEDS) == N_REPEATS, "REPEAT_SEEDS and N_REPEATS disagree"
    assert len(set(REPEAT_SEEDS)) == len(REPEAT_SEEDS), "REPEAT_SEEDS has duplicates"


def test_config_paths_are_relative_and_exist():
    from config import PROCESSED_DATA_PATH, REPO_ROOT as CFG_ROOT

    assert CFG_ROOT == REPO_ROOT
    assert PROCESSED_DATA_PATH.exists()
    # No absolute path may be embedded.
    assert "/home/" not in str(PROCESSED_DATA_PATH.relative_to(REPO_ROOT))


# ----------------------------------------------------------------------- data lineage


def test_phase3_shape(phase3: pd.DataFrame):
    assert len(phase3) == EXPECTED_ROWS
    features = [
        c
        for c in phase3.columns
        if c not in ("target", "host_star_id", "source_mission")
    ]
    assert len(features) == EXPECTED_FEATURES


def test_phase3_is_imputed(phase3: pd.DataFrame):
    """phase3_impute.py leaves no NaN."""
    n = int(phase3.isna().sum().sum())
    assert n == 0, (
        f"phase3_final.csv has {n:,} NaN; imputation was not applied"
    )


def test_phase3_is_not_a_copy_of_phase2():
    """An identical phase3 and phase2_cleaned would mean stage 3 never ran."""
    if not PHASE2.exists():
        pytest.skip("phase2_cleaned.csv not present")
    import hashlib

    def sha(p: Path) -> str:
        h = hashlib.sha256()
        h.update(p.read_bytes())
        return h.hexdigest()

    assert sha(PHASE2) != sha(PHASE3), (
        "phase3_final.csv is a byte-for-byte copy of phase2_cleaned.csv"
    )


def test_no_missing_target(phase3: pd.DataFrame):
    assert phase3["target"].isna().sum() == 0
    assert set(phase3["target"].unique()) <= {0, 1}


def test_missions_present(phase3: pd.DataFrame):
    assert set(phase3["source_mission"].unique()) == {"Kepler", "K2", "TESS"}


# ------------------------------------------------------------------------- metrics


def test_meta_metrics_row_count_matches_dataset():
    """Every reported metric is computed on the full dataset."""
    if not (META_METRICS.exists() and META_OOF.exists()):
        pytest.skip("meta results not present")
    m = pd.read_csv(META_METRICS)
    n_data = len(pd.read_csv(META_OOF, usecols=["target"]))
    if not {"tn", "fp", "fn", "tp"} <= set(m.columns):
        pytest.skip("confusion columns not present")
    totals = m[["tn", "fp", "fn", "tp"]].sum(axis=1).unique()
    assert len(totals) == 1, f"metric rows were computed on different n: {totals}"
    assert int(totals[0]) == n_data, f"metrics n={totals[0]} but data n={n_data}"


def test_meta_metrics_in_plausible_range():
    if not META_METRICS.exists():
        pytest.skip("meta results not present")
    m = pd.read_csv(META_METRICS)
    for col in ("roc_auc", "f1", "precision", "recall"):
        if col not in m:
            continue
        vals = m[col].dropna()
        assert ((vals >= 0.0) & (vals <= 1.0)).all(), f"{col} outside [0, 1]"
        # ~0.5 would mean a broken pipeline here; 1.0 would mean leakage.
        if col == "roc_auc":
            assert vals.max() < 1.0, "ROC-AUC = 1.000 suggests leakage"
            assert vals.max() > 0.80, (
                "best ROC-AUC lower than expected; the pipeline may be broken"
            )


# --------------------------------------------------------------------------- held-out


def test_holdout_has_no_group_leakage():
    """No host appears in both dev and test."""
    if not HOLDOUT.exists():
        pytest.skip("holdout_split.csv not present; run make_holdout_split.py")
    s = pd.read_csv(HOLDOUT)
    dev = set(s.loc[s["split"] == "dev", "host_star_id"])
    test = set(s.loc[s["split"] == "test", "host_star_id"])
    assert not (dev & test), f"{len(dev & test)} host_star_id in both dev and test"


def test_holdout_preserves_mission_balance():
    if not HOLDOUT.exists():
        pytest.skip("holdout_split.csv not present")
    s = pd.read_csv(HOLDOUT)
    test = s[s["split"] == "test"]
    assert len(test) > 0
    for mission in s["source_mission"].unique():
        overall = (s["source_mission"] == mission).mean()
        in_test = (test["source_mission"] == mission).mean()
        assert abs(overall - in_test) < 0.03, (
            f"{mission}: genel {overall:.3f} vs test {in_test:.3f}"
        )


# ----------------------------------------------------------------- module imports


@pytest.mark.parametrize(
    "script",
    [
        "config.py",
        "train_oof_agents.py",
        "build_meta_dataset.py",
        "train_meta_model.py",
        "train_agent10_centroid_model.py",
        "make_holdout_split.py",
    ],
)
def test_pipeline_scripts_import(script: str):
    """Execute the module import; py_compile alone misses import-time NameErrors."""
    path = REPO_ROOT / "pipeline_2" / "scripts" / script
    if not path.exists():
        pytest.skip(f"{script} not present")
    spec = importlib.util.spec_from_file_location(f"_smoke_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # raises on failure


# ------------------------------------------------------------------------- ML yolu


def test_model_can_learn_on_subsample(phase3: pd.DataFrame):
    """The ML path runs on a small subsample and beats chance; nothing is written."""
    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupShuffleSplit

    from config import RANDOM_STATE

    sample = phase3.sample(n=min(2000, len(phase3)), random_state=RANDOM_STATE)
    features = [
        c
        for c in sample.columns
        if c not in ("target", "host_star_id", "source_mission")
    ]
    X, y = sample[features], sample["target"].to_numpy()
    groups = sample["host_star_id"].astype(str)

    tr, te = next(
        GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=RANDOM_STATE).split(
            X, y, groups
        )
    )
    model = LGBMClassifier(
        n_estimators=60, random_state=RANDOM_STATE, n_jobs=2, verbose=-1
    )
    model.fit(X.iloc[tr], y[tr])
    auc = roc_auc_score(y[te], model.predict_proba(X.iloc[te])[:, 1])

    assert auc > 0.75, f"subsample AUC {auc:.3f}; the ML path may be broken"
    assert not np.isnan(auc)
