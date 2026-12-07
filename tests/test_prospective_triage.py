"""Prospective triage contract — case 27.

Guards the two claims the triage output makes: that the candidate pool is the
unresolved part of the catalog (never the training set), and that the training
labels are not stale. Counts are allowed to move with the live catalog; the
invariants are not.

Run:
    python3.12 -m pytest tests/test_prospective_triage.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CASE = REPO_ROOT / "case_studies" / "case_27_prospective_triage" / "results"
TRIAGE = CASE / "prospective_candidate_triage.csv"
SUMMARY = CASE / "prospective_summary.json"
STALENESS = CASE / "label_staleness_check.csv"
PHASE3 = REPO_ROOT / "processed_data" / "phase3_final.csv"

EXPECTED_COLUMNS = [
    "rank",
    "source_mission",
    "candidate_name",
    "nasa_id",
    "disposition",
    "planet_score",
    "period_days",
    "planet_radius_re",
    "snr",
    "in_training_snapshot",
    "snapshot_date",
]
OPEN_DISPOSITIONS = {"CANDIDATE", "PC"}


@pytest.fixture(scope="module")
def triage() -> pd.DataFrame:
    if not TRIAGE.exists():
        pytest.skip("run case_27 run_prospective_triage.py first")
    return pd.read_csv(TRIAGE)


@pytest.fixture(scope="module")
def summary() -> dict:
    if not SUMMARY.exists():
        pytest.skip("run case_27 run_prospective_triage.py first")
    return json.loads(SUMMARY.read_text())


def test_schema_is_the_documented_one(triage: pd.DataFrame):
    assert list(triage.columns) == EXPECTED_COLUMNS


def test_every_scored_object_is_actually_unresolved(triage: pd.DataFrame):
    """A resolved object here would mean the training set leaked into the pool."""
    assert set(triage["disposition"].unique()) <= OPEN_DISPOSITIONS


def test_scores_are_probabilities_and_ranked(triage: pd.DataFrame):
    scores = triage["planet_score"]
    assert scores.between(0.0, 1.0).all()
    assert scores.is_monotonic_decreasing, "rows are not sorted by score"
    assert triage["rank"].tolist() == list(range(1, len(triage) + 1))


def test_training_overlap_is_flagged_and_negligible(triage: pd.DataFrame):
    """A few candidates legitimately overlap the training snapshot.

    Two causes, both real: TFOPWG reverts the occasional TESS object from a
    resolved disposition back to PC, and Kepler can list two KOIs on one star at
    nearly the same period. Those rows are not blind predictions, so they must
    be flagged -- and they must stay a rounding error, not a population.
    """
    assert "in_training_snapshot" in triage.columns
    overlap = int(triage["in_training_snapshot"].sum())
    assert overlap < 0.01 * len(triage), (
        f"{overlap} of {len(triage)} candidates were seen during training -- "
        "that is no longer a prospective evaluation"
    )


def test_overlap_flag_agrees_with_a_fresh_match(triage: pd.DataFrame):
    """Recompute the flag from phase3 instead of trusting the stored column."""
    if not PHASE3.exists():
        pytest.skip("phase3 not available")
    training = pd.read_csv(PHASE3, usecols=["host_star_id", "period"])
    candidates = triage.assign(
        host_star_id=pd.to_numeric(triage["nasa_id"], errors="coerce")
    ).dropna(subset=["host_star_id"])
    merged = candidates.merge(training, on="host_star_id", how="inner")
    same_object = (merged["period_days"] - merged["period"]).abs() <= 0.01 * merged[
        "period"
    ].abs()
    recomputed = set(merged.loc[same_object, "rank"])
    stored = set(triage.loc[triage["in_training_snapshot"], "rank"])
    assert recomputed == stored, (
        f"overlap flag disagrees with a fresh match: "
        f"stored-only {sorted(stored - recomputed)}, fresh-only {sorted(recomputed - stored)}"
    )


def test_all_three_missions_represented(triage: pd.DataFrame):
    assert set(triage["source_mission"].unique()) == {"Kepler", "K2", "TESS"}


def test_deployable_model_auc_is_honest(summary: dict):
    """Catalog-only, so below the full system's 0.9934 -- and far from perfect."""
    auc = summary["deployable_oof_roc_auc"]
    assert 0.97 < auc < 0.9990, f"deployable OOF ROC-AUC {auc} is implausible"


def test_feature_count_matches_training_transform(summary: dict):
    assert summary["n_features"] == 106


def test_training_labels_are_not_stale():
    """The plan's precondition: zero conflicts against the live catalog."""
    if not STALENESS.exists():
        pytest.skip("staleness check has not been run")
    staleness = pd.read_csv(STALENESS)
    assert set(staleness["mission"]) == {"Kepler", "K2", "TESS"}
    conflicts = int(staleness["label_conflicts"].sum())
    assert conflicts == 0, (
        f"{conflicts} training labels disagree with the live catalog -- "
        "re-check the period matching before claiming the labels are stale"
    )
    assert (staleness["matched_rows"] > 0).all()
