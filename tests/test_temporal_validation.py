"""Prospective temporal validation — case 31.

This is the project's only non-cross-validated performance claim, so it carries
the most weight and needs the tightest guards. Two things must never silently
break: the forward test set must stay disjoint from training, and the CV-vs-forward
comparison must stay reported whichever way it comes out. (It has flipped once:
against the light-curve-assisted Full-A10 run CV looked optimistic; against the
catalog-only Catalog-A8 headline the two agree, because the forward model is itself
catalog-only. See runs/README.md and case_34.)

Run:
    python3.12 -m pytest tests/test_temporal_validation.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CASE = REPO_ROOT / "case_studies" / "case_31_temporal_validation" / "results"
CASES = CASE / "temporal_validation_cases.csv"
SUMMARY = CASE / "temporal_validation_summary.json"
PHASE3 = REPO_ROOT / "processed_data" / "phase3_final.csv"


@pytest.fixture(scope="module")
def cases() -> pd.DataFrame:
    if not CASES.exists():
        pytest.skip("run case_31 run_temporal_validation.py first")
    return pd.read_csv(CASES)


@pytest.fixture(scope="module")
def summary() -> dict:
    if not SUMMARY.exists():
        pytest.skip("run case_31 run_temporal_validation.py first")
    return json.loads(SUMMARY.read_text())


def test_forward_set_is_disjoint_from_training(cases: pd.DataFrame):
    """The whole claim collapses if these objects were in the training set."""
    if not PHASE3.exists():
        pytest.skip("phase3 not available")
    training = pd.read_csv(PHASE3, usecols=["host_star_id", "period", "source_mission"])
    training = training[training["source_mission"] == "TESS"]
    merged = cases.merge(
        training, left_on="nasa_id", right_on="host_star_id", how="inner"
    )
    if merged.empty:
        return
    same_object = (merged["period_x"] - merged["period_y"]).abs() <= 0.01 * merged[
        "period_y"
    ].abs()
    assert not same_object.any(), (
        f"{int(same_object.sum())} forward-test objects match a training object on "
        "host+period -- this is not a prospective test"
    )


def test_outcomes_are_binary_and_balanced_enough(cases: pd.DataFrame):
    assert set(cases["outcome"].unique()) <= {0, 1}
    assert cases["outcome"].sum() >= 10, "too few positives for a meaningful estimate"
    assert (cases["outcome"] == 0).sum() >= 10, "too few negatives"


def test_scores_are_probabilities(cases: pd.DataFrame):
    assert cases["planet_score"].between(0.0, 1.0).all()


def test_forward_performance_beats_chance(summary: dict):
    low, _ = summary["roc_auc_ci"]
    assert low > 0.5, (
        f"forward ROC-AUC CI lower bound {low} does not clear chance -- "
        "the prospective claim in draft section 5.4 would be unsupported"
    )


def test_confidence_interval_brackets_the_estimate(summary: dict):
    low, high = summary["roc_auc_ci"]
    assert low <= summary["roc_auc"] <= high


def test_top_of_the_triage_list_beats_the_base_rate(summary: dict):
    """The headline sentence rests on precision@k exceeding the base rate."""
    assert summary["precision_at_top_20"] > summary["base_rate"]
    assert summary["lift_at_top_20"] > 1.0


def test_planets_scored_higher_than_false_positives(summary: dict):
    assert (
        summary["mean_score_became_planet"]
        > summary["mean_score_became_false_positive"]
    )


def test_cv_versus_forward_gap_is_recorded(summary: dict):
    """The CV-versus-forward comparison is computed and its verdict follows from its numbers.

    It does not assert that CV overstates forward performance.
    """
    comparison = summary["cv_comparison"]
    assert {"cv_tess_roc_auc", "forward_roc_auc", "cv_inside_forward_ci"} <= set(
        comparison
    )
    low, high = summary["roc_auc_ci"]
    expected_inside = low <= comparison["cv_tess_roc_auc"] <= high
    assert comparison["cv_inside_forward_ci"] == expected_inside
    if not expected_inside and comparison["cv_tess_roc_auc"] > high:
        assert "overstates" in comparison["interpretation"]


def test_selection_effect_caveat_is_present(summary: dict):
    """A prospective claim without this caveat would be misleading."""
    assert "caveat" in summary
    assert "not a random sample" in summary["caveat"]


def test_recall_is_not_quoted_as_completeness(summary: dict):
    """The 0.9 threshold is precision-oriented; recall is expected to be modest."""
    assert summary["recall"] < summary["precision"], (
        "if recall now exceeds precision at this threshold, the trade-off "
        "at this threshold has changed"
    )
