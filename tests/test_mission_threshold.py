"""Mission-aware threshold negative result — case 29.

The paper states that retuning the threshold per mission does not help and that
the TESS gap is a ranking deficit. Both are falsifiable, so both are asserted
here: if a future change makes mission-aware thresholds win, draft section 5.4
and IDDIALAR_CLAIMS section 10 must be rewritten rather than silently left wrong.

Run:
    python3.12 -m pytest tests/test_mission_threshold.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CASE = REPO_ROOT / "case_studies" / "case_29_mission_aware_threshold" / "results"
METRICS = CASE / "threshold_policy_metrics.csv"
DECOMPOSITION = CASE / "gap_decomposition.csv"
SUMMARY = CASE / "mission_threshold_summary.json"

MISSIONS = {"Kepler", "K2", "TESS"}


@pytest.fixture(scope="module")
def metrics() -> pd.DataFrame:
    if not METRICS.exists():
        pytest.skip("run case_29 run_mission_aware_threshold.py first")
    return pd.read_csv(METRICS)


@pytest.fixture(scope="module")
def decomposition() -> pd.DataFrame:
    if not DECOMPOSITION.exists():
        pytest.skip("run case_29 run_mission_aware_threshold.py first")
    return pd.read_csv(DECOMPOSITION)


@pytest.fixture(scope="module")
def summary() -> dict:
    if not SUMMARY.exists():
        pytest.skip("run case_29 run_mission_aware_threshold.py first")
    return json.loads(SUMMARY.read_text())


def test_both_policies_scored_on_every_scope(metrics: pd.DataFrame):
    for scope in ["ALL", *MISSIONS]:
        policies = set(metrics.loc[metrics["scope"] == scope, "policy"])
        assert policies == {"global", "mission_aware"}, f"{scope} is missing a policy"


def test_full_dataset_is_covered(metrics: pd.DataFrame):
    assert int(metrics.loc[metrics["scope"] == "ALL", "n"].iloc[0]) == 10976


def test_hypothesis_verdict_matches_the_measurement(summary: dict):
    """The recorded verdict must follow from the recorded numbers."""
    tess = summary["delta_f1"]["TESS"]
    expected = bool(tess["significant"] and tess["delta_f1"] > 0)
    assert summary["hypothesis_supported"] == expected


def test_mission_aware_thresholds_do_not_help(summary: dict):
    """The claim in draft 5.4. If this fails, the paper text is now wrong."""
    assert summary["hypothesis_supported"] is False, (
        "mission-aware thresholds now help -- draft section 5.4 and "
        "IDDIALAR_CLAIMS section 10 must be rewritten"
    )
    # The claim is that the effect is indistinguishable from zero, not that the point
    # estimate is negative. On the canonical run it is +0.0004 with a bootstrap interval
    # spanning zero, so testing the sign of the point estimate would be testing noise.
    pooled = summary["delta_f1"]["ALL"]
    low, high = float(pooled["ci_low"]), float(pooled["ci_high"])
    assert low <= 0.0 <= high, (
        f"delta F1 interval [{low:.4f}, {high:.4f}] excludes zero -- mission-aware "
        "thresholding now has a measurable effect and the text must be rewritten"
    )
    assert abs(float(pooled["delta_f1"])) < 0.01


def test_tess_gap_is_ranking_not_threshold(decomposition: pd.DataFrame):
    """Headroom near zero is what makes the 'ranking deficit' claim true."""
    tess = decomposition[decomposition["mission"] == "TESS"].iloc[0]
    kepler = decomposition[decomposition["mission"] == "Kepler"].iloc[0]
    assert tess["roc_auc"] < kepler["roc_auc"], "TESS should rank worse than Kepler"
    assert abs(tess["threshold_headroom"]) < 0.01, (
        f"TESS threshold headroom {tess['threshold_headroom']} is no longer negligible -- "
        "the 'no threshold can fix this' claim would need revisiting"
    )


def test_confidence_intervals_bracket_their_estimates(summary: dict):
    """The stored CI must contain the stored point estimate.

    The significance flag is NOT recomputed here: it is set from unrounded
    bootstrap percentiles, and Kepler's upper bound rounds to -0.0 in the CSV, so
    re-deriving it from 4-decimal values would flip a genuinely-significant
    result to insignificant. Rounding is a display concern, not a finding.
    """
    tolerance = 5e-5  # half a unit in the last recorded decimal place
    for scope, entry in summary["delta_f1"].items():
        assert (
            entry["ci_low"] - tolerance
            <= entry["delta_f1"]
            <= entry["ci_high"] + tolerance
        ), (
            f"{scope}: delta {entry['delta_f1']} outside CI "
            f"[{entry['ci_low']}, {entry['ci_high']}]"
        )


def test_significance_flags_are_not_wildly_inconsistent(summary: dict):
    """A CI that straddles zero by a clear margin must not be flagged significant."""
    for scope, entry in summary["delta_f1"].items():
        if entry["ci_low"] < -1e-4 and entry["ci_high"] > 1e-4:
            assert not entry["significant"], (
                f"{scope}: CI [{entry['ci_low']}, {entry['ci_high']}] straddles zero "
                "but is flagged significant"
            )


def test_grouped_bootstrap_was_used(summary: dict):
    assert "grouped bootstrap by host star" in summary["protocol"]
    assert summary["n_bootstrap"] >= 1000
