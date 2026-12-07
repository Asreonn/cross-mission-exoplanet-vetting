"""Cascade design — case 32.

Two artefacts get guarded here, and they must not be confused with each other:

  cascade_summary.json           ORACLE bound (perfect vetting assumed)
  cascade_measured_summary.json  MEASURED result (real two-stage models)

The oracle file exists to bound the architecture. The temptation is to quote its
0.990 as an achievement, so the tests below assert that it stays labelled as a
bound and that the measured file is the one carrying a real number.

Run:
    python3.12 -m pytest tests/test_cascade.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CASE = REPO_ROOT / "case_studies" / "case_32_tce_level" / "results"
ORACLE = CASE / "cascade_summary.json"
MEASURED = CASE / "cascade_measured_summary.json"
SWEEP = CASE / "cascade_measured.csv"

PIXEL_FEATURE_MARKERS = ("dikco", "dicco", "cap_stat", "hap_stat")


@pytest.fixture(scope="module")
def measured() -> dict:
    if not MEASURED.exists():
        pytest.skip("run case_32 run_cascade_test.py first")
    return json.loads(MEASURED.read_text())


@pytest.fixture(scope="module")
def sweep() -> pd.DataFrame:
    if not SWEEP.exists():
        pytest.skip("run case_32 run_cascade_test.py first")
    return pd.read_csv(SWEEP)


def test_oracle_result_stays_labelled_as_a_bound():
    """The 0.990 figure must never lose its upper-bound flag."""
    if not ORACLE.exists():
        pytest.skip("oracle analysis not run")
    oracle = json.loads(ORACLE.read_text())["cascade_at_10pct"]
    assert oracle["IS_ORACLE_UPPER_BOUND"] is True
    assert "perfect" in oracle["caveat"].lower()


def test_measured_result_is_flagged_as_measured(measured: dict):
    assert measured["is_measured_not_oracle"] is True


def test_measured_is_not_quoted_as_the_oracle_number(measured: dict):
    """Guards the specific confusion: 0.589 measured vs 0.990 oracle."""
    if not ORACLE.exists():
        pytest.skip("oracle analysis not run")
    oracle_value = json.loads(ORACLE.read_text())["cascade_at_10pct"][
        "r99_oracle_ceiling"
    ]
    assert measured["cascade_at_10pct"]["r99"] < oracle_value, (
        "the measured cascade now matches the oracle bound -- verify the oracle "
        "is still assuming perfect vetting rather than the test having leaked"
    )


def test_cost_split_is_genuinely_pixel_based(measured: dict):
    """The cheap/expensive split must track difference imaging, not convenience."""
    expensive = measured["expensive_features"]
    assert expensive, "no expensive features declared"
    for name in expensive:
        assert any(marker in name for marker in PIXEL_FEATURE_MARKERS), (
            f"{name} is in the expensive stage but is not a pixel-derived product"
        )
    assert measured["n_cheap_features"] > measured["n_expensive_features"]


def test_pixel_data_helps_at_high_precision_but_not_in_aggregate(measured: dict):
    """The core finding: expensive data buys the tail, not the ranking."""
    auc_gain = measured["roc_auc_full_coverage"] - measured["roc_auc_cheap_only"]
    r99_gain = measured["r99_full_coverage"] - measured["r99_cheap_only"]
    assert auc_gain < 0.01, (
        f"ROC-AUC gain {auc_gain:.4f} is larger than the claim allows"
    )
    assert r99_gain > 0.05, f"R@P0.99 gain {r99_gain:.4f} does not support the claim"
    assert r99_gain > auc_gain * 5


def test_cascade_recovers_most_of_full_coverage(measured: dict):
    """The design claim: a small pixel budget captures nearly all the benefit."""
    at_ten = measured["cascade_at_10pct"]
    assert at_ten["pct_of_full_recovered"] >= 90.0, (
        f"cascade recovers only {at_ten['pct_of_full_recovered']}% of full coverage -- "
        "the design claim in case 32's README would need rewriting"
    )
    assert at_ten["pixel_saving"] >= 5.0


def test_cascade_never_beats_full_coverage(sweep: pd.DataFrame):
    """Rescoring a subset cannot legitimately exceed rescoring everything."""
    tolerance = 1e-6
    assert (sweep["r99_cascade"] <= sweep["r99_full_coverage"] + tolerance).all(), (
        "a partial-coverage cascade scored above full coverage -- likely a "
        "score-scale artefact rather than a real gain"
    )


def test_cascade_is_monotonic_in_budget(sweep: pd.DataFrame):
    ordered = sweep.sort_values("pixel_coverage")["r99_cascade"].to_numpy()
    assert (ordered[1:] >= ordered[:-1] - 1e-6).all(), (
        "more pixel coverage made the cascade worse -- check the rescoring logic"
    )


def test_full_coverage_still_trails_exominer(measured: dict):
    """Cheaper, not competitive. The cascade does not close the ExoMiner gap."""
    assert measured["r99_full_coverage"] < 0.936, (
        "catalog-only TCE performance now matches ExoMiner -- draft section 5.1 "
        "must be rewritten"
    )
