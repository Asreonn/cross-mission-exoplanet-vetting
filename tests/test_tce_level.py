"""TCE-level comparison — case 32.

This is the only genuinely like-for-like comparison against ExoMiner in the
project, and it is the one that stops a tempting overclaim. The guards here
exist because the pressure runs toward asserting parity: the KOI-level number
looks close, and it is easy to quote that instead.

Run:
    python3.12 -m pytest tests/test_tce_level.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CASE = REPO_ROOT / "case_studies" / "case_32_tce_level" / "results"
SUMMARY = CASE / "tce_level_summary.json"
PREDICTIONS = CASE / "tce_oof_predictions.csv"
LABELED = CASE / "raw" / "dr25_tce_labeled.csv"

EXOMINER_R99 = 0.936


@pytest.fixture(scope="module")
def summary() -> dict:
    if not SUMMARY.exists():
        pytest.skip("run case_32 run_tce_level.py first")
    return json.loads(SUMMARY.read_text())


@pytest.fixture(scope="module")
def predictions() -> pd.DataFrame:
    if not PREDICTIONS.exists():
        pytest.skip("run case_32 run_tce_level.py first")
    return pd.read_csv(PREDICTIONS)


def test_dataset_is_tce_level_not_koi_level(summary: dict):
    """The whole point: many more objects, far lower positive rate than KOIs."""
    assert summary["n"] > 25000, "this looks like a KOI-level set, not TCE-level"
    assert summary["positive_rate"] < 0.15, (
        f"positive rate {summary['positive_rate']} is KOI-like; the TCE task is "
        "roughly 8% positive"
    )


def test_label_classes_follow_the_standard_construction():
    if not LABELED.exists():
        pytest.skip("labelled TCE file not present")
    labels = pd.read_csv(LABELED, usecols=["label_class", "target"], low_memory=False)
    assert set(labels["label_class"].unique()) == {"PC", "AFP", "NTP"}
    # PC is the only positive class.
    assert (labels.loc[labels["label_class"] == "PC", "target"] == 1).all()
    assert (labels.loc[labels["label_class"] != "PC", "target"] == 0).all()


def test_grouping_used_more_stars_than_koi_pipeline(summary: dict):
    assert summary["n_stars"] > 10000


def test_scores_are_probabilities(predictions: pd.DataFrame):
    assert predictions["score"].between(0.0, 1.0).all()
    assert len(predictions) == len(predictions.dropna(subset=["score"]))


def test_we_do_not_claim_parity_with_exominer(summary: dict):
    """The guard against the overclaim this case was built to settle.

    Not "we must lose forever" -- if the method genuinely improves, the flags
    should flip together and the paper text must be rewritten to match. What is
    forbidden is claiming parity while the interval says otherwise.
    """
    low, high = summary["r99_ci"]
    assert summary["beats_exominer"] == (low > EXOMINER_R99)
    assert summary["ci_overlaps_exominer"] == (low <= EXOMINER_R99 <= high)
    if not summary["ci_overlaps_exominer"] and high < EXOMINER_R99:
        assert summary["recall_at_p99"] < EXOMINER_R99, (
            "verdict says we are below ExoMiner but the point estimate is above it"
        )


def test_confidence_interval_brackets_the_estimate(summary: dict):
    low, high = summary["r99_ci"]
    assert low <= summary["recall_at_p99"] <= high


def test_the_headline_gap_is_recorded(summary: dict):
    """The publishable measurement: what light curves buy at P=0.99."""
    gap = EXOMINER_R99 - summary["recall_at_p99"]
    assert gap > 0, "if this flips, draft section 5.1 must be rewritten"
    assert 0.15 < gap < 0.45, f"gap of {gap:.3f} is outside the reported range"


def test_aggregate_discrimination_stays_strong(summary: dict):
    """ROC-AUC near 0.998 is what makes the 'only the tail fails' claim true."""
    assert summary["roc_auc"] > 0.97, (
        "the claim that catalog features separate the classes well in aggregate "
        "no longer holds"
    )
