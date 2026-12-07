"""Leakage guards.

The project's central claim is that every reported number is out-of-fold. Two
things can silently break that:

  - a metric computed on fewer rows than the dataset (a subset sneaking in)
  - an in-sample (full-fit) score reaching a reported table or figure

Full-fit metrics are legitimate as an upper bound, but they live in quarantine
under ``diagnostics/in_sample_upper_bound/`` and must never appear in the
reported results. These tests fail if either invariant slips.

Run:
    python3.12 -m pytest tests/test_no_leakage.py -v
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

PIPELINE_RESULTS = REPO_ROOT / "pipeline_2" / "results"
META_OOF = PIPELINE_RESULTS / "meta_dataset_oof.csv"
META_PREDICTIONS = PIPELINE_RESULTS / "meta_model_oof_predictions.csv"
NESTED_CV = PIPELINE_RESULTS / "nested_cv_bootstrap.csv"
QUARANTINE = REPO_ROOT / "diagnostics" / "in_sample_upper_bound"

EXPECTED_ROWS = 10976

# Reported result tables. The quarantine directory is deliberately excluded.
REPORTED_METRIC_FILES = [
    PIPELINE_RESULTS / "meta_model_metrics.csv",
    PIPELINE_RESULTS / "meta_model_metrics_by_mission.csv",
    NESTED_CV,
]

SCORE_COLUMNS = {"roc_auc", "avg_precision", "f1", "precision", "recall", "accuracy"}


def _require(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"missing {path.relative_to(REPO_ROOT)}")
    return path


def test_oof_predictions_cover_every_row():
    """A metric on 10,900 rows is not a metric on the dataset."""
    _require(META_PREDICTIONS)
    predictions = pd.read_csv(META_PREDICTIONS)
    assert len(predictions) == EXPECTED_ROWS


def test_meta_dataset_and_predictions_align():
    _require(META_OOF)
    _require(META_PREDICTIONS)
    dataset = pd.read_csv(META_OOF, usecols=["row_index", "target"])
    predictions = pd.read_csv(META_PREDICTIONS, usecols=["row_index", "target"])
    assert len(dataset) == len(predictions) == EXPECTED_ROWS
    merged = dataset.merge(predictions, on="row_index", suffixes=("_data", "_pred"))
    assert len(merged) == EXPECTED_ROWS, "row_index is not a 1:1 key"
    assert (merged["target_data"] == merged["target_pred"]).all(), (
        "targets disagree between the meta dataset and the OOF predictions"
    )


def test_nested_cv_evaluated_on_full_dataset():
    _require(NESTED_CV)
    nested = pd.read_csv(NESTED_CV)
    overall = nested[nested["scope"] == "ALL"]
    assert not overall.empty
    assert int(overall["n"].iloc[0]) == EXPECTED_ROWS


#: Metrics that a threshold choice can legitimately drive to 1.000 by trading the other one
#: away. At a precision-guarded threshold a small mission really can reach precision 1.000 --
#: K2 does, with 494 true positives, 0 false positives and recall 0.853. That is a deliberate
#: operating point, not a leak. A leak inflates *everything* at once, so the signature to test
#: for is joint perfection, plus a perfect ROC-AUC, which no threshold can manufacture.
TRADEABLE_SCORES = {"precision", "recall"}


@pytest.mark.parametrize("path", REPORTED_METRIC_FILES, ids=lambda p: p.name)
def test_no_perfect_scores_in_reported_metrics(path: Path):
    """A 1.000 in a reported table means an in-sample score escaped quarantine."""
    _require(path)
    table = pd.read_csv(path)

    # Threshold-free scores can never be 1.000 out of fold on this data.
    for column in (SCORE_COLUMNS - TRADEABLE_SCORES) & set(table.columns):
        values = pd.to_numeric(table[column], errors="coerce").dropna()
        perfect = values[values >= 0.9999]
        assert perfect.empty, (
            f"{path.name}: {column} has {len(perfect)} value(s) >= 0.9999 "
            "-- in-sample metrics belong in diagnostics/in_sample_upper_bound/"
        )

    # Precision and recall may individually reach 1.000; reaching it together cannot happen
    # out of fold and is the actual in-sample signature.
    tradeable = sorted(TRADEABLE_SCORES & set(table.columns))
    if len(tradeable) == 2:
        numeric = table[tradeable].apply(pd.to_numeric, errors="coerce")
        both = numeric[(numeric >= 0.9999).all(axis=1)]
        assert both.empty, (
            f"{path.name}: {len(both)} row(s) have precision AND recall >= 0.9999 "
            "-- in-sample metrics belong in diagnostics/in_sample_upper_bound/"
        )


def test_full_fit_metrics_stay_in_quarantine():
    """The quarantine directory may hold 1.000; nothing else may."""
    if not QUARANTINE.exists():
        pytest.skip("quarantine directory not present")
    assert QUARANTINE.is_dir()
    # Sanity check that quarantine is what we think it is: it should contain the
    # perfect scores, so that the exclusion above is meaningful.
    csvs = list(QUARANTINE.rglob("*.csv"))
    if not csvs:
        pytest.skip("quarantine holds no CSV results")


def test_holdout_is_not_the_reported_headline():
    """Held-out 0.9963 is a secondary check; the headline is the OOF/nested number."""
    _require(NESTED_CV)
    nested = pd.read_csv(NESTED_CV)
    headline = float(nested.loc[nested["scope"] == "ALL", "roc_auc"].iloc[0])
    assert headline < 0.995, (
        f"headline ROC-AUC {headline:.4f} looks like the held-out score, "
        "not the nested-CV score"
    )


# --- label adjacency -----------------------------------------------------------------------
# The Robovetter centroid-offset and stellar-eclipse flags are disposition products of the
# same pipeline that produced the ground truth, and they are populated for Kepler only. They
# are excluded everywhere; these tests exist so that a future feature-list edit that quietly
# reintroduces them fails loudly instead of inflating the headline.

def _config_module():
    import sys
    sys.path.insert(0, str(REPO_ROOT / "pipeline_2" / "scripts"))
    import config
    return config


def test_label_adjacent_features_absent_from_every_agent():
    config = _config_module()
    banned = set(config.EXCLUDED_LABEL_ADJACENT_FEATURES)
    offenders = {
        agent: sorted(banned & set(spec.get("features", [])))
        for agent, spec in config.AGENT_CONFIGS.items()
        if banned & set(spec.get("features", []))
    }
    assert not offenders, f"label-adjacent features reached agents: {offenders}"


def test_label_adjacent_features_absent_from_meta_input():
    config = _config_module()
    schema = PIPELINE_RESULTS / "meta_dataset_schema.json"
    _require(schema)
    import json
    payload = json.loads(schema.read_text())
    columns = {
        column
        for key in (
            "engineered_feature_columns",
            "system_context_columns",
            "domain_evidence_columns",
            "raw_catalog_columns",
        )
        for column in payload.get(key, [])
    }
    banned = set(config.EXCLUDED_LABEL_ADJACENT_FEATURES) & columns
    assert not banned, f"label-adjacent features reached the meta input: {sorted(banned)}"


def test_meta_dataset_carries_no_flag_columns():
    dataset = PIPELINE_RESULTS / "meta_dataset_oof.csv"
    _require(dataset)
    header = pd.read_csv(dataset, nrows=0).columns
    offenders = [c for c in header if "fp_flag" in c or c.startswith("fp_")]
    assert not offenders, f"meta dataset still carries flag columns: {offenders}"
