"""Recompute archived and shuffled-control metrics from stored predictions.

Run:
    python3.12 -m pytest tests/test_metrics_reproduce.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_RESULTS = REPO_ROOT / "pipeline_2" / "results"
META_PREDICTIONS = PIPELINE_RESULTS / "meta_model_oof_predictions.csv"
NESTED_CV = PIPELINE_RESULTS / "nested_cv_bootstrap.csv"
PHYSICAL_HOST_RESULTS = REPO_ROOT / "runs" / "2026-09-19_catalog_v3_physical_host" / "results"
SHUFFLE_CONTROL = PHYSICAL_HOST_RESULTS / "shuffle_control"

# Earlier Catalog-A8 result. See runs/README.md.
CATALOG_A8_ROC_AUC = 0.9806
CATALOG_A8_CI = (0.9786, 0.9827)
SELECTED_META = "lightgbm_meta_oof"
TOLERANCE = 0.001


@pytest.fixture(scope="module")
def predictions() -> pd.DataFrame:
    if not META_PREDICTIONS.exists():
        pytest.skip(f"missing {META_PREDICTIONS.relative_to(REPO_ROOT)}")
    return pd.read_csv(META_PREDICTIONS)


@pytest.fixture(scope="module")
def nested() -> pd.DataFrame:
    if not NESTED_CV.exists():
        pytest.skip(f"missing {NESTED_CV.relative_to(REPO_ROOT)}")
    return pd.read_csv(NESTED_CV)


def test_selected_meta_model_reproduces_catalog_a8(predictions: pd.DataFrame):
    assert SELECTED_META in predictions.columns
    auc = roc_auc_score(predictions["target"], predictions[SELECTED_META])
    assert abs(auc - CATALOG_A8_ROC_AUC) < TOLERANCE, (
        f"{SELECTED_META} recomputes to {auc:.4f}, Catalog-A8 reports {CATALOG_A8_ROC_AUC}"
    )


def test_nested_cv_matches_recomputed_oof(
    predictions: pd.DataFrame, nested: pd.DataFrame
):
    """The stored nested-CV summary and the stored predictions must agree."""
    recomputed = roc_auc_score(predictions["target"], predictions[SELECTED_META])
    stored = float(nested.loc[nested["scope"] == "ALL", "roc_auc"].iloc[0])
    assert abs(recomputed - stored) < TOLERANCE, (
        f"nested_cv_bootstrap says {stored:.4f}, predictions give {recomputed:.4f}"
    )


def test_catalog_a8_confidence_interval_is_stable(nested: pd.DataFrame):
    overall = nested[nested["scope"] == "ALL"].iloc[0]
    low, high = float(overall["roc_auc_lo"]), float(overall["roc_auc_hi"])
    assert abs(low - CATALOG_A8_CI[0]) < TOLERANCE
    assert abs(high - CATALOG_A8_CI[1]) < TOLERANCE
    assert low < float(overall["roc_auc"]) < high


def test_per_mission_auc_reproduces(predictions: pd.DataFrame, nested: pd.DataFrame):
    """TESS is the hard mission (~0.96); a regression there hides in the overall AUC."""
    for mission in ("Kepler", "K2", "TESS"):
        subset = predictions[predictions["source_mission"] == mission]
        stored_rows = nested[nested["scope"] == mission]
        if subset.empty or stored_rows.empty:
            pytest.skip(f"no stored per-mission row for {mission}")
        recomputed = roc_auc_score(subset["target"], subset[SELECTED_META])
        stored = float(stored_rows["roc_auc"].iloc[0])
        assert abs(recomputed - stored) < 0.005, (
            f"{mission}: stored {stored:.4f} vs recomputed {recomputed:.4f}"
        )


def test_catalog_a8_recall_at_precision_99(nested: pd.DataFrame):
    """Check the earlier Catalog-A8 operating point (pooled R@P0.99 of 0.530)."""
    overall = nested[nested["scope"] == "ALL"].iloc[0]
    recall_at_p99 = float(overall["recall_at_p99"])
    assert 0.45 < recall_at_p99 < 0.62, (
        f"R@P0.99 = {recall_at_p99:.3f} is outside the reported range around 0.530"
    )


@pytest.fixture(scope="module")
def shuffle_pooled():
    summary = json.loads((SHUFFLE_CONTROL / "shuffle_summary.json").read_text(encoding="utf-8"))
    assert summary["group_column"] == "physical_host_group_id"
    return next(row for row in summary["per_seed_metrics"]["42"] if row["scope"] == "ALL")


def test_shuffle_uses_the_training_permutation(shuffle_pooled):
    predictions_path = PHYSICAL_HOST_RESULTS / "meta_model_oof_predictions.csv"
    labels = pd.read_csv(predictions_path, usecols=["target"])["target"].to_numpy()
    with np.load(SHUFFLE_CONTROL / "oof_vectors.npz", allow_pickle=False) as archive:
        scores = archive["shuffle_rank_blend::42"]
    shuffled_labels = np.random.default_rng(42).permutation(labels)
    assert shuffle_pooled["roc_auc"] == pytest.approx(roc_auc_score(shuffled_labels, scores))
    assert abs(shuffle_pooled["roc_auc"] - roc_auc_score(labels, scores)) > 0.01


def test_physical_host_shuffle_auc_is_near_chance(shuffle_pooled):
    # Regression bound for the archived negative control, not a significance test.
    assert shuffle_pooled["roc_auc"] == pytest.approx(0.5, abs=0.02)


def test_reported_fold_metadata_matches_run_config():
    numbers = json.loads((REPO_ROOT / "experiments" / "reports" / "mission_id_numbers.json").read_text(encoding="utf-8"))
    protocol = numbers["protocol"]
    config_path = REPO_ROOT / "runs" / "2026-09-18_catalog_v3_rankblend" / "results" / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert protocol["folds"] == config["folds"] == "five grouped folds on mission-native host identifiers"
    assert protocol["v3_status"] == config["status"] == "reported evaluation"
    assert REPO_ROOT / protocol["physical_host_shuffle_control"] == SHUFFLE_CONTROL
    assert protocol["physical_host_shuffle_control"] == config["physical_host_shuffle_control"]
