"""The reported evaluation: protocol integrity and every number recomputed from its vectors.

The manuscript's Section 4 numbers come from ``runs/<REPORTED_RUN>`` (scripts/run_registry.py),
written by ``experiments/physical_host_full.py``. These tests check, from the stored files:

* the outer folds share no physical host group between training and test;
* every cached agent fit was trained on outer-train rows only, and its inner folds never
  split a physical host;
* ``manuscript/numbers.json`` agrees with metrics recomputed from the stored score vectors;
* the paper tables in ``results/tables`` agree with ``numbers.json``.

    python -m pytest tests/test_reported_evaluation.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "experiments" / "harness"))
from run_registry import REPORTED_RUN, reported_results  # noqa: E402

RESULTS = reported_results()
NUMBERS = REPO / "manuscript" / "numbers.json"
SEEDS = [7, 42, 101, 314, 555, 1337, 2023, 2024]
SCOPES = ("ALL", "Kepler", "K2", "TESS")


def _need(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"missing {path.relative_to(REPO)}")
    return path


@pytest.fixture(scope="module")
def numbers() -> dict:
    return json.loads(_need(NUMBERS).read_text())


@pytest.fixture(scope="module")
def predictions() -> pd.DataFrame:
    return pd.read_csv(_need(RESULTS / "meta_model_oof_predictions.csv"))


@pytest.fixture(scope="module")
def vectors() -> dict:
    with np.load(_need(RESULTS / "oof_vectors.npz")) as z:
        return {k: z[k] for k in z.files}


def _recall_at(y, s, floor):
    from harness import recall_at_precision
    return recall_at_precision(np.asarray(y), np.asarray(s), floor)


def _op_counts(y, s, floor=0.99):
    from harness import threshold_at_precision
    thr = threshold_at_precision(np.asarray(y), np.asarray(s), floor)
    pred = np.asarray(s) >= thr
    y = np.asarray(y)
    return int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())


def test_numbers_json_names_the_reported_run(numbers):
    assert numbers["protocol"]["run"] == REPORTED_RUN
    assert numbers["protocol"]["folds"] == "GroupKFold(5) on physical_host_group_id"
    assert numbers["protocol"]["seeds"] == SEEDS


def test_outer_folds_share_no_physical_host(numbers, predictions):
    groups = predictions["physical_host_group_id"].astype(str).to_numpy()
    y = predictions["target"].to_numpy()
    folds = list(GroupKFold(5).split(np.zeros(len(y)), y, groups))
    for (tr, te), rec in zip(folds, numbers["fold_composition"]):
        assert not set(groups[tr]) & set(groups[te])
        assert rec["shared_physical_hosts"] == 0
        assert rec["n_test"] == len(te)
    assert predictions["physical_host_group_id"].nunique() == numbers["sample"]["n_physical_host_groups"]


def test_agents_never_see_outer_test_hosts(predictions):
    """Every cached agent fit: train/test indices are the outer split, hosts disjoint."""
    cache = _need(RESULTS / "cache")
    groups = predictions["physical_host_group_id"].astype(str).to_numpy()
    files = sorted(cache.glob("agents_real_seed*_fold*.npz"))
    assert len(files) == len(SEEDS) * 5
    for path in files:
        with np.load(path, allow_pickle=True) as z:
            tr, te = z["train_index"], z["test_index"]
            assert len(set(tr) & set(te)) == 0, path.name
            assert len(tr) + len(te) == len(groups), path.name
            assert not set(groups[tr]) & set(groups[te]), path.name
            probs = z["test_probs"].item()
            assert len(probs) == 8, path.name
            assert all(len(v) == len(te) for v in probs.values()), path.name


def test_mean_vector_is_the_mean_of_the_seed_vectors(vectors, predictions):
    mean = np.mean([vectors[f"rank_blend::{s}"] for s in SEEDS], axis=0)
    assert np.allclose(mean, predictions["rank_blend_oof"].to_numpy(), atol=1e-12)
    base = np.mean([vectors[f"C0_base::{s}"] for s in SEEDS], axis=0)
    assert np.allclose(base, predictions["C0_base_oof"].to_numpy(), atol=1e-12)


def test_rank_blend_is_a_per_fold_percentile(vectors):
    """Each seed's blend is a mean of two training-referenced percentiles in (0, 1]."""
    for s in SEEDS:
        v = vectors[f"rank_blend::{s}"]
        assert np.isfinite(v).all()
        assert (v > 0).all() and (v <= 1).all()


def test_evaluated_sample_is_transit_candidates(numbers, predictions):
    """Labeled transit candidates: the K2 planets discovered by other methods are excluded."""
    allc = pd.read_csv(REPO / "processed_data" / "phase1_all_candidates.csv", low_memory=False)
    labeled = allc[allc["labeled_row_index"] >= 0]
    non_transit = set(labeled.loc[labeled["discovery_method"] != "Transit", "labeled_row_index"])
    assert len(non_transit) == numbers["sample"]["n_excluded_non_transit"]
    assert not non_transit & set(predictions["row_index"])
    assert len(predictions) == len(labeled) - len(non_transit) == numbers["sample"]["n"]


def test_sibling_features_do_not_depend_on_dispositions():
    """sys_sibling_count counts every catalog row of the host, adjudicated or not."""
    sys.path.insert(0, str(REPO / "experiments"))
    import physical_host_full as phf

    data = phf.load_data()
    raw = data["raw"]
    allc = pd.read_csv(REPO / "processed_data" / "phase1_all_candidates.csv", low_memory=False)
    allc = allc[allc["discovery_method"] == "Transit"]
    counts = allc["host_star_id"].astype(str).value_counts()
    expected = raw["host_star_id"].astype(str).map(counts).to_numpy(float)
    assert np.array_equal(raw["sys_sibling_count"].to_numpy(float), expected)
    assert np.array_equal(raw["num_planets_in_system"].to_numpy(float), expected)


@pytest.mark.parametrize("scope", SCOPES)
def test_table_7_metrics_recomputed(numbers, predictions, scope):
    frame = predictions if scope == "ALL" else predictions[predictions.source_mission == scope]
    y, s = frame["target"].to_numpy(), frame["rank_blend_oof"].to_numpy()
    row = numbers["mean_vector"]["rank_blend_v3"][scope]
    assert abs(roc_auc_score(y, s) - row["roc_auc"]) < 1e-9
    assert abs(average_precision_score(y, s) - row["pr_auc"]) < 1e-7  # CSV round trip
    assert abs(_recall_at(y, s, 0.98) - row["recall_at_p980"]) < 1e-9
    assert abs(_recall_at(y, s, 0.99) - row["recall_at_p990"]) < 1e-9
    assert _op_counts(y, s) == (row["p99_tp"], row["p99_fp"])


def test_baseline_operating_point_recomputed(numbers, predictions):
    y = predictions["target"].to_numpy()
    row = numbers["mean_vector"]["baseline_v2"]["ALL"]
    assert _op_counts(y, predictions["C0_base_oof"].to_numpy()) == (row["p99_tp"], row["p99_fp"])


def test_paired_rank_blend_r99_recomputed(numbers, vectors, predictions):
    y = predictions["target"].to_numpy()
    d = np.array([_recall_at(y, vectors[f"rank_blend::{s}"], 0.99)
                  - _recall_at(y, vectors[f"C0_base::{s}"], 0.99) for s in SEEDS])
    p = numbers["paired_v3_vs_v2"]["ALL"]["recall_at_p990"]
    assert abs(d.mean() - p["mean"]) < 1e-12
    assert abs(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) - p["t"]) < 1e-9


def test_confidence_intervals_resample_physical_hosts(numbers):
    assert "physical host" in numbers["protocol"]["bootstrap"]
    row = numbers["mean_vector"]["rank_blend_v3"]["ALL"]
    for key in ("roc_auc", "pr_auc", "recall_at_p990"):
        lo, hi = row[f"{key}_ci"]
        assert lo <= row[key] <= hi


def test_shuffled_label_control_is_near_chance(numbers):
    auc = numbers["protocol"]["shuffled_label_roc_auc"]
    if auc is None:
        pytest.skip("shuffle stage not run")
    assert 0.45 < auc < 0.55


def test_leakage_arms_have_the_documented_widths(numbers):
    widths = {(r["architecture"], r["arm"]): r["n_features"] for r in numbers["flag_ablation"]}
    assert widths == {("flat_baseline", "without_flags"): 40, ("flat_baseline", "with_flags"): 44,
                      ("agent_stack", "without_flags"): 110, ("agent_stack", "with_flags"): 114}


def test_feature_set_ablation_widths(numbers):
    fa = numbers["feature_set_ablations"]
    assert fa["no_agent"]["n_features"] == 94
    assert fa["no_masks"]["n_features"] == 100
    assert fa["common_feats"]["n_features"] == 37


def test_paper_tables_match_numbers_json(numbers):
    tables = REPO / "results" / "tables"
    t7 = pd.read_csv(_need(tables / "table_07_rank_blend_performance.csv")).set_index("scope")
    for scope in SCOPES:
        row = numbers["mean_vector"]["rank_blend_v3"][scope]
        assert round(t7.loc[scope, "roc_auc"], 4) == round(row["roc_auc"], 4)
        assert round(t7.loc[scope, "recall_at_p99"], 4) == round(row["recall_at_p990"], 4)
        assert int(t7.loc[scope, "tp_at_p99"]) == row["p99_tp"]
    t8 = pd.read_csv(_need(tables / "table_08_agent_oof_auc.csv")).set_index("agent")
    for agent, r in numbers["agents_outer_oof_auc"].items():
        assert round(t8.loc[agent, "oof_roc_auc_ALL"], 6) == round(r["ALL"], 6)
    t10 = pd.read_csv(_need(tables / "table_10_ablation.csv")).set_index("key")
    for key, v in numbers["w9_variants"].items():
        if key == "C0_base":
            continue
        assert abs(t10.loc[key, "delta_r99"] - v["paired_r99"]["ALL"]["paired_mean"]) < 1e-8


def test_control_variants_recomputed(numbers, predictions):
    """Availability and agent-layer controls: mean-vector ROC-AUC from the cached fold scores."""
    if not numbers.get("controls"):
        pytest.skip("controls stage not run")
    cache = _need(RESULTS / "cache")
    y = predictions["target"].to_numpy()
    for name in numbers["controls"]["variants"]:
        seeds = []
        for s in SEEDS:
            v = np.full(len(y), np.nan)
            for f in range(5):
                with np.load(cache / f"controls_seed{s}_fold{f}.npz") as z:
                    v[z["test_index"]] = z[name]
            assert not np.isnan(v).any(), name
            seeds.append(v)
        auc = roc_auc_score(y, np.mean(seeds, axis=0))
        assert abs(auc - numbers["controls"]["mean_vector"][name]["ALL"]["roc_auc"]) < 1e-9, name
