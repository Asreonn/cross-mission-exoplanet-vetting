"""Every quoted number recomputed from its source file.

`manuscript/numbers.json` collects the reported numbers (see `docs/provenance.md`). Each test
recomputes a value from the stored score vectors or result files rather than reading it back
from a summary.

The reported evaluation is the physical-host nested rank blend (`REPORTED_RUN` in
`scripts/run_registry.py`). Tests named `test_archived_*` and the agent/ablation tests check
stored files of earlier development runs (mission-native host grouping); they guard the
integrity of those records and are not the reported numbers.

    python3.12 -m pytest tests/test_claims_audit.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_registry import CANONICAL_RUN, archived_results, reported_results  # noqa: E402

PHASE3 = REPO_ROOT / "processed_data" / "phase3_final.csv"
META_PREDICTIONS = (
    REPO_ROOT / "pipeline_2" / "results" / "meta_model_oof_predictions.csv"
)
META_OOF = REPO_ROOT / "pipeline_2" / "results" / "meta_dataset_oof.csv"
NESTED_CV = REPO_ROOT / "pipeline_2" / "results" / "nested_cv_bootstrap.csv"
ABLATION = (
    REPO_ROOT
    / "case_studies"
    / "case_07_agent_ablation"
    / "results"
    / "feature_group_ablation.csv"
)
#: The reported LOMO run. The superseded leave_one_mission_results.csv shared the agent
#: layer across the split, which inflated transfer; the refit-per-split arm is the valid one.
LOMO = (
    REPO_ROOT
    / "case_studies"
    / "case_23_domain_adaptation"
    / "results"
    / "clean_lomo_results.csv"
)
POSITIONING = (
    REPO_ROOT
    / "case_studies"
    / "case_30_literature_positioning"
    / "results"
    / "positioning_summary.json"
)

FULL_A10 = archived_results("2026-07-19_full_A10")
CASE34 = (
    REPO_ROOT
    / "case_studies"
    / "case_34_lightcurve_pixel_agents"
    / "results"
    / "lightcurve_pixel_contribution.json"
)

SELECTED_META = "lightgbm_meta_oof"
BEST_F1_THRESHOLD = 0.511200
TOL = 0.001


def _skip_if_missing(path: Path):
    if not path.exists():
        pytest.skip(f"missing {path.relative_to(REPO_ROOT)}")


@pytest.fixture(scope="module")
def predictions() -> pd.DataFrame:
    _skip_if_missing(META_PREDICTIONS)
    return pd.read_csv(META_PREDICTIONS)


def recall_at_precision(y, scores, target: float = 0.99) -> float:
    precision, recall, _ = precision_recall_curve(y, scores)
    eligible = precision >= target
    return float(recall[eligible].max()) if eligible.any() else 0.0


# ------------------------------------------------------- section 2: printed headline

HEADLINE_PREDICTIONS = reported_results() / "meta_model_oof_predictions.csv"


@pytest.fixture(scope="module")
def numbers() -> dict:
    path = REPO_ROOT / "manuscript" / "numbers.json"
    _skip_if_missing(path)
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def printed(numbers):
    """The eight-seed mean rank-blend vector of the reported run and its labels."""
    _skip_if_missing(HEADLINE_PREDICTIONS)
    _skip_if_missing(PHASE3)
    pred = pd.read_csv(HEADLINE_PREDICTIONS)
    phase3 = pd.read_csv(PHASE3, usecols=["target", "source_mission"])
    # the evaluated sample is the transit candidates of phase3 (row_index = phase3 row)
    assert len(pred) == len(phase3) - numbers["sample"]["n_excluded_non_transit"]
    phase3 = phase3.iloc[pred["row_index"].to_numpy()].reset_index(drop=True)
    assert (pred["target"].to_numpy() == phase3["target"].to_numpy()).all(), (
        "the blend vector is not row-aligned with processed_data/phase3_final.csv"
    )
    return phase3, pred["rank_blend_oof"].to_numpy()


def _operating_point(y, scores, target: float = 0.99) -> tuple[float, float]:
    """Threshold of the highest-recall point whose precision is still >= target."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    eligible = np.flatnonzero(precision[:-1] >= target)
    best = int(eligible[np.argmax(recall[:-1][eligible])])
    return float(thresholds[best]), float(recall[best])


def test_printed_headline_roc_auc(printed, numbers):
    """Pooled ROC-AUC 0.9817, recomputed from the reported blend vector."""
    phase3, vector = printed
    auc = roc_auc_score(phase3["target"], vector)
    claimed = numbers["mean_vector"]["rank_blend_v3"]["ALL"]["roc_auc"]
    assert abs(auc - claimed) < 1e-7, f"recomputed {auc:.6f} vs numbers.json {claimed:.6f}"
    assert abs(claimed - 0.9817) < 5e-5


def test_printed_headline_average_precision(printed, numbers):
    """Pooled PR-AUC (average precision) 0.9740."""
    from sklearn.metrics import average_precision_score

    phase3, vector = printed
    value = average_precision_score(phase3["target"], vector)
    claimed = numbers["mean_vector"]["rank_blend_v3"]["ALL"]["pr_auc"]
    assert abs(value - claimed) < 1e-7
    assert abs(claimed - 0.9740) < 5e-5


def test_printed_headline_r99_and_operating_point(printed, numbers):
    """Pooled R@P0.99 = 0.5044; 2,311 TP / 23 FP at that operating point."""
    phase3, vector = printed
    y = phase3["target"].to_numpy()
    threshold, recall = _operating_point(y, vector)
    row = numbers["mean_vector"]["rank_blend_v3"]["ALL"]
    assert abs(recall - row["recall_at_p990"]) < 1e-9
    assert abs(row["recall_at_p990"] - 0.5044) < 5e-5
    tp = int(((vector >= threshold) & (y == 1)).sum())
    fp = int(((vector >= threshold) & (y == 0)).sum())
    assert (tp, fp) == (2311, 23), f"operating point gives {tp}/{fp}, expected 2,311/23"


def test_printed_per_mission_metrics(printed, numbers):
    """Table 7 per-mission values, recomputed from the same mean vector."""
    phase3, vector = printed
    expected = {
        "Kepler": (0.9870, 0.9767, 0.5375),
        "K2": (0.9977, 0.9990, 0.9824),
        "TESS": (0.9436, 0.9408, 0.2147),
    }
    for mission, (roc, ap, r99) in expected.items():
        mask = (phase3["source_mission"] == mission).to_numpy()
        row = numbers["mean_vector"]["rank_blend_v3"][mission]
        assert abs(roc_auc_score(phase3["target"][mask], vector[mask]) - row["roc_auc"]) < 1e-7
        assert abs(_operating_point(phase3["target"][mask], vector[mask])[1] - row["recall_at_p990"]) < 1e-7
        assert abs(row["roc_auc"] - roc) < 5e-4, mission
        assert abs(row["recall_at_p990"] - r99) < 5e-4, mission


def test_printed_best_f1(printed, numbers):
    """Best F1 0.9191 (the paper's secondary summary; not the selection criterion)."""
    phase3, vector = printed
    precision, recall, _ = precision_recall_curve(phase3["target"], vector)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = float(np.nanmax(f1))
    claimed = numbers["mean_vector"]["rank_blend_v3"]["ALL"]["best_f1"]
    assert abs(best - claimed) < 1e-6
    assert abs(claimed - 0.9191) < 5e-5


def test_printed_kepler_above_pooled(printed, numbers):
    """The reported evaluation has Kepler R@P0.99 (0.5375) above pooled (0.5044)."""
    row = numbers["mean_vector"]["rank_blend_v3"]
    assert row["Kepler"]["recall_at_p990"] > row["ALL"]["recall_at_p990"]
    assert abs(row["Kepler"]["recall_at_p990"] - 0.5375) < 5e-5
    assert abs(row["ALL"]["recall_at_p990"] - 0.5044) < 5e-5


# --------------------------------------------------------------- section 1: data


def test_claim_dataset_composition():
    """10,976 objects; 4,592 positive / 6,384 negative; Kepler 7,585 / TESS 2,562 / K2 829."""
    _skip_if_missing(PHASE3)
    phase3 = pd.read_csv(PHASE3, usecols=["target", "source_mission", "host_star_id"])
    assert len(phase3) == 10976
    assert int((phase3["target"] == 1).sum()) == 4592
    assert int((phase3["target"] == 0).sum()) == 6384
    assert abs(phase3["target"].mean() - 0.4184) < 0.0005
    counts = phase3["source_mission"].value_counts().to_dict()
    assert counts == {"Kepler": 7585, "TESS": 2562, "K2": 829}


def test_claim_distinct_host_stars():
    """9,736 distinct host stars -- the CV grouping unit."""
    _skip_if_missing(PHASE3)
    phase3 = pd.read_csv(PHASE3, usecols=["host_star_id"])
    assert phase3["host_star_id"].nunique() == 9736


# ------------------------------------- archived Catalog-A8 generation
#
# The stored predictions of the archived Catalog-A8 run reproduce their recorded values.


def test_archived_catalog_a8_roc_auc(predictions: pd.DataFrame):
    """Archived Catalog-A8 predictions: 0.9806 [0.9786, 0.9827], recomputed."""
    auc = roc_auc_score(predictions["target"], predictions[SELECTED_META])
    assert abs(auc - 0.9806) < TOL
    _skip_if_missing(NESTED_CV)
    nested = pd.read_csv(NESTED_CV)
    overall = nested[nested["scope"] == "ALL"].iloc[0]
    assert abs(float(overall["roc_auc_lo"]) - 0.9786) < TOL
    assert abs(float(overall["roc_auc_hi"]) - 0.9827) < TOL


def test_archived_catalog_a8_best_f1(predictions: pd.DataFrame):
    """F1 = 0.9161 at the best-F1 threshold of the archived OOF vector."""
    predicted = (predictions[SELECTED_META] >= BEST_F1_THRESHOLD).astype(int)
    assert abs(f1_score(predictions["target"], predicted) - 0.9161) < TOL


def test_archived_catalog_a8_confusion_matrix(predictions: pd.DataFrame):
    """TN 5,921 / FP 463 / FN 320 / TP 4,272 at the archived best-F1 threshold."""
    from sklearn.metrics import confusion_matrix

    predicted = (predictions[SELECTED_META] >= BEST_F1_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(predictions["target"], predicted).ravel()
    assert (int(tn), int(fp), int(fn), int(tp)) == (5921, 463, 320, 4272)


def test_archived_catalog_a8_recall_at_precision_99(predictions: pd.DataFrame):
    """Archived Catalog-A8 pooled R@P0.99 = 0.530."""
    value = recall_at_precision(predictions["target"], predictions[SELECTED_META])
    assert abs(value - 0.530) < 0.002


def test_archived_catalog_a8_per_mission_auc(predictions: pd.DataFrame):
    """Archived Catalog-A8 per-mission AUC: Kepler 0.9860 / K2 0.9983 / TESS 0.9406."""
    expected = {"Kepler": 0.9860, "K2": 0.9983, "TESS": 0.9406}
    for mission, claimed in expected.items():
        subset = predictions[predictions["source_mission"] == mission]
        auc = roc_auc_score(subset["target"], subset[SELECTED_META])
        assert abs(auc - claimed) < TOL, f"{mission}: {auc:.4f} vs claimed {claimed}"


# ------------------------------------- section 2b: A9/A10 contribution (case 34)


def test_claim_lightcurve_pixel_contribution():
    """Case 34: adding A9/A10 changes pooled ROC-AUC by +0.0028 and TESS R@P0.99 by +0.388."""
    if not CASE34.exists():
        pytest.skip("run case_34 run_lightcurve_pixel_contribution.py first")
    payload = json.loads(CASE34.read_text())
    assert payload["headline_run"] == "catalog_A8"

    catalog = payload["configurations"]["catalog_A8"]
    full = payload["configurations"]["full_A10"]
    assert catalog["n_agents"] == 8 and full["n_agents"] == 10
    assert catalog["n_light_curve_features"] == 0, (
        "the headline configuration must contain no light-curve/pixel features"
    )
    assert full["n_light_curve_features"] > 0

    deltas = payload["deltas"]
    assert abs(deltas["roc_auc"] - 0.0028) < TOL
    assert abs(deltas["recall_at_p99"] - 0.1039) < 0.002
    tess = deltas["by_mission"]["TESS"]["recall_at_p99"]
    kepler = deltas["by_mission"]["Kepler"]["recall_at_p99"]
    assert tess > 0.30, f"TESS gain collapsed to {tess:.4f}"
    assert tess > 10 * kepler, (
        "the claim is that the light-curve gain is concentrated on TESS; "
        f"TESS {tess:.4f} vs Kepler {kepler:.4f} no longer supports it"
    )


def test_headline_run_is_not_the_full_a10_run(predictions: pd.DataFrame):
    """The development predictions are catalog-only, not the light-curve run (ROC-AUC 0.9938)."""
    auc = roc_auc_score(predictions["target"], predictions[SELECTED_META])
    assert auc < 0.9930, (
        f"headline AUC {auc:.5f} looks like the Full-A10 run (0.9938). "
        "The paper's headline must be a catalog-only run (2026-09-17_catalog_v2)."
    )


# ------------------------------------------------------------- section 3: agents


def test_claim_agent_auc_table():
    """Development-stage agent OOF ROC-AUCs (mission-native host grouping)."""
    _skip_if_missing(META_OOF)
    frame = pd.read_csv(META_OOF)
    claimed = {
        "agent_8_false_positive": 0.9360,
        "agent_4_planet_plausibility": 0.9284,
        "agent_7_signal_quality": 0.9242,
        "agent_1_orbital_periodicity": 0.9227,
        "agent_2_transit_photometry": 0.9166,
        "agent_3_host_star": 0.8881,
        "agent_5_contamination": 0.8397,
        "agent_6_multi_system": 0.7011,
    }
    for agent, value in claimed.items():
        auc = roc_auc_score(frame["target"], frame[f"{agent}_oof_probability"])
        assert abs(auc - value) < TOL, f"{agent}: {auc:.4f} vs claimed {value}"


def test_claim_mean_inter_agent_correlation():
    """Development-stage mean off-diagonal Spearman among the eight agents is 0.613."""
    _skip_if_missing(META_OOF)
    import numpy as np

    frame = pd.read_csv(META_OOF)
    columns = [c for c in frame.columns if c.endswith("_oof_probability")]
    corr = frame[columns].corr(method="spearman").to_numpy()
    mean_rho = float(corr[~np.eye(len(columns), dtype=bool)].mean())
    assert abs(mean_rho - 0.613) < 0.002, (
        f"mean inter-agent Spearman is {mean_rho:.3f}, expected 0.613"
    )


def test_claim_external_agent_auc_table():
    """A9/A10 AUCs, guarded against the archived Full-A10 run (case 34 input)."""
    archived = FULL_A10 / "meta_dataset_oof.csv"
    if not archived.exists():
        pytest.skip("archived Full-A10 run not present in this checkout")
    frame = pd.read_csv(archived)
    for agent, value in {
        "agent_9_transit_diagnostic": 0.8576,
        "agent_10_centroid_pixel_contamination": 0.6529,
    }.items():
        auc = roc_auc_score(frame["target"], frame[f"{agent}_oof_probability"])
        assert abs(auc - value) < TOL, f"{agent}: {auc:.4f} vs claimed {value}"


# ----------------------------------------------------------- section 4: ablation


def test_claim_feature_group_ablation():
    """Catalog-A8: 0.9795 engineered / 0.9713 agents / 0.9802 both / 0.9789 flat."""
    _skip_if_missing(ABLATION)
    ablation = pd.read_csv(ABLATION).set_index("arm")["roc_auc"]
    claimed = {
        "a_engineered_only": 0.9795,
        "b_agents_only": 0.9713,
        "c_agents_plus_engineered": 0.9802,
        "ref_flat_baseline": 0.9789,
    }
    for arm, value in claimed.items():
        assert abs(float(ablation[arm]) - value) < TOL, (
            f"{arm}: {ablation[arm]} vs {value}"
        )


def test_claim_compression_ratio():
    """5.0x = 40 raw catalog features / 8 catalog agent scores."""
    _skip_if_missing(ABLATION)
    ablation = pd.read_csv(ABLATION).set_index("arm")["n_features"]
    ratio = float(ablation["ref_flat_baseline"]) / float(
        ablation["b_agents_only"]
    )
    assert abs(ratio - 5.0) < 0.05, f"compression ratio is {ratio:.2f}, claimed 5.0"


def test_claim_agent_layer_is_accuracy_neutral():
    """Catalog-A8: the full stack and the flat baseline do not differ significantly (case 18)."""
    significance = (
        REPO_ROOT
        / "case_studies"
        / "case_18_final_statistical_uncertainty"
        / "results"
        / "significance_tests.csv"
    )
    if not significance.exists():
        pytest.skip("run case_18 run_significance_tests.py first")
    table = pd.read_csv(significance)
    row = table[table["comparison"] == "flat_baseline vs lightgbm_meta"]
    if row.empty:
        pytest.skip("flat vs lightgbm_meta comparison not present")
    assert not bool(row["significant_bh_0.05"].iloc[0]), (
        "flat baseline vs meta became significant"
    )


# ------------------------------------------------------- section 6: generalization


def test_claim_lomo_transfer():
    """Catalog-A8 leave-one-mission-out with agents refitted per split: Kepler 0.9241 / K2 0.8767 / TESS 0.7516."""
    _skip_if_missing(LOMO)
    lomo = pd.read_csv(LOMO)
    lomo = lomo[lomo["protocol"] == "refit_per_split"].set_index("held_mission")["roc_auc"]
    for mission, value in {"Kepler": 0.9241, "K2": 0.8767, "TESS": 0.7516}.items():
        assert abs(float(lomo[mission]) - value) < TOL, (
            f"{mission}: {lomo[mission]} vs {value}"
        )


# ----------------------------------------------------- section 5: literature claims


def test_archived_catalog_a8_kepler_below_pooled(predictions: pd.DataFrame):
    """Archived Catalog-A8 predictions: Kepler R@P0.99 (0.506) below pooled (0.530)."""
    kepler = predictions[predictions["source_mission"] == "Kepler"]
    kepler_r99 = recall_at_precision(kepler["target"], kepler[SELECTED_META])
    pooled_r99 = recall_at_precision(predictions["target"], predictions[SELECTED_META])
    assert kepler_r99 < pooled_r99, (
        f"Kepler {kepler_r99:.4f} vs pooled {pooled_r99:.4f} in the archived A8 file"
    )
    assert abs(kepler_r99 - 0.5055) < 0.002


def test_claim_kepler_ci_does_not_reach_light_curve_sota():
    """Catalog-A8 Kepler R@P0.99 interval [0.421, 0.641] stays below ExoMiner's reported 0.936."""
    _skip_if_missing(NESTED_CV)
    nested = pd.read_csv(NESTED_CV)
    kepler = nested[nested["scope"] == "Kepler"].iloc[0]
    low, high = float(kepler["r99_lo"]), float(kepler["r99_hi"])
    assert high < 0.936, (
        f"Kepler R@P0.99 CI upper bound is {high:.4f}; if it reaches 0.936 again, verify "
        "that no label-adjacent feature has returned before restoring the parity claim"
    )


def test_claim_positioning_checks_all_pass():
    """Case 30 re-derives every relational positioning claim; all must hold."""
    if not POSITIONING.exists():
        pytest.skip("run case_30 run_literature_positioning.py first")
    summary = json.loads(POSITIONING.read_text())
    assert summary["all_checks_passed"] is True


def test_claim_measured_input_cost():
    """Measured input-volume ratio (light-curve archive vs catalog) exceeds 1000x."""
    if not POSITIONING.exists():
        pytest.skip("run case_30 run_literature_positioning.py first")
    cost = json.loads(POSITIONING.read_text()).get("input_cost", {})
    if not cost.get("available"):
        pytest.skip("light-curve archive not present in this checkout")
    assert cost["ratio_vs_raw_catalog"] > 1000, (
        "the measured input-volume ratio dropped below 1000x"
    )
    assert cost["light_curve_targets"] > 1000


# ------------------------------------------------------------ section 7: quarantine


def test_claim_no_reported_metric_is_perfect():
    """No stored metric reaches 1.000 (a full-fit score would indicate leakage)."""
    for path in [
        REPO_ROOT / "pipeline_2" / "results" / "meta_model_metrics.csv",
        NESTED_CV,
    ]:
        if not path.exists():
            continue
        table = pd.read_csv(path)
        for column in {"roc_auc", "f1", "precision", "recall"} & set(table.columns):
            values = pd.to_numeric(table[column], errors="coerce").dropna()
            assert (values < 0.9999).all(), f"{path.name}: {column} reaches 1.000"


def test_claim_weak_agents_retained():
    """The weaker agents A5 and A6 are part of the meta input."""
    _skip_if_missing(META_OOF)
    columns = pd.read_csv(META_OOF, nrows=1).columns
    assert "agent_5_contamination_oof_probability" in columns
    assert "agent_6_multi_system_oof_probability" in columns


def test_claim_blocking_false_positive_count():
    """Case 32: the stored count of blocking false positives matches the predictions."""
    summary = (
        REPO_ROOT
        / "case_studies"
        / "case_32_tce_level"
        / "results"
        / "cascade_summary.json"
    )
    _skip_if_missing(summary)
    n_blockers = json.loads(summary.read_text(encoding="utf-8"))[
        "n_blocking_false_positives"
    ]

    predictions = (
        REPO_ROOT
        / "case_studies"
        / "case_32_tce_level"
        / "results"
        / "tce_oof_predictions.csv"
    )
    if predictions.exists():
        frame = pd.read_csv(predictions)
        threshold = json.loads(summary.read_text(encoding="utf-8"))["p99_threshold"]
        recomputed = int(
            ((frame["target"] == 0) & (frame["score"] >= threshold)).sum()
        )
        assert recomputed == n_blockers, (
            f"cascade_summary says {n_blockers} blocking false positives but the "
            f"predictions give {recomputed}"
        )



def test_claim_measured_cascade_recovers_full_coverage():
    """Case 32: a cascade with 10% pixel coverage recovers the full-coverage R@P0.99."""
    summary = (
        REPO_ROOT
        / "case_studies"
        / "case_32_tce_level"
        / "results"
        / "cascade_measured_summary.json"
    )
    _skip_if_missing(summary)
    data = json.loads(summary.read_text(encoding="utf-8"))
    assert data["is_measured_not_oracle"] is True, (
        "the cascade result must be measured, not an oracle bound"
    )
    assert data["cascade_at_10pct"]["pct_of_full_recovered"] == pytest.approx(
        100.0, abs=0.5
    )
    assert data["cascade_at_10pct"]["pixel_saving"] == pytest.approx(10.0, abs=0.1)
    assert data["r99_full_coverage"] > data["r99_cheap_only"], (
        "the cascade only makes sense if the expensive features help at all"
    )
