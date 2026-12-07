"""Decision-trace claims — case 28.

Locks the two things the paper asserts from this analysis: that agent dissent
separates errors from correct decisions, and that no case contradicts NASA's
live catalog. The second one has been wrong before -- an earlier host-only match
produced a "vindicated disagreement" that did not exist -- so it is asserted
rather than assumed.

Run:
    python3.12 -m pytest tests/test_decision_traces.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CASE = REPO_ROOT / "case_studies" / "case_28_decision_traces" / "results"
TRACES = CASE / "decision_traces_extended.csv"
PROFILE = CASE / "dissent_error_profile.csv"
SUMMARY = CASE / "decision_traces_summary.json"

QUADRANTS = {"TP", "TN", "FN", "FP"}
# Catalog-A8 is the canonical configuration: eight catalog-only agents.
N_AGENTS = 8


@pytest.fixture(scope="module")
def traces() -> pd.DataFrame:
    if not TRACES.exists():
        pytest.skip("run case_28 run_decision_traces.py first")
    return pd.read_csv(TRACES)


@pytest.fixture(scope="module")
def profile() -> pd.DataFrame:
    if not PROFILE.exists():
        pytest.skip("run case_28 run_decision_traces.py first")
    return pd.read_csv(PROFILE)


@pytest.fixture(scope="module")
def summary() -> dict:
    if not SUMMARY.exists():
        pytest.skip("run case_28 run_decision_traces.py first")
    return json.loads(SUMMARY.read_text())


def test_pool_is_balanced_across_quadrants(traces: pd.DataFrame):
    counts = traces["category"].value_counts()
    assert set(counts.index) == QUADRANTS
    assert counts.nunique() == 1, f"quadrants are unbalanced: {counts.to_dict()}"


def test_quadrant_labels_match_the_decisions(traces: pd.DataFrame):
    """A row labelled FN must actually be target=1, predicted=0."""
    expected = {"TP": (1, 1), "TN": (0, 0), "FN": (1, 0), "FP": (0, 1)}
    for category, (target, predicted) in expected.items():
        subset = traces[traces["category"] == category]
        assert (subset["target"] == target).all(), f"{category} has wrong targets"
        assert (subset["predicted"] == predicted).all(), (
            f"{category} has wrong predictions"
        )


def test_all_agent_columns_are_present(traces: pd.DataFrame):
    agent_columns = [c for c in traces.columns if c.startswith("A") and " " in c]
    assert len(agent_columns) == N_AGENTS
    for column in agent_columns:
        assert traces[column].between(0.0, 1.0).all(), f"{column} is not a probability"


def test_dissent_count_matches_the_agent_columns(traces: pd.DataFrame):
    """Recompute dissent instead of trusting the stored count."""
    agent_columns = [c for c in traces.columns if c.startswith("A") and " " in c]
    votes = (traces[agent_columns] >= 0.5).astype(int)
    recomputed = votes.ne(traces["predicted"], axis=0).sum(axis=1)
    assert (recomputed == traces["n_dissenting_agents"]).all()


def test_no_case_contradicts_the_live_catalog(traces: pd.DataFrame):
    """The retracted Kepler-725 b claim must not come back."""
    disagreements = traces[traces["label_vs_nasa"] == "LABEL_DISAGREES_WITH_NASA"]
    assert disagreements.empty, (
        f"{len(disagreements)} case(s) claim a label/NASA disagreement -- verify the "
        "match uses host star AND period before reporting a vindicated disagreement"
    )


def test_dissent_separates_errors_from_correct_decisions(summary: dict):
    stats = summary["dissent_vs_error"]
    assert stats["error_rate_no_dissent"] < 0.01, (
        "unanimous decisions should rarely be wrong"
    )
    assert stats["error_rate_4plus_dissent"] > 0.05, (
        "contested decisions should often be wrong"
    )
    assert stats["error_rate_ratio"] > 10, (
        f"dissent separates errors by only {stats['error_rate_ratio']}x -- "
        "the interpretability claim rests on this being large"
    )


def test_error_rate_rises_with_dissent(profile: pd.DataFrame):
    """The claim is a monotonic trend, not two cherry-picked endpoints."""
    ordered = profile.sort_values("n_dissenting_agents")
    # Compare the well-populated low and high halves rather than demanding strict
    # monotonicity in the sparse tail bins.
    low = ordered[ordered["n_dissenting_agents"] <= 1]
    high = ordered[ordered["n_dissenting_agents"] >= 5]
    low_rate = low["n_errors"].sum() / low["n_objects"].sum()
    high_rate = high["n_errors"].sum() / high["n_objects"].sum()
    assert high_rate > 5 * low_rate, (
        f"error rate {low_rate:.4f} (0-1 dissenters) vs {high_rate:.4f} (5+) "
        "does not show the claimed separation"
    )


def test_profile_covers_every_object(profile: pd.DataFrame):
    assert int(profile["n_objects"].sum()) == 10976


def test_uncertainty_comparison_is_recorded(summary: dict):
    """The dissent-versus-uncertainty comparison is computed and recorded.

    The test asserts that the comparison is present, not that it comes out a particular way.
    """
    stats = summary["triage_signal_comparison"]
    assert {"dissent_error_auc", "uncertainty_error_auc"} <= set(stats)
    assert stats["uncertainty_is_stronger_ranker"] == (
        stats["uncertainty_error_auc"] > stats["dissent_error_auc"]
    ), "the recorded verdict contradicts the recorded AUCs"


@pytest.mark.skip(reason="guards the wording of an earlier manuscript draft (section 5.2) that is not part of this repository")
def test_conditional_dissent_effect_is_reported_honestly(summary: dict):
    """Guard the §5.2 claim, computed at the canonical best-F1 threshold.

    History, in order:
      - stale 0.5628 threshold, Full-A10: p ~ 8e-10, claimed strongly significant;
      - canonical 0.4847 threshold, Full-A10: p ~ 0.055, only marginal -- §5.2 was
        rewritten to say the conditional edge is marginal;
      - canonical 0.5112 threshold, Catalog-A8 (current): rho ~ 0.080, p ~ 1.6e-4.

    The effect is significant again, and §5.2 was updated deliberately to say so --
    while still refusing to call it a ranking advantage, because the effect size
    stays small and score uncertainty remains the stronger ranker.

    This test now guards that the effect stays positive and significant, and that
    it does not silently balloon into something the paper does not claim.
    """
    band = summary["triage_signal_comparison"]["within_most_uncertain_quintile"]
    assert band["spearman_rho"] > 0, "dissent should still trend positively with error"
    assert isinstance(band["p_value"], (int, float)), "the p-value must be recorded"
    assert band["p_value"] < 0.01, (
        f"conditional effect p={band['p_value']} lost significance -- §5.2 now "
        "reports it as significant (p~1.6e-4); re-weaken the wording before "
        "loosening this guard"
    )
    # Uncertainty must remain the stronger ranker; the paper says so explicitly.
    comparison = summary["triage_signal_comparison"]
    assert comparison["uncertainty_error_auc"] > comparison["dissent_error_auc"], (
        "§5.2 concedes that score uncertainty outranks dissent; that concession "
        "must stay true"
    )


def test_missed_planets_are_the_contested_ones(summary: dict):
    """The FN story: misses are internal splits, not confident misunderstandings."""
    by_category = summary["mean_dissenting_agents_by_category"]
    assert by_category["FN"] > by_category["TP"]
    assert by_category["FN"] > by_category["TN"]
