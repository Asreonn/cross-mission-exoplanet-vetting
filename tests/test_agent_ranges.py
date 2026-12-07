"""Per-agent regression guards.

The canonical (headline) configuration is **Catalog-A8**: eight catalog-only
specialist agents feed the meta model. Two of them are weak on purpose:

  - agent_5 (contamination)      ~0.838
  - agent_6 (multi-system)       ~0.701

Weak is not degenerate. They contribute signal the strong agents lack, and the
project's honesty constraint is explicit that they are **not** to be dropped.
These tests pin each agent into a band so that a silently broken agent (AUC
collapsing to chance, or jumping to 1.0 through leakage) fails loudly instead
of being quietly averaged away by the ensemble.

agent_9 (light curve) and agent_10 (pixel) are **not** part of the headline
configuration — they need non-catalog inputs. They live in the archived
Full-A10 run and are guarded separately below. See `runs/README.md`.

Run:
    python3.12 -m pytest tests/test_agent_ranges.py -v
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_registry import CANONICAL_RUN, archived_results  # noqa: E402

META_OOF = REPO_ROOT / "pipeline_2" / "results" / "meta_dataset_oof.csv"
FULL_A10_OOF = (
    archived_results("2026-07-19_full_A10") / "meta_dataset_oof.csv"
)

SUFFIX = "_oof_probability"

# agent -> (low, high) accepted OOF ROC-AUC band, centred on the recorded value.
# Catalog-A8: the canonical headline configuration.
EXPECTED_AGENT_AUC = {
    "agent_1_orbital_periodicity": (0.90, 0.94),
    "agent_2_transit_photometry": (0.91, 0.95),
    "agent_3_host_star": (0.87, 0.91),
    "agent_4_planet_plausibility": (0.91, 0.95),
    "agent_5_contamination": (0.81, 0.87),
    "agent_6_multi_system": (0.67, 0.73),
    "agent_7_signal_quality": (0.90, 0.95),
    # Rebuilt on physical false-positive evidence rather than the Robovetter flags (3.3),
    # which moved it from 0.8663 to 0.9360 -- the band moved with it.
    "agent_8_false_positive": (0.91, 0.96),
}

# Non-catalog agents, archived Full-A10 run only (case_34).
EXPECTED_EXTERNAL_AGENT_AUC = {
    "agent_9_transit_diagnostic": (0.83, 0.89),
    "agent_10_centroid_pixel_contamination": (0.62, 0.69),
}

DEGENERATE_FLOOR = 0.60


def _agent_aucs(path: Path) -> dict[str, float]:
    frame = pd.read_csv(path)
    target = frame["target"]
    return {
        column[: -len(SUFFIX)]: float(roc_auc_score(target, frame[column]))
        for column in frame.columns
        if column.endswith(SUFFIX)
    }


@pytest.fixture(scope="module")
def agent_auc() -> dict[str, float]:
    if not META_OOF.exists():
        pytest.skip(f"missing {META_OOF.relative_to(REPO_ROOT)}")
    return _agent_aucs(META_OOF)


def test_headline_is_catalog_only(agent_auc: dict[str, float]):
    """The canonical run must carry exactly the eight catalog agents.

    If agent_9 or agent_10 reappears here, the headline has silently stopped
    being catalog-only -- which is the paper's central claim.
    """
    assert len(agent_auc) == 8, f"expected 8 catalog agents, found {sorted(agent_auc)}"
    assert set(agent_auc) == set(EXPECTED_AGENT_AUC)
    for external in EXPECTED_EXTERNAL_AGENT_AUC:
        assert external not in agent_auc, (
            f"{external} needs non-catalog input and must not enter the headline run"
        )


def test_no_light_curve_or_pixel_features_in_headline():
    """Not just the agent probabilities -- their derived features must be gone too."""
    if not META_OOF.exists():
        pytest.skip(f"missing {META_OOF.relative_to(REPO_ROOT)}")
    columns = pd.read_csv(META_OOF, nrows=1).columns
    leaked = [c for c in columns if c.startswith(("agent_9", "agent_10"))]
    assert not leaked, f"light-curve/pixel features leaked into the headline run: {leaked}"


@pytest.mark.parametrize("agent", sorted(EXPECTED_EXTERNAL_AGENT_AUC))
def test_external_agent_auc_in_archived_run(agent: str):
    """A9/A10 are guarded against the archived Full-A10 run that case_34 compares."""
    if not FULL_A10_OOF.exists():
        pytest.skip("archived Full-A10 run not present in this checkout")
    low, high = EXPECTED_EXTERNAL_AGENT_AUC[agent]
    auc = _agent_aucs(FULL_A10_OOF)[agent]
    assert low <= auc <= high, (
        f"{agent} OOF ROC-AUC {auc:.4f} left its expected band [{low}, {high}]"
    )


@pytest.mark.parametrize("agent", sorted(EXPECTED_AGENT_AUC))
def test_agent_auc_within_expected_band(agent: str, agent_auc: dict[str, float]):
    low, high = EXPECTED_AGENT_AUC[agent]
    auc = agent_auc[agent]
    assert low <= auc <= high, (
        f"{agent} OOF ROC-AUC {auc:.4f} left its expected band [{low}, {high}]"
    )


def test_weak_agents_are_weak_not_degenerate(agent_auc: dict[str, float]):
    """The honesty constraint: A5 and A6 stay in the ensemble, so they must work."""
    for agent in ("agent_5_contamination", "agent_6_multi_system"):
        auc = agent_auc[agent]
        assert auc > DEGENERATE_FLOOR, (
            f"{agent} at {auc:.4f} has collapsed toward chance -- "
            "investigate the agent, do not drop it"
        )


def test_no_agent_is_suspiciously_perfect(agent_auc: dict[str, float]):
    for agent, auc in agent_auc.items():
        assert auc < 0.99, f"{agent} OOF ROC-AUC {auc:.4f} suggests label leakage"


def test_meta_model_beats_every_single_agent(agent_auc: dict[str, float]):
    """If the ensemble does not beat its best member, the ensemble is pointless."""
    predictions_path = (
        REPO_ROOT / "pipeline_2" / "results" / "meta_model_oof_predictions.csv"
    )
    if not predictions_path.exists():
        pytest.skip("meta predictions not available")
    predictions = pd.read_csv(predictions_path)
    meta_auc = roc_auc_score(predictions["target"], predictions["lightgbm_meta_oof"])
    best_agent, best_auc = max(agent_auc.items(), key=lambda item: item[1])
    assert meta_auc > best_auc, (
        f"meta {meta_auc:.4f} does not beat {best_agent} at {best_auc:.4f}"
    )
