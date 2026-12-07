"""The manuscript tables must match results/tables/ at the printed rounding.

Expected values are those of the reported physical-host nested evaluation
(runs/2026-12-07_catalog_v4_physical_host, via manuscript/numbers.json).

Run scripts/build_manuscript_tables.py first if results/tables/ is missing.
"""
from pathlib import Path

import pandas as pd
import pytest

TABLES = Path(__file__).resolve().parents[1] / "results" / "tables"


def load(name):
    path = TABLES / name
    if not path.exists():
        pytest.skip(f"{name} missing; run scripts/build_manuscript_tables.py")
    return pd.read_csv(path)


def test_table_01_sample():
    t = load("table_01_sample.csv").set_index("scope")
    expected = {  # candidates, planets, false positives, mission-native host ids
        "ALL": (10966, 4582, 6384, 9736),
        "Kepler": (7585, 2746, 4839, 6639),
        "K2": (819, 569, 250, 664),
        "TESS": (2562, 1267, 1295, 2433),
    }
    for scope, (n, p, fp, hosts) in expected.items():
        row = t.loc[scope]
        assert (row.candidates, row.planets, row.false_positives, row.mission_native_host_ids) == (n, p, fp, hosts)


def test_table_07_rank_blend():
    t = load("table_07_rank_blend_performance.csv").set_index("scope")
    expected = {  # roc, pr, R@P0.98, R@P0.99, TP, FP
        "ALL": (0.9817, 0.9740, 0.6853, 0.5044, 2311, 23),
        "Kepler": (0.9870, 0.9767, 0.7276, 0.5375, 1476, 14),
        "K2": (0.9977, 0.9990, 0.9877, 0.9824, 559, 5),
        "TESS": (0.9436, 0.9408, 0.4033, 0.2147, 272, 2),
    }
    for scope, (roc, pr, r98, r99, tp, fp) in expected.items():
        row = t.loc[scope]
        assert round(row.roc_auc, 4) == roc
        assert round(row.pr_auc, 4) == pr
        assert round(row.recall_at_p98, 4) == r98
        assert round(row.recall_at_p99, 4) == r99
        assert (row.tp_at_p99, row.fp_at_p99) == (tp, fp)
    ci = t.loc["ALL"]
    assert (round(ci.roc_auc_ci_low, 4), round(ci.roc_auc_ci_high, 4)) == (0.9795, 0.9838)
    assert (round(ci.recall_at_p99_ci_low, 4), round(ci.recall_at_p99_ci_high, 4)) == (0.4221, 0.6148)


def test_table_08_agents():
    t = load("table_08_agent_oof_auc.csv").set_index("agent")
    expected = {  # outer-test probabilities of the nested physical-host agents
        "agent_1_orbital_periodicity": (0.921, 0.942, 0.974, 0.783),
        "agent_2_transit_photometry": (0.916, 0.942, 0.982, 0.731),
        "agent_3_host_star": (0.888, 0.904, 0.942, 0.761),
        "agent_4_planet_plausibility": (0.931, 0.935, 0.982, 0.876),
        "agent_5_contamination": (0.837, 0.832, 0.901, 0.777),
        "agent_6_multi_system": (0.720, 0.748, 0.739, 0.593),
        "agent_7_signal_quality": (0.924, 0.959, 0.955, 0.759),
        "agent_8_false_positive": (0.935, 0.954, 0.975, 0.801),
    }
    for agent, values in expected.items():
        row = t.loc[agent]
        got = tuple(round(row[f"oof_roc_auc_{s}"], 3) for s in ("ALL", "Kepler", "K2", "TESS"))
        assert got == values, agent


def test_table_09_flags():
    t = load("table_09_label_adjacent_flags.csv")
    def get(scope, arch, arm):
        return t[(t.scope == scope) & (t.architecture == arch) & (t.arm == arm)].iloc[0]
    assert round(get("ALL", "flat_baseline", "without_flags").roc_auc, 4) == 0.9772
    assert round(get("ALL", "flat_baseline", "with_flags").recall_at_p99, 4) == 0.7357
    assert round(get("Kepler", "flat_baseline", "with_flags").recall_at_p99, 4) == 0.9181
    assert round(get("ALL", "agent_stack", "without_flags").recall_at_p99, 4) == 0.4834
    assert round(get("ALL", "agent_stack", "with_flags").roc_auc, 4) == 0.9916
    assert round(get("TESS", "agent_stack", "with_flags").recall_at_p99, 4) == 0.2470


def test_table_10_ablation():
    t = load("table_10_ablation.csv").set_index("variant")
    expected = {  # delta R@P0.99, t, delta PR-AUC, TESS delta R@P0.99
        "Hard-FN x5": (0.0032, 0.34, 0.0001, 0.0038),
        "Class weight 1.5": (0.0048, 1.01, 0.0000, 0.0077),
        "+5 depth features": (-0.0067, -0.87, 0.0001, -0.0179),
        "Four-model mean": (0.0454, 7.26, 0.0015, 0.0383),
        "Optuna LightGBM": (-0.0228, -2.22, 0.0001, -0.0011),
        "Depth + hard-FN": (-0.0144, -1.88, 0.0001, 0.0149),
        "Depth + tuned LightGBM": (-0.0105, -1.05, 0.0002, 0.0028),
        "Hard-FN + tuned LightGBM": (-0.0375, -2.19, -0.0001, -0.0101),
        "Rank blend": (0.0176, 2.13, 0.0018, 0.0124),
    }
    for variant, (d99, tv, dpr, dtess) in expected.items():
        row = t.loc[variant]
        assert round(row.delta_r99, 4) == d99, variant
        assert round(row.t_r99, 2) == tv, variant
        assert round(float(row.delta_pr_auc), 4) == dpr, variant
        assert round(row.delta_r99_tess, 4) == dtess, variant
