#!/usr/bin/env python3
"""Write the result tables of the manuscript (Tables 1, 2, 7, 8, 9, 10) to results/tables/.

Every value is copied from manuscript/numbers.json, which manuscript/build_numbers.py writes
from the reported physical-host nested evaluation (scripts/run_registry.py REPORTED_RUN).
Nothing is recomputed except the per-mission host counts of Table 1, which are counted from
the evaluated rows of the reported run.

    python scripts/build_manuscript_tables.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_registry import reported_results  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
NUMBERS = REPO / "manuscript" / "numbers.json"
OUT = REPO / "results" / "tables"
SCOPES = ("ALL", "Kepler", "K2", "TESS")


def table_01(num: dict) -> pd.DataFrame:
    df = pd.read_csv(reported_results() / "meta_model_oof_predictions.csv",
                     usecols=["host_star_id", "source_mission"])
    s = num["sample"]
    rows = [{
        "scope": "ALL", "candidates": s["n"], "planets": s["n_positive"],
        "false_positives": s["n_negative"], "positive_rate": s["positive_rate"],
        "mission_native_host_ids": s["n_hosts"],
    }]
    for m in ("Kepler", "K2", "TESS"):
        ms = s["missions"][m]
        rows.append({
            "scope": m, "candidates": ms["n"], "planets": ms["n_positive"],
            "false_positives": ms["n"] - ms["n_positive"], "positive_rate": ms["n_positive"] / ms["n"],
            "mission_native_host_ids": df.loc[df.source_mission == m, "host_star_id"].nunique(),
        })
    return pd.DataFrame(rows)


def table_02(num: dict) -> pd.DataFrame:
    f = num["features"]
    rows = [{"layer": k, "columns": v} for k, v in f["layers"].items()]
    rows.append({"layer": "branch_b_depth_extra", "columns": len(f["depth_branch_extra"])})
    rows.append({"layer": "branch_b_total", "columns": f["depth_branch_total"]})
    return pd.DataFrame(rows)


def table_07(num: dict) -> pd.DataFrame:
    rows = []
    for sc in SCOPES:
        r = num["mean_vector"]["rank_blend_v3"][sc]
        rows.append({
            "scope": sc, "n": r["n"], "planets": r["n_positive"],
            "roc_auc": r["roc_auc"], "roc_auc_ci_low": r["roc_auc_ci"][0], "roc_auc_ci_high": r["roc_auc_ci"][1],
            "pr_auc": r["pr_auc"], "pr_auc_ci_low": r["pr_auc_ci"][0], "pr_auc_ci_high": r["pr_auc_ci"][1],
            "recall_at_p98": r["recall_at_p980"], "recall_at_p99": r["recall_at_p990"],
            "recall_at_p99_ci_low": r["recall_at_p990_ci"][0], "recall_at_p99_ci_high": r["recall_at_p990_ci"][1],
            "best_f1": r["best_f1"], "p99_threshold": r["p99_threshold"],
            "tp_at_p99": r["p99_tp"], "fp_at_p99": r["p99_fp"],
        })
    return pd.DataFrame(rows)


def table_08(num: dict) -> pd.DataFrame:
    """Standalone agent ROC-AUC: outer-test agent probabilities of the nested evaluation.

    Each agent is fitted on outer-train physical hosts only; the score of a row comes from
    the agent fitted for that row's outer fold (eight-seed mean probability).
    """
    rows = []
    for agent, r in num["agents_outer_oof_auc"].items():
        rows.append({"agent": agent, **{f"oof_roc_auc_{sc}": r[sc] for sc in SCOPES}})
    return pd.DataFrame(rows)


def table_09(num: dict) -> pd.DataFrame:
    return pd.DataFrame(num["flag_ablation"])


VARIANTS = [  # (manuscript label, key in numbers.json["w9_variants"])
    ("Hard-FN x5", "C1_hardfn"),
    ("Class weight 1.5", "C2_posw"),
    ("+5 depth features", "C3_depth"),
    ("Four-model mean", "C4_blend"),
    ("Optuna LightGBM", "C5_tuned"),
    ("Depth + hard-FN", "C3C1"),
    ("Depth + tuned LightGBM", "C3C5"),
    ("Hard-FN + tuned LightGBM", "C1C5"),
]


def table_10(num: dict) -> pd.DataFrame:
    rows = []
    for label, key in VARIANTS:
        v = num["w9_variants"][key]
        rows.append({
            "variant": label, "key": key,
            "delta_r99": v["paired_r99"]["ALL"]["paired_mean"], "t_r99": v["paired_r99"]["ALL"]["t"],
            "delta_pr_auc": v["paired_pr"]["paired_mean"], "pr_auc_passes_2se": v["paired_pr"]["passes_2se"],
            "delta_r99_tess": v["paired_r99"]["TESS"]["paired_mean"],
            "tess_passes_2se": v["paired_r99"]["TESS"]["passes_2se"],
        })
    p = num["paired_v3_vs_v2"]
    rows.append({
        "variant": "Rank blend", "key": "rank_blend_v3",
        "delta_r99": p["ALL"]["recall_at_p990"]["mean"], "t_r99": p["ALL"]["recall_at_p990"]["t"],
        "delta_pr_auc": p["ALL"]["pr_auc"]["mean"], "pr_auc_passes_2se": p["ALL"]["pr_auc"]["passes_2se"],
        "delta_r99_tess": p["TESS"]["recall_at_p990"]["mean"],
        "tess_passes_2se": p["TESS"]["recall_at_p990"]["passes_2se"],
    })
    return pd.DataFrame(rows)


def main() -> None:
    num = json.loads(NUMBERS.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {
        "table_01_sample.csv": table_01(num),
        "table_02_feature_layers.csv": table_02(num),
        "table_07_rank_blend_performance.csv": table_07(num),
        "table_08_agent_oof_auc.csv": table_08(num),
        "table_09_label_adjacent_flags.csv": table_09(num),
        "table_10_ablation.csv": table_10(num),
    }
    for name, df in tables.items():
        # Some paired differences sit within 1e-6 of a printed rounding boundary.
        precision = "%.9f" if name == "table_10_ablation.csv" else "%.6f"
        df.to_csv(OUT / name, index=False, float_format=precision)
        print(f"{name}: {len(df)} rows")


if __name__ == "__main__":
    main()
