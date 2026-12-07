"""Assemble the final W4 report JSON via harness.save and augment it."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "harness"))
sys.path.insert(0, str(REPO / "experiments"))
from harness import Harness  # noqa: E402
from w4_features import THEMES, build_extra  # noqa: E402

PROGRESS = REPO / "experiments" / "reports" / "_w4_progress.json"
IMP_PATH = REPO / "experiments" / "reports" / "_w4_importance.json"
OUT = REPO / "experiments" / "reports" / "w4_feature_engineering.json"
ID_COLS = ("row_index", "host_star_id", "source_mission", "target")


def perseed(r):
    out = {}
    for run in r["per_seed"]:
        for row in run:
            out.setdefault(row["scope"], []).append(row)
    return out


def pooled_stats(records, metric="recall_at_p990"):
    """Pool per-seed values across records that share a config family."""
    out = {}
    for scope in ("ALL", "Kepler", "K2", "TESS"):
        vals = []
        for r in records:
            for x in perseed(r).get(scope, []):
                v = x.get(metric, np.nan)
                if not np.isnan(v):
                    vals.append(v)
        out[scope] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)),
                      "n_seeds": len(vals)}
    return out


def main():
    prog = json.loads(PROGRESS.read_text())
    records = prog["results"]
    feat_sets = prog.get("feature_sets", {})
    meta = pd.read_csv(REPO / "runs" / "2026-09-17_catalog_v2" / "results" / "meta_dataset_oof.csv")
    base = [c for c in meta.columns if c not in ID_COLS]
    ex = build_extra(meta)
    imp = pd.read_json(IMP_PATH)
    ranked = imp.sort_values("perm_roc_drop", ascending=False)["feature"].tolist()

    depth_115 = base + THEMES["depth"]
    feat_sets["prune_bottom_40_from_115"] = ranked[: len(ranked) - 40]
    feat_sets["depth_features_positive_perm"] = [
        c for c in depth_115 if c not in THEMES["depth"]
        or imp.set_index("feature")["perm_roc_drop"].get(c, 0.0) > 0]
    for c in THEMES["depth"]:
        feat_sets[f"ablate+{c}"] = base + [c]

    by_name = {r["variant"]: r for r in records}
    families = {
        "baseline (selection seeds + confirmation)": ["baseline_110", "CONFIRM_baseline_110"],
        "base110 + depth batch (all 6 seeds)": ["batch_depth", "CONFIRM_batch_depth"],
        "prune bottom 40 -> 75 feats (all 6 seeds)":
            ["prune_bottom_40_from_115", "CONFIRM_prune_bottom_40_from_115"],
        "depth batch, positive-perm subset (all 6 seeds)":
            ["depth_features_positive_perm", "CONFIRM_depth_features_positive_perm"],
    }
    summary = {}
    for label, names in families.items():
        recs = [by_name[n] for n in names if n in by_name]
        if not recs:
            continue
        summary[label] = {
            "n_features": recs[0]["n_features"],
            "r_at_p99": pooled_stats(recs, "recall_at_p990"),
            "roc_auc_pooled": pooled_stats(recs, "roc_auc")["ALL"],
            "pr_auc_pooled": pooled_stats(recs, "pr_auc")["ALL"],
        }

    h = Harness(extra_frame=ex, features=base)
    h.results = records
    h.save(OUT)
    payload = json.loads(OUT.read_text())
    payload["worker"] = "W4 catalog feature engineering and pruning"
    payload["selection_seeds"] = [42, 1337, 2023]
    payload["confirmation_seeds"] = [7, 101, 2024]
    payload["feature_sets"] = feat_sets
    payload["depth_theme_features"] = THEMES["depth"]
    payload["permutation_importance_oof"] = imp.to_dict(orient="records")
    payload["finalist_6seed_summary"] = summary
    payload["notes"] = {
        "leakage_checks": "harness assert_features_allowed passed for every feature set; "
                          "all candidates derived only from catalog columns with -1 sentinel masking",
        "shap": "not installed; skipped",
        "caveat_pruning": "prune_bottom_40 and positive-perm subsets were selected using OOF "
                          "permutation importance, so their OOF numbers carry selection optimism; "
                          "the depth batch (115) was not feature-selected by OOF importance.",
        "negative": "the full 38-candidate set (148 features) overfits and drops TESS R@P99 to ~0.19",
    }
    OUT.write_text(json.dumps(payload, indent=2, default=float))
    print("wrote", OUT)
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
