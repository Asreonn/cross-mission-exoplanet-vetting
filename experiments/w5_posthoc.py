#!/usr/bin/env python3
"""W5 post-hoc: subset/geometric blends from saved OOF vectors (no refits)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "harness"))
from harness import Harness, evaluate, MISSIONS  # noqa: E402

SEEDS = (42, 1337, 2023)
REPORT = REPO / "experiments" / "reports" / "w5_diverse_ensemble.json"


def record_from_vectors(h, name, vectors, note):
    per_seed = [evaluate(h.frame, v, with_ci=False) for v in vectors]
    mean_vector = np.mean(vectors, axis=0)
    rec = {"variant": name, "note": note, "n_features": len(h.feature_names),
           "seeds": list(SEEDS), "metrics_mean_vector": evaluate(h.frame, mean_vector, with_ci=True),
           "per_seed": per_seed, "seed_spread": {}}
    for scope in ("ALL", *MISSIONS):
        for metric in ("roc_auc", "pr_auc", "recall_at_p990"):
            vals = [row[metric] for run in per_seed for row in run
                    if row["scope"] == scope and not np.isnan(row.get(metric, np.nan))]
            if vals:
                rec["seed_spread"][f"{scope}.{metric}"] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "min": float(np.min(vals)), "max": float(np.max(vals))}
    return rec


def main():
    z = np.load(REPO / "experiments" / "w5_oof_vectors.npz", allow_pickle=True)
    names = list(z["names"])
    raw = z["vectors"].reshape(len(names), len(SEEDS), -1)
    V = {n: raw[i] for i, n in enumerate(names)}
    h = Harness()

    combos = {
        "blend3_lgbm_xgb_cat": ["lgbm_leaves31", "xgb_default", "cat_default"],
        "blend2_lgbm_xgb": ["lgbm_leaves31", "xgb_default"],
        "blend3_lgbm_cat_et": ["lgbm_leaves31", "cat_default", "et_leaf1"],
    }
    records = [record_from_vectors(h, n, [np.mean([V[m][s] for m in members], axis=0)
                                          for s in range(len(SEEDS))],
                                   "unweighted mean of " + ",".join(members))
               for n, members in combos.items()]
    geo = record_from_vectors(h, "blend4_geomean",
                              [np.exp(np.mean([np.log(np.clip(V[m][s], 1e-9, 1)) for m in names], axis=0))
                               for s in range(len(SEEDS))],
                              "geometric mean of 4 learner OOF scores")
    records.append(geo)

    data = json.loads(REPORT.read_text())
    existing = {r["variant"] for r in data["results"]}
    for r in records:
        if r["variant"] not in existing:
            data["results"].append(r)
    REPORT.write_text(json.dumps(data, indent=2, default=float))
    for r in records:
        ss = r["seed_spread"]
        print("%-24s R99seedmean=%.4f(std%.4f) allvec=%.4f | Kep=%.4f K2=%.4f TESS=%.4f(std%.4f) | AUC=%.4f PR=%.4f"
              % (r["variant"], ss["ALL.recall_at_p990"]["mean"], ss["ALL.recall_at_p990"]["std"],
                 next(x for x in r["metrics_mean_vector"] if x["scope"] == "ALL")["recall_at_p990"],
                 ss["Kepler.recall_at_p990"]["mean"], ss["K2.recall_at_p990"]["mean"],
                 ss["TESS.recall_at_p990"]["mean"], ss["TESS.recall_at_p990"]["std"],
                 ss["ALL.roc_auc"]["mean"], ss["ALL.pr_auc"]["mean"]))
    print("appended", len(records), "post-hoc blends")


if __name__ == "__main__":
    main()