#!/usr/bin/env python3.12
"""run_feature_group_ablation.py -- agent-contribution ablation by feature group.

The meta-model is trained on separate feature groups to isolate the marginal value of each:

  (a0) catalog columns only        -- no agents, no engineered features
  (a)  engineered features only    -- no agents
  (b)  agent probabilities only    -- no raw features
  (c)  agents plus engineered      -- the meta-model input

The case_26 flat baseline (raw catalog columns) is reported as a reference. Every arm uses
the same LightGBM, the same `GroupKFold(host_star_id)` and the same seed; only the feature
group changes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "pipeline_2" / "scripts"))
from config import N_FOLDS, RANDOM_STATE  # noqa: E402

CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS = CASE_DIR / "results"
META_OOF = REPO_ROOT / "pipeline_2" / "results" / "meta_dataset_oof.csv"
FLAT_METRICS = (
    REPO_ROOT
    / "case_studies"
    / "case_26_flat_baseline"
    / "results"
    / "flat_baseline_metrics.csv"
)

ID_COLS = ["row_index", "host_star_id", "source_mission", "target"]


def recall_at_precision(y: np.ndarray, s: np.ndarray, floor: float = 0.99) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    p, r, _ = precision_recall_curve(y, s)
    ok = p[:-1] >= floor
    return float(np.max(r[:-1] * ok)) if ok.any() else float("nan")


def oof_scores(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: pd.Series,
    folds: int,
    seed: int,
    n_jobs: int,
) -> np.ndarray:
    oof = np.zeros(len(X), dtype=float)
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        m = LGBMClassifier(
            n_estimators=600,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
        )
        m.fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    return oof


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Feature-group ablation: engineered vs agents vs both."
    )
    ap.add_argument("--folds", type=int, default=N_FOLDS)
    ap.add_argument("--seed", type=int, default=RANDOM_STATE)
    ap.add_argument("--n-jobs", type=int, default=2)
    args = ap.parse_args()

    if not META_OOF.exists():
        print(
            f"ERROR: {META_OOF} not found; run pipeline_2 first.", file=sys.stderr
        )
        return 1

    df = pd.read_csv(META_OOF)
    y = df["target"].to_numpy()
    groups = df["host_star_id"].astype(str)

    agent_cols = [c for c in df.columns if c.endswith("_oof_probability")]
    eng_cols = [c for c in df.columns if c not in ID_COLS and c not in agent_cols]
    # Eight of the "engineered" columns are monotone transforms of the A6 and A8
    # probabilities (uncertainty, gating, veto risk). An arm that keeps them is not
    # agent-free, so we separate them out and run a genuinely catalog-only arm too.
    # "_oof_" is the discriminator: the six agent_*_evidence/risk columns without it
    # are computed from raw catalog flags and carry no model output.
    derived_cols = [c for c in eng_cols if c.startswith("agent_") and "_oof_" in c]
    catalog_cols = [c for c in eng_cols if c not in derived_cols]

    arms = {
        "a0_catalog_only": catalog_cols,
        "a_engineered_only": eng_cols,
        "b_agents_only": agent_cols,
        "b2_agents_plus_derived": agent_cols + derived_cols,
        "c_agents_plus_engineered": agent_cols + eng_cols,
    }

    print("=" * 78)
    print("CASE 07: AGENT-CONTRIBUTION ABLATION")
    print("=" * 78)
    print(
        f"\n  rows: {len(df):,}   split: GroupKFold({args.folds}) host_star_id   seed: {args.seed}"
    )
    for name, cols in arms.items():
        print(f"  {name:26s} {len(cols):3d} features")

    rows = []
    for name, cols in arms.items():
        s = oof_scores(df[cols], y, groups, args.folds, args.seed, args.n_jobs)
        p, r, thr = precision_recall_curve(y, s)
        f1s = np.divide(
            2 * p[:-1] * r[:-1],
            p[:-1] + r[:-1],
            out=np.zeros_like(p[:-1]),
            where=(p[:-1] + r[:-1]) > 0,
        )
        best_thr = float(thr[int(np.argmax(f1s))])
        rows.append(
            {
                "arm": name,
                "n_features": len(cols),
                "roc_auc": float(roc_auc_score(y, s)),
                "avg_precision": float(average_precision_score(y, s)),
                "f1": float(f1_score(y, (s >= best_thr).astype(int))),
                "accuracy": float(((s >= best_thr).astype(int) == y).mean()),
                "recall_at_p99": recall_at_precision(y, s, 0.99),
            }
        )
        print(f"    done {name}")

    out = pd.DataFrame(rows)

    # Reference: flat baseline on the raw catalog columns.
    if FLAT_METRICS.exists():
        f = pd.read_csv(FLAT_METRICS)
        f = f[f["scope"] == "ALL"].iloc[0]
        out = pd.concat(
            [
                out,
                pd.DataFrame(
                    [
                        {
                            "arm": "ref_flat_baseline",
                            "n_features": int(f["n_features"]) if "n_features" in f else 40,
                            "roc_auc": f["roc_auc"],
                            "avg_precision": f["avg_precision"],
                            "f1": f["f1"],
                            "accuracy": np.nan,
                            "recall_at_p99": f["recall_at_p99"],
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

    RESULTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS / "feature_group_ablation.csv", index=False)

    print("\n[results]")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    a = out.set_index("arm")
    both, agents_only = (
        a.loc["c_agents_plus_engineered", "roc_auc"],
        a.loc["b_agents_only", "roc_auc"],
    )
    eng_only = a.loc["a_engineered_only", "roc_auc"]
    catalog_only = a.loc["a0_catalog_only", "roc_auc"]
    print("\n[summary]")
    print(f"  marginal contribution of agent scores  (c - a) : {both - eng_only:+.4f} AUC")
    print(f"  total contribution of the agent layer (c - a0): {both - catalog_only:+.4f} AUC")
    print(f"  catalog-only base                     (a0)    : {catalog_only:.4f} AUC / "
          f"{a.loc['a0_catalog_only', 'n_features']:.0f} features")
    print(
        f"  marginal contribution of engineered  (c - b) : {both - agents_only:+.4f} AUC"
    )
    print(
        f"  agent scores only                     (b)    : {agents_only:.4f} AUC / {a.loc['b_agents_only', 'n_features']:.0f} features"
    )
    if "ref_flat_baseline" in a.index:
        flat = a.loc["ref_flat_baseline", "roc_auc"]
        n_flat = float(a.loc["ref_flat_baseline", "n_features"])
        n_agents = float(a.loc["b_agents_only", "n_features"])
        print(f"  flat baseline ({n_flat:.0f} raw features)              : {flat:.4f} AUC")
        print(
            f"  (b) - flat baseline: {agents_only - flat:+.4f} AUC, {n_agents:.0f} vs {n_flat:.0f} features "
            f"({n_flat / n_agents:.1f}x fewer inputs)"
        )

    lines = [
        "# Case 07: agent-contribution ablation",
        "",
        f"GroupKFold({args.folds}) / host_star_id / seed {args.seed}; the same LightGBM in every arm.",
        "",
        "| " + " | ".join(out.columns) + " |",
        "| " + " | ".join(["---"] * len(out.columns)) + " |",
    ]
    for _, r in out.iterrows():
        lines.append(
            "| "
            + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r)
            + " |"
        )
    (RESULTS / "feature_group_ablation.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(
        f"\nsaved: {(RESULTS / 'feature_group_ablation.csv').relative_to(REPO_ROOT)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
