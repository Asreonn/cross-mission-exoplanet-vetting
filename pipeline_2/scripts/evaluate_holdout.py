#!/usr/bin/env python3.12
"""evaluate_holdout.py -- one-shot evaluation on the locked held-out set.

1. `holdout_split.csv` splits the data into dev and test (host_star_id groups are
   never split; mission proportions are kept; see `make_holdout_split.py`).
2. Model and threshold selection use dev only, through an inner `GroupKFold` OOF.
3. The selected model is refit on all of dev.
4. The test set is scored once.

The dev-OOF metrics are written next to the held-out metrics; their difference
measures selection optimism.

Limitation: the agent OOF probabilities in `meta_dataset_oof.csv` were produced
with GroupKFold on the full sample, so the held-out rows are clean at the meta
layer but not at the agent layer. A fully clean held-out set requires refitting the
agents on dev only. This script measures the optimism of meta-model and threshold
selection.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    DEFAULT_EXCLUDED_META_AGENTS,
    N_FOLDS,
    PIPELINE_RESULTS_DIR,
    RANDOM_STATE,
)
from train_meta_model import build_model, feature_columns  # noqa: E402

META_OOF = PIPELINE_RESULTS_DIR / "meta_dataset_oof.csv"
HOLDOUT = PIPELINE_RESULTS_DIR / "holdout_split.csv"
OUT_METRICS = PIPELINE_RESULTS_DIR / "holdout_metrics.csv"
OUT_PREDS = PIPELINE_RESULTS_DIR / "holdout_predictions.csv"

CANDIDATES = ["logistic_meta", "lightgbm_meta", "extra_trees_meta"]


def recall_at_precision(y: np.ndarray, s: np.ndarray, floor: float = 0.99) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    p, r, _ = precision_recall_curve(y, s)
    ok = p[:-1] >= floor
    return float(np.max(r[:-1] * ok)) if ok.any() else float("nan")


def best_f1_threshold(y: np.ndarray, s: np.ndarray) -> float:
    p, r, t = precision_recall_curve(y, s)
    f1 = np.divide(
        2 * p[:-1] * r[:-1],
        p[:-1] + r[:-1],
        out=np.zeros_like(p[:-1]),
        where=(p[:-1] + r[:-1]) > 0,
    )
    return float(t[int(np.argmax(f1))])


def metrics(y: np.ndarray, s: np.ndarray, thr: float, scope: str, split: str) -> dict:
    pred = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "split": split,
        "scope": scope,
        "n": int(len(y)),
        "positives": int(y.sum()),
        "threshold": float(thr),
        "roc_auc": float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan,
        "avg_precision": float(average_precision_score(y, s))
        if len(np.unique(y)) > 1
        else np.nan,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, np.clip(s, 0, 1))),
        "recall_at_p99": recall_at_precision(y, s),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Evaluate the meta model once on the locked held-out test set."
    )
    ap.add_argument("--folds", type=int, default=N_FOLDS)
    ap.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = ap.parse_args()

    for p in (META_OOF, HOLDOUT):
        if not p.exists():
            print(f"ERROR: missing input: {p}", file=sys.stderr)
            return 1

    df = pd.read_csv(META_OOF)
    split = pd.read_csv(HOLDOUT)

    merged = df.merge(
        split[["row_position", "split"]],
        left_on="row_index",
        right_on="row_position",
        validate="one_to_one",
    )
    if len(merged) != len(df):
        print(f"ERROR: alignment failed ({len(merged)} vs {len(df)})", file=sys.stderr)
        return 1

    feats = feature_columns(merged, list(DEFAULT_EXCLUDED_META_AGENTS))
    dev = merged[merged["split"] == "dev"].reset_index(drop=True)
    test = merged[merged["split"] == "test"].reset_index(drop=True)

    # Re-check group leakage rather than trusting the split file.
    overlap = set(dev["host_star_id"]) & set(test["host_star_id"])
    if overlap:
        print(
            f"ERROR: {len(overlap)} host_star_id values in both dev and test; split is broken.",
            file=sys.stderr,
        )
        return 1

    print("=" * 78)
    print("HELD-OUT EVALUATION")
    print("=" * 78)
    print(f"\n  dev : {len(dev):5,} rows / {dev['host_star_id'].nunique():5,} hosts")
    print(
        f"  test: {len(test):5,} rows / {test['host_star_id'].nunique():5,} hosts  (not used for selection)"
    )
    print(f"  features: {len(feats)}   inner split: GroupKFold({args.folds})")

    y_dev = dev["target"].to_numpy()
    g_dev = dev["host_star_id"].astype(str)

    # --- 1) model and threshold selection on dev (inner OOF) ---
    print("\n[1/3] Model and threshold selection on dev (inner OOF)")
    dev_oof: dict[str, np.ndarray] = {}
    for name in CANDIDATES:
        oof = np.zeros(len(dev))
        for tr, te in GroupKFold(n_splits=args.folds).split(dev[feats], y_dev, g_dev):
            m = build_model(name, feats)
            m.fit(dev[feats].iloc[tr], y_dev[tr])
            oof[te] = m.predict_proba(dev[feats].iloc[te])[:, 1]
        dev_oof[name] = oof
        print(f"   {name:18s} dev-OOF AUC {roc_auc_score(y_dev, oof):.4f}")

    best_name = max(CANDIDATES, key=lambda n: roc_auc_score(y_dev, dev_oof[n]))
    best_thr = best_f1_threshold(y_dev, dev_oof[best_name])
    print(f"\n   selected: {best_name}  threshold={best_thr:.4f}  (dev only)")

    # --- 2) refit the selected model on all of dev ---
    print("\n[2/3] Refitting the selected model on dev")
    final = build_model(best_name, feats)
    final.fit(dev[feats], y_dev)

    # --- 3) score the test set once ---
    print("[3/3] Scoring the locked test set")
    y_test = test["target"].to_numpy()
    s_test = final.predict_proba(test[feats])[:, 1]

    rows = [
        metrics(y_dev, dev_oof[best_name], best_thr, "ALL", "dev_oof"),
        metrics(y_test, s_test, best_thr, "ALL", "test_holdout"),
    ]
    for mission in sorted(test["source_mission"].unique()):
        m = (test["source_mission"] == mission).to_numpy()
        if len(np.unique(y_test[m])) > 1:
            rows.append(
                metrics(y_test[m], s_test[m], best_thr, mission, "test_holdout")
            )

    out = pd.DataFrame(rows)
    out.insert(0, "model", best_name)
    out.to_csv(OUT_METRICS, index=False)

    preds = test[["row_index", "host_star_id", "source_mission", "target"]].copy()
    preds["holdout_score"] = s_test
    preds["holdout_prediction"] = (s_test >= best_thr).astype(int)
    preds.to_csv(OUT_PREDS, index=False)

    show = [
        "split",
        "scope",
        "n",
        "roc_auc",
        "avg_precision",
        "f1",
        "precision",
        "recall",
        "recall_at_p99",
    ]
    print("\n[results]")
    print(out[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    d = out[(out.split == "dev_oof") & (out.scope == "ALL")].iloc[0]
    t = out[(out.split == "test_holdout") & (out.scope == "ALL")].iloc[0]
    print("\n[selection optimism]  dev-OOF minus held-out")
    for k in ("roc_auc", "f1", "recall_at_p99"):
        print(f"   {k:14s} {d[k]:.4f} -> {t[k]:.4f}   delta = {d[k] - t[k]:+.4f}")
    print(
        "\nLimitation: the agent OOF scores were produced on the full sample, so the held-out"
    )
    print("rows are clean at the meta layer only (see the module docstring).")
    print(f"\nsaved: {OUT_METRICS.name}, {OUT_PREDS.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
