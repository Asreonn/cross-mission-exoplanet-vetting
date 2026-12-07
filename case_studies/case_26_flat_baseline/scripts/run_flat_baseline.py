#!/usr/bin/env python3.12
"""case_26 -- flat baseline: one LightGBM on the raw catalog columns, same GroupKFold.

A single-model baseline with the data and split of the agent + meta pipeline:
  - data    : processed_data/phase2_enriched.csv, raw catalog columns (40 without the
              Robovetter flags, 44 with them via --with-label-adjacent)
  - split   : GroupKFold(n_splits=N_FOLDS), groups = host_star_id (as train_meta_model.py)
  - seed    : RANDOM_STATE
  - metrics : the meta-model definitions plus recall at precision >= 0.99

Outputs in case_studies/case_26_flat_baseline/results/:
  flat_baseline_metrics.csv   pooled and per-mission metrics
  flat_baseline_oof.csv       OOF scores (used by the paired tests of case_18)
  flat_baseline_summary.md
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
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "pipeline_2" / "scripts"))
from config import (  # noqa: E402
    EXCLUDED_LABEL_ADJACENT_FEATURES,
    N_FOLDS,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
)

CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS = CASE_DIR / "results"
ARM_SUFFIX = {False: "", True: "_with_label_adjacent"}

META_COLS = ["target", "host_star_id", "source_mission"]


def recall_at_precision(
    y: np.ndarray, scores: np.ndarray, floor: float
) -> tuple[float, float]:
    """Highest recall with precision >= floor, and its threshold."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    # precision/recall have len(thresholds) + 1; the last point has no threshold.
    ok = precision[:-1] >= floor
    if not ok.any():
        return float("nan"), float("nan")
    idx = int(np.argmax(recall[:-1] * ok))
    return float(recall[idx]), float(thresholds[idx])


def markdown_table(df: pd.DataFrame) -> list[str]:
    """Markdown table without the optional `tabulate` dependency of pandas.to_markdown."""
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        cells = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def metrics_at(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (scores >= threshold).astype(int)
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y, scores)) if len(np.unique(y)) > 1 else np.nan,
        "avg_precision": float(average_precision_score(y, scores))
        if len(np.unique(y)) > 1
        else np.nan,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, scores)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Flat single-LightGBM baseline over the 44 catalog features."
    )
    ap.add_argument("--folds", type=int, default=N_FOLDS)
    ap.add_argument("--seed", type=int, default=RANDOM_STATE)
    ap.add_argument(
        "--n-jobs",
        type=int,
        default=2,
        help="parallel jobs",
    )
    ap.add_argument(
        "--with-label-adjacent",
        action="store_true",
        help=(
            "add the Robovetter flags back (Kepler only, label-adjacent); used only for the "
            "controlled leakage comparison"
        ),
    )
    args = ap.parse_args()

    df = pd.read_csv(PROCESSED_DATA_PATH, low_memory=False).reset_index(drop=True)
    # The agent stack does not read the Robovetter disposition flags, so neither does its
    # baseline. Keeping them here would let the baseline answer from the label while the
    # stack answers from the measurements, and the two would be scored as equals.
    dropped = [] if args.with_label_adjacent else EXCLUDED_LABEL_ADJACENT_FEATURES
    features = [c for c in df.columns if c not in META_COLS and c not in dropped]
    X = df[features]
    y = df["target"].to_numpy()
    groups = df["host_star_id"].astype(str)

    print("=" * 74)
    print("CASE 26: FLAT BASELINE (one LightGBM, no agents)")
    print("=" * 74)
    print(f"\n  data      : {PROCESSED_DATA_PATH.name}  ({len(df):,} rows)")
    print(f"  features  : {len(features)}  (raw catalog)")
    print(f"  flags     : {'included (control arm)' if args.with_label_adjacent else 'excluded'}"
          f"  {[c for c in EXCLUDED_LABEL_ADJACENT_FEATURES if c in df.columns]}")
    print(f"  NaN       : {int(X.isna().sum().sum())}")
    print(f"  split     : GroupKFold(n_splits={args.folds}), groups=host_star_id")
    print(f"  seed      : {args.seed}")

    oof = np.zeros(len(df), dtype=float)
    splitter = GroupKFold(n_splits=args.folds)
    for fold, (tr, te) in enumerate(splitter.split(X, y, groups), start=1):
        model = LGBMClassifier(
            n_estimators=600,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=args.seed,
            n_jobs=args.n_jobs,
            verbose=-1,
        )
        model.fit(X.iloc[tr], y[tr])
        oof[te] = model.predict_proba(X.iloc[te])[:, 1]
        print(f"    fold {fold}/{args.folds}  train={len(tr):5d}  test={len(te):5d}")

    # Threshold: best F1 on the OOF scores (as for the meta-model).
    prec, rec, thr = precision_recall_curve(y, oof)
    f1s = np.divide(
        2 * prec[:-1] * rec[:-1],
        prec[:-1] + rec[:-1],
        out=np.zeros_like(prec[:-1]),
        where=(prec[:-1] + rec[:-1]) > 0,
    )
    best_thr = float(thr[int(np.argmax(f1s))])

    rows = []
    overall = metrics_at(y, oof, best_thr)
    r99, t99 = recall_at_precision(y, oof, 0.99)
    overall.update({"scope": "ALL", "recall_at_p99": r99, "threshold_p99": t99})
    rows.append(overall)

    for mission in sorted(df["source_mission"].unique()):
        m = (df["source_mission"] == mission).to_numpy()
        if len(np.unique(y[m])) < 2:
            continue
        mm = metrics_at(y[m], oof[m], best_thr)
        r, t = recall_at_precision(y[m], oof[m], 0.99)
        mm.update({"scope": mission, "recall_at_p99": r, "threshold_p99": t})
        rows.append(mm)

    out = pd.DataFrame(rows)
    cols = [
        "scope",
        "n",
        "positives",
        "threshold",
        "roc_auc",
        "avg_precision",
        "f1",
        "precision",
        "recall",
        "brier",
        "recall_at_p99",
        "threshold_p99",
    ]
    out = out[cols]

    RESULTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS / f"flat_baseline_metrics{ARM_SUFFIX[args.with_label_adjacent]}.csv", index=False)

    preds = df[["host_star_id", "source_mission", "target"]].copy()
    preds.insert(0, "row_position", df.index)
    preds["flat_baseline_oof"] = oof
    preds.to_csv(RESULTS / f"flat_baseline_oof{ARM_SUFFIX[args.with_label_adjacent]}.csv", index=False)

    print("\n[results]")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    lines = [
        "# Case 26: flat baseline (one LightGBM on the raw catalog columns)",
        "",
        f"- Data: `{PROCESSED_DATA_PATH.name}`, {len(df):,} rows x {len(features)} features",
        f"- Split: `GroupKFold(n_splits={args.folds})`, `groups=host_star_id` (as the meta-model)",
        f"- Seed: {args.seed}",
        "",
        "## Results",
        "",
        *markdown_table(out),
        "",
        "The baseline runs without the agent layer; compare with `pipeline_2/results/meta_model_metrics.csv`.",
        "",
    ]
    (RESULTS / f"flat_baseline_summary{ARM_SUFFIX[args.with_label_adjacent]}.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(f"\nsaved: {RESULTS.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
