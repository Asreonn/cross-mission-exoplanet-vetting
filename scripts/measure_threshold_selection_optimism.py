#!/usr/bin/env python3.12
"""How much of the reported F1 comes from choosing the threshold on the same data.

Model-family selection in this project is nested (§3.4): each outer fold picks its own
meta-model family on its own training part. The operating THRESHOLD is not nested -- it
is the value that maximizes F1 over the full out-of-fold score vector, and the same
vector is then scored at that threshold. ROC-AUC and Brier are threshold-free and are
unaffected, but F1, the confusion matrix and R@P0.99 are not.

This script measures the size of that optimism instead of leaving it as a caveat. The
fold structure is rebuilt exactly as the pipeline builds it -- GroupKFold(5) over
host_star_id -- and for each fold the threshold is chosen on the OTHER four folds and
applied to the held-out one. Pooling those cross-fitted predictions gives the F1 to
compare against the reported one.

    python scripts/measure_threshold_selection_optimism.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.model_selection import GroupKFold

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_registry import CANONICAL_RUN

REPO = Path(__file__).resolve().parent.parent
PREDICTIONS = REPO / "runs" / CANONICAL_RUN / "results" / "meta_model_oof_predictions.csv"
OUT = REPO / "runs" / CANONICAL_RUN / "results" / "threshold_selection_optimism.csv"

SCORE = "lightgbm_meta_oof"
FOLDS = 5


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = np.divide(2 * precision[:-1] * recall[:-1], precision[:-1] + recall[:-1],
                   out=np.zeros_like(precision[:-1]), where=(precision[:-1] + recall[:-1]) > 0)
    return float(thresholds[int(np.argmax(f1))])


def recall_at_p99(y: np.ndarray, score: np.ndarray) -> float:
    precision, recall, _ = precision_recall_curve(y, score)
    eligible = precision[:-1] >= 0.99
    return float(np.max(recall[:-1] * eligible)) if eligible.any() else 0.0


def main() -> int:
    frame = pd.read_csv(PREDICTIONS)
    y = frame["target"].to_numpy()
    score = frame[SCORE].to_numpy()
    groups = frame["host_star_id"].astype(str).to_numpy()

    reported_threshold = best_f1_threshold(y, score)
    reported = f1_score(y, (score >= reported_threshold).astype(int))

    crossfit = np.zeros(len(y), dtype=int)
    fold_thresholds = []
    for train_index, test_index in GroupKFold(n_splits=FOLDS).split(score, y, groups):
        threshold = best_f1_threshold(y[train_index], score[train_index])
        fold_thresholds.append(threshold)
        crossfit[test_index] = (score[test_index] >= threshold).astype(int)
    crossfit_f1 = f1_score(y, crossfit)

    rows = [
        {"quantity": "f1_threshold_chosen_on_all_oof", "value": reported,
         "threshold": reported_threshold},
        {"quantity": "f1_threshold_chosen_out_of_fold", "value": crossfit_f1,
         "threshold": float(np.mean(fold_thresholds))},
        {"quantity": "optimism", "value": reported - crossfit_f1, "threshold": float("nan")},
        {"quantity": "lowest_fold_threshold", "value": float(np.min(fold_thresholds)),
         "threshold": float(np.min(fold_thresholds))},
        {"quantity": "highest_fold_threshold", "value": float(np.max(fold_thresholds)),
         "threshold": float(np.max(fold_thresholds))},
        {"quantity": "threshold_spread_across_folds", "value": float(np.ptp(fold_thresholds)),
         "threshold": float("nan")},
        {"quantity": "roc_auc_threshold_free", "value": float(
            __import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(y, score)),
         "threshold": float("nan")},
        {"quantity": "recall_at_p99_threshold_free_curve", "value": recall_at_p99(y, score),
         "threshold": float("nan")},
    ]
    table = pd.DataFrame(rows)
    table.to_csv(OUT, index=False)
    print(f"{OUT.relative_to(REPO)}")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nper-fold thresholds:", ", ".join(f"{t:.4f}" for t in fold_thresholds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
