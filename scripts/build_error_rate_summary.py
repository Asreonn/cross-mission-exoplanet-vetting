"""Write the per-mission error rates the manuscript quotes as percentages.

Section 4.4 quotes false-negative rates by mission at three operating points.
Those rates existed only in prose: no results file held them, so the number
checker had nothing to compare them against, and a set of them survived from
the superseded Full-A10 run into a Catalog-A8 sentence unnoticed. This script
recomputes them from the canonical out-of-fold predictions and writes them
where the checker looks, so the same mistake cannot be made silently again.

    python scripts/build_error_rate_summary.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_registry import CANONICAL_RUN

REPO = Path(__file__).resolve().parent.parent
RUN = REPO / "runs" / CANONICAL_RUN / "results"
PREDICTIONS = RUN / "meta_model_oof_predictions.csv"
OUT = RUN / "false_negative_rates.csv"

SCORE = "lightgbm_meta_oof"

def global_thresholds(frame: pd.DataFrame) -> dict[str, float]:
    """The two GLOBAL thresholds the paper operates at, derived -- never hardcoded.

    A rounded literal here is not harmless: at 0.9852 one Kepler candidate falls on the
    other side of the line than at the threshold the curve actually returns, and the
    figure and the table then disagree in the first decimal. Both must come from here.
    """
    y, score = frame["target"].to_numpy(), frame[SCORE].to_numpy()
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = np.divide(2 * precision[:-1] * recall[:-1], precision[:-1] + recall[:-1],
                   out=np.zeros_like(precision[:-1]), where=(precision[:-1] + recall[:-1]) > 0)
    eligible = precision[:-1] >= 0.99
    return {
        "best_f1": float(thresholds[int(np.argmax(f1))]),
        # A single threshold applied to every mission, so per-mission precision at the
        # guard is a consequence, not a target -- on TESS it lands at 0.981, below 0.99.
        "precision_guard": float(thresholds[int(np.argmax(recall[:-1] * eligible))]),
    }


def per_mission_p99(frame: pd.DataFrame) -> list[dict]:
    """The third operating point: each mission gets its OWN threshold for precision >= 0.99.

    This is what the R@P0.99 column of the mission table reports, and it is a different
    measurement from the pooled precision guard above -- conflating the two is what §4.4
    used to do.
    """
    rows = []
    for mission in ["ALL", *sorted(frame["source_mission"].unique())]:
        subset = frame if mission == "ALL" else frame[frame["source_mission"] == mission]
        y, score = subset["target"].to_numpy(), subset[SCORE].to_numpy()
        precision, recall, thresholds = precision_recall_curve(y, score)
        eligible = precision[:-1] >= 0.99
        if not eligible.any():
            continue
        index = int(np.argmax(recall[:-1] * eligible))
        threshold = float(thresholds[index])
        rows.append(_confusion(subset, "mission_p99", threshold, mission))
    return rows


def _confusion(subset: pd.DataFrame, name: str, threshold: float, mission: str) -> dict:
    positives = subset[subset["target"] == 1]
    negatives = subset[subset["target"] == 0]
    tp = int((positives[SCORE] >= threshold).sum())
    fn = int((positives[SCORE] < threshold).sum())
    fp = int((negatives[SCORE] >= threshold).sum())
    tn = int((negatives[SCORE] < threshold).sum())
    return {
        "scope": mission,
        "operating_point": name,
        "threshold": round(threshold, 4),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "false_negative_rate": fn / (fn + tp),
        "recall": tp / (fn + tp),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "false_positive_rate": fp / (fp + tn),
    }


def main() -> int:
    frame = pd.read_csv(PREDICTIONS)
    rows = []
    for name, threshold in global_thresholds(frame).items():
        for mission in ["ALL", *sorted(frame["source_mission"].unique())]:
            subset = frame if mission == "ALL" else frame[frame["source_mission"] == mission]
            rows.append(_confusion(subset, name, threshold, mission))
    rows.extend(per_mission_p99(frame))

    table = pd.DataFrame(rows)
    table.to_csv(OUT, index=False)
    print(f"{OUT.relative_to(REPO)}")
    for row in rows:
        print(f"  {row['scope']:6s} {row['operating_point']:16s} "
              f"FNR={row['false_negative_rate']:.4f}  recall={row['recall']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
