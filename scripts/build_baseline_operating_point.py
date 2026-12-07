#!/usr/bin/env python3.12
"""Compare every catalog-only model at each mission's own P = 0.99 operating point.

§4.2 reported only the POOLED R@P0.99 of the flat 44-feature baseline against the agent
stack (0.7574 vs 0.7132) and dismissed the gap as noise. The per-mission breakdown was
never computed, and it does not say the same thing: on TESS the flat baseline recovers
roughly three times as many planets at P >= 0.99 as the agent stack does. That matters
twice over -- it is the operating point the paper calls the operationally meaningful one,
and it is the baseline against which §4.5 measures what light curves add.

Both score vectors are out-of-fold under the same GroupKFold(5) over host_star_id with the
same seed, so the comparison is like-for-like.

    python scripts/build_baseline_operating_point.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_registry import CANONICAL_RUN

REPO = Path(__file__).resolve().parent.parent
RUN = REPO / "runs" / CANONICAL_RUN / "results"
A8 = RUN / "meta_model_oof_predictions.csv"
FLAT = REPO / "case_studies" / "case_26_flat_baseline" / "results" / "flat_baseline_oof.csv"
OUT = RUN / "baseline_operating_point.csv"

A8_SCORE = "lightgbm_meta_oof"
FLAT_SCORE = "flat_baseline_oof"


def recall_at_p99(y: np.ndarray, score: np.ndarray) -> tuple[float, float, int]:
    """Recall, threshold and recovered-planet count at precision >= 0.99."""
    precision, recall, thresholds = precision_recall_curve(y, score)
    eligible = precision[:-1] >= 0.99
    if not eligible.any():
        return 0.0, float("nan"), 0
    index = int(np.argmax(recall[:-1] * eligible))
    threshold = float(thresholds[index])
    return float(recall[index]), threshold, int(((score >= threshold) & (y == 1)).sum())


def main() -> int:
    a8, flat = pd.read_csv(A8), pd.read_csv(FLAT)
    assert (a8["target"].values == flat["target"].values).all(), "row order differs"
    y = a8["target"].to_numpy()
    mission = a8["source_mission"].to_numpy()

    rows = []
    for scope in ["ALL", "Kepler", "K2", "TESS"]:
        mask = np.ones(len(y), bool) if scope == "ALL" else (mission == scope)
        for name, score in (("Catalog-A8", a8[A8_SCORE].to_numpy()),
                            ("Flat-44", flat[FLAT_SCORE].to_numpy())):
            recall, threshold, recovered = recall_at_p99(y[mask], score[mask])
            rows.append(
                {
                    "scope": scope,
                    "model": name,
                    "n": int(mask.sum()),
                    "n_positive": int(y[mask].sum()),
                    "roc_auc": float(roc_auc_score(y[mask], score[mask])),
                    "recall_at_p99": recall,
                    "threshold_p99": threshold,
                    "planets_recovered_at_p99": recovered,
                }
            )

    table = pd.DataFrame(rows)
    table.to_csv(OUT, index=False)
    print(f"{OUT.relative_to(REPO)}")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n[per-mission R@P0.99, Flat-44 minus Catalog-A8]")
    pivot = table.pivot(index="scope", columns="model", values="recall_at_p99")
    for scope in ["ALL", "Kepler", "K2", "TESS"]:
        gap = pivot.loc[scope, "Flat-44"] - pivot.loc[scope, "Catalog-A8"]
        print(f"  {scope:7s} {gap:+.4f}   ({'flat ahead' if gap > 0 else 'stack ahead'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
