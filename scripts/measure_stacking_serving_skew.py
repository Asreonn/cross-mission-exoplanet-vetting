#!/usr/bin/env python3.12
"""Measure the train/serve gap that keeps the stacked model out of the triage path.

Section 5.3 scores unresolved candidates with the deployable single model rather
than with Catalog-A8. The stated reason used to be "light curves are not reliably
available", which is not a reason at all: Catalog-A8 is catalog-only too. The real
obstacle is stacking's train/serve skew.

The meta-model is trained on OUT-OF-FOLD agent probabilities. A candidate that was
never in training can only receive FULL-FIT probabilities, from agents fitted on all
10,976 rows. Those two inputs are not drawn from the same distribution: full-fit
probabilities are partly in-sample and therefore sharper. This script measures how
far apart they are, on the rows where both exist.

    python scripts/measure_stacking_serving_skew.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_registry import CANONICAL_RUN

REPO = Path(__file__).resolve().parent.parent
OOF = REPO / "pipeline_2" / "results" / "meta_dataset_oof.csv"
FULL = REPO / "pipeline_2" / "results" / "meta_dataset_full_predictions.csv"
OUT = REPO / "runs" / CANONICAL_RUN / "results" / "stacking_serving_skew.csv"


def main() -> int:
    oof, full = pd.read_csv(OOF), pd.read_csv(FULL)
    assert (oof["target"].values == full["target"].values).all(), "row order differs"
    target = oof["target"].to_numpy()

    rows = []
    for index in range(1, 9):
        name = next(
            c for c in oof.columns
            if c.startswith(f"agent_{index}_") and c.endswith("_oof_probability")
        )
        agent = name[: -len("_oof_probability")]
        training_input = oof[name].to_numpy()
        serving_input = full[f"{agent}_full_probability"].to_numpy()
        rows.append(
            {
                "agent": agent,
                "mean_abs_shift": float(np.abs(training_input - serving_input).mean()),
                "max_abs_shift": float(np.abs(training_input - serving_input).max()),
                "auc_out_of_fold": float(roc_auc_score(target, training_input)),
                "auc_full_fit": float(roc_auc_score(target, serving_input)),
            }
        )

    table = pd.DataFrame(rows)
    table["auc_inflation"] = table["auc_full_fit"] - table["auc_out_of_fold"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    print(f"{OUT.relative_to(REPO)}")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nmean shift across agents: {table['mean_abs_shift'].mean():.4f}")
    print(f"mean AUC inflation      : {table['auc_inflation'].mean():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
