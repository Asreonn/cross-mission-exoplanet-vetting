#!/usr/bin/env python3.12
"""Measure how calibrated the agent outputs and the meta-model output actually are.

The manuscript used to call every agent output a "calibrated probability". No
post-hoc calibration step exists anywhere in the pipeline, and the agents are fitted
with balanced class weights, which shifts their probabilities away from the base rate
by construction. This script measures the gap so §3.2 can state the situation in
numbers instead of an adjective: the agent outputs are class-balanced scores, the
meta-model output is the calibrated one, and nothing is post-hoc corrected.

    python scripts/build_calibration_summary.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_registry import CANONICAL_RUN

REPO = Path(__file__).resolve().parent.parent
AGENTS = REPO / "pipeline_2" / "results" / "meta_dataset_oof.csv"
META = REPO / "runs" / CANONICAL_RUN / "results" / "meta_model_oof_predictions.csv"
OUT = REPO / "runs" / CANONICAL_RUN / "results" / "calibration_summary.csv"

META_SCORE = "lightgbm_meta_oof"  # overridden below by whatever the nested loop selected
BINS = 10


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = BINS) -> float:
    """Equal-width binning, the standard reliability-diagram summary."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for index in range(bins):
        upper = p <= 1.0 if index == bins - 1 else p < edges[index + 1]
        mask = (p >= edges[index]) & upper
        if mask.any():
            total += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(total)


def row(name: str, y: np.ndarray, p: np.ndarray, scope: str = "ALL") -> dict:
    return {
        "output": name,
        "scope": scope,
        "n": int(len(y)),
        "brier": float(brier_score_loss(y, p)),
        "expected_calibration_error": expected_calibration_error(y, p),
        "mean_probability": float(p.mean()),
        "base_rate": float(y.mean()),
        "mean_minus_base_rate": float(p.mean() - y.mean()),
    }


def main() -> int:
    agents = pd.read_csv(AGENTS)
    y = agents["target"].to_numpy()
    rows = [
        row(column[: -len("_oof_probability")], y, agents[column].to_numpy())
        for column in agents.columns
        if column.endswith("_oof_probability")
    ]

    meta = pd.read_csv(META)
    score_column = META_SCORE if META_SCORE in meta.columns else next(
        c for c in meta.columns if c.endswith("_meta_oof")
    )
    globals()["META_SCORE"] = score_column
    rows.append(row("meta_lightgbm", meta["target"].to_numpy(), meta[score_column].to_numpy()))

    # A pooled Brier score averages three very differently calibrated populations. The mission
    # where the model is least usable is also the one the pooled figure flatters most, so the
    # breakdown is reported alongside it rather than left to be discovered.
    if "source_mission" in meta.columns:
        for mission in sorted(meta["source_mission"].dropna().unique()):
            block = meta[meta["source_mission"] == mission]
            if block["target"].nunique() < 2:
                continue
            rows.append(row("meta_lightgbm", block["target"].to_numpy(),
                            block[META_SCORE].to_numpy(), scope=str(mission)))
    if "source_mission" in agents.columns:
        for column in [c for c in agents.columns if c.endswith("_oof_probability")]:
            for mission in sorted(agents["source_mission"].dropna().unique()):
                block = agents[agents["source_mission"] == mission]
                if block["target"].nunique() < 2:
                    continue
                rows.append(row(column[: -len("_oof_probability")],
                                block["target"].to_numpy(), block[column].to_numpy(),
                                scope=str(mission)))

    table = pd.DataFrame(rows)
    table.to_csv(OUT, index=False)
    print(f"{OUT.relative_to(REPO)}")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
