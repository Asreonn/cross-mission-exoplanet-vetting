#!/usr/bin/env python3.12
"""Bootstrap uncertainty for final selected mission and routed results."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CASE_STUDIES = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CASE_STUDIES))

from research_extension_utils import (  # noqa: E402
    METRIC_COLUMNS,
    ensure_results,
    final_eval_predictions,
    metric_payload_from_predictions,
    selected_metric_table,
    write_markdown_table,
)


CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS = ensure_results(CASE_DIR)
RNG_SEED = 20260517


def bootstrap_frame(part: pd.DataFrame, iterations: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    n = len(part)
    y = part["target"].to_numpy()
    scores = part["score"].to_numpy()
    pred = part["prediction"].to_numpy()
    threshold = float(part["threshold"].median()) if np.isfinite(part["threshold"]).any() else np.nan
    for i in range(iterations):
        idx = rng.integers(0, n, size=n)
        metrics = metric_payload_from_predictions(y[idx], scores[idx], pred[idx], threshold)
        metrics["iteration"] = i
        rows.append(metrics)
    return pd.DataFrame(rows)


def summarize_ci(samples: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, part in samples.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(group_cols, keys))
        for metric in METRIC_COLUMNS + ["fp", "fn"]:
            if metric not in part:
                continue
            vals = pd.to_numeric(part[metric], errors="coerce").dropna()
            if vals.empty:
                continue
            rows.append(
                {
                    **base,
                    "metric": metric,
                    "mean": float(vals.mean()),
                    "std": float(vals.std(ddof=1)),
                    "ci_low_2_5": float(vals.quantile(0.025)),
                    "ci_high_97_5": float(vals.quantile(0.975)),
                    "iterations": int(len(vals)),
                }
            )
    return pd.DataFrame(rows)


def summarize_delta_ci(samples: pd.DataFrame) -> pd.DataFrame:
    rows = []
    delta_cols = [col for col in samples.columns if col.startswith("delta_")]
    for comparison, part in samples.groupby("comparison", sort=False):
        for col in delta_cols:
            vals = pd.to_numeric(part[col], errors="coerce").dropna()
            if vals.empty:
                continue
            rows.append(
                {
                    "comparison": comparison,
                    "metric": col.replace("delta_", ""),
                    "mean_delta": float(vals.mean()),
                    "std": float(vals.std(ddof=1)),
                    "ci_low_2_5": float(vals.quantile(0.025)),
                    "ci_high_97_5": float(vals.quantile(0.975)),
                    "iterations": int(len(vals)),
                }
            )
    return pd.DataFrame(rows)


def paired_delta_samples(
    left: pd.DataFrame,
    right: pd.DataFrame,
    comparison: str,
    iterations: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    merged = left[["row_index", "target", "score", "prediction"]].merge(
        right[["row_index", "score", "prediction"]],
        on="row_index",
        suffixes=("_left", "_right"),
        validate="one_to_one",
    )
    rows = []
    y = merged["target"].to_numpy()
    ls = merged["score_left"].to_numpy()
    lp = merged["prediction_left"].to_numpy()
    rs = merged["score_right"].to_numpy()
    rp = merged["prediction_right"].to_numpy()
    n = len(merged)
    for i in range(iterations):
        idx = rng.integers(0, n, size=n)
        lm = metric_payload_from_predictions(y[idx], ls[idx], lp[idx])
        rm = metric_payload_from_predictions(y[idx], rs[idx], rp[idx])
        row = {"comparison": comparison, "iteration": i, "n": n}
        for metric in METRIC_COLUMNS + ["fp", "fn"]:
            if metric in lm and metric in rm:
                row[f"delta_{metric}"] = float(lm[metric]) - float(rm[metric])
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    iterations = int(os.environ.get("BOOTSTRAP_ITERATIONS", "1000"))
    rng = np.random.default_rng(RNG_SEED)

    predictions = final_eval_predictions()
    predictions.to_csv(RESULTS / "final_eval_predictions.csv", index=False)

    point = selected_metric_table(predictions)
    point.to_csv(RESULTS / "final_point_metrics.csv", index=False)

    sample_rows = []
    for label, part in predictions.groupby("label", sort=False):
        boot = bootstrap_frame(part, iterations, rng)
        first = part.iloc[0]
        boot.insert(0, "label", label)
        boot.insert(1, "scope", first["scope"])
        boot.insert(2, "selection", first["selection"])
        boot.insert(3, "model", first["model"])
        sample_rows.append(boot)
    samples = pd.concat(sample_rows, ignore_index=True)
    samples.to_csv(RESULTS / "bootstrap_metric_samples.csv", index=False)
    ci = summarize_ci(samples, ["label", "scope", "selection", "model"])
    ci.to_csv(RESULTS / "bootstrap_metric_ci.csv", index=False)

    by_label = {label: part.copy() for label, part in predictions.groupby("label", sort=False)}
    comparisons = []
    pairs = [
        ("ROUTED_ALL / router_discovery_f2", "ALL / discovery_f2", "routed_discovery_minus_all_discovery"),
        (
            "ROUTED_ALL / router_validation_precision_guard",
            "ALL / validation_precision_guard",
            "routed_validation_minus_all_validation",
        ),
    ]
    for left_label, right_label, name in pairs:
        if left_label in by_label and right_label in by_label:
            comparisons.append(paired_delta_samples(by_label[left_label], by_label[right_label], name, iterations, rng))

    for mission in ["Kepler", "K2", "TESS"]:
        for selection in ["discovery_f2", "validation_precision_guard"]:
            mission_label = f"{mission} / {selection}"
            all_label = f"ALL / {selection}"
            if mission_label not in by_label or all_label not in by_label:
                continue
            all_subset = by_label[all_label][by_label[all_label]["source_mission"] == mission].copy()
            comparisons.append(
                paired_delta_samples(
                    by_label[mission_label],
                    all_subset,
                    f"{mission.lower()}_{selection}_minus_all_same_mission_rows",
                    iterations,
                    rng,
                )
            )

    if comparisons:
        deltas = pd.concat(comparisons, ignore_index=True)
        deltas.to_csv(RESULTS / "paired_delta_samples.csv", index=False)
        delta_ci = summarize_delta_ci(deltas)
        delta_ci.to_csv(RESULTS / "paired_delta_ci.csv", index=False)

    write_markdown_table(RESULTS / "final_statistical_uncertainty_summary.md", "Case 18 Final Statistical Uncertainty", ci)
    print(f"Saved Case 18 results to {RESULTS}")


if __name__ == "__main__":
    main()
