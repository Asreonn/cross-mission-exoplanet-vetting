#!/usr/bin/env python3.12
"""Mission-specific calibration study for final OOF scores."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

CASE_STUDIES = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CASE_STUDIES))

from research_extension_utils import (  # noqa: E402
    clip_prob,
    ensure_results,
    expected_calibration_error,
    final_eval_predictions,
    metric_payload_from_predictions,
    write_markdown_table,
)


CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS = ensure_results(CASE_DIR)
RANDOM_STATE = 20260517


def logit(p: np.ndarray) -> np.ndarray:
    p = clip_prob(p)
    return np.log(p / (1 - p))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def cv_splits(y: np.ndarray, folds: int = 5):
    min_class = min(np.bincount(y, minlength=2))
    n_splits = max(2, min(folds, int(min_class)))
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE).split(np.zeros(len(y)), y)


def crossfit_calibrators(y: np.ndarray, scores: np.ndarray) -> dict[str, np.ndarray]:
    y = np.asarray(y, dtype=int)
    scores = clip_prob(scores)
    calibrated = {
        "raw": scores.copy(),
        "platt_cv": np.zeros_like(scores),
        "beta_cv": np.zeros_like(scores),
        "isotonic_cv": np.zeros_like(scores),
        "temperature_cv": np.zeros_like(scores),
    }
    temps = np.linspace(0.5, 5.0, 46)
    for train_idx, val_idx in cv_splits(y):
        train_y = y[train_idx]
        train_s = scores[train_idx]
        val_s = scores[val_idx]

        platt = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")
        platt.fit(logit(train_s).reshape(-1, 1), train_y)
        calibrated["platt_cv"][val_idx] = platt.predict_proba(logit(val_s).reshape(-1, 1))[:, 1]

        beta_x = np.column_stack([np.log(clip_prob(train_s)), np.log(clip_prob(1 - train_s))])
        beta_val = np.column_stack([np.log(clip_prob(val_s)), np.log(clip_prob(1 - val_s))])
        beta = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")
        beta.fit(beta_x, train_y)
        calibrated["beta_cv"][val_idx] = beta.predict_proba(beta_val)[:, 1]

        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(train_s, train_y)
        calibrated["isotonic_cv"][val_idx] = iso.predict(val_s)

        train_logits = logit(train_s)
        best_t = min(temps, key=lambda t: log_loss(train_y, sigmoid(train_logits / t), labels=[0, 1]))
        calibrated["temperature_cv"][val_idx] = sigmoid(logit(val_s) / best_t)

    return {key: clip_prob(value) for key, value in calibrated.items()}


def calibration_curve_rows(y: np.ndarray, scores: np.ndarray, bins: int = 10) -> list[dict[str, float | int]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for idx, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (scores >= low) & (scores <= high) if high == 1.0 else (scores >= low) & (scores < high)
        if not mask.any():
            continue
        rows.append(
            {
                "bin": idx,
                "bin_low": float(low),
                "bin_high": float(high),
                "mean_predicted": float(scores[mask].mean()),
                "fraction_positive": float(y[mask].mean()),
                "n": int(mask.sum()),
            }
        )
    return rows


def main() -> None:
    predictions = final_eval_predictions()
    metric_rows = []
    curve_rows = []
    calibrated_prediction_rows = []

    for label, part in predictions.groupby("label", sort=False):
        y = part["target"].to_numpy(dtype=int)
        scores = part["score"].to_numpy(dtype=float)
        first = part.iloc[0]
        cal = crossfit_calibrators(y, scores)
        for method, probs in cal.items():
            pred = (probs >= 0.5).astype(int)
            metrics = metric_payload_from_predictions(y, probs, pred, 0.5)
            metrics.update(
                {
                    "label": label,
                    "scope": first["scope"],
                    "selection": first["selection"],
                    "model": first["model"],
                    "calibration_method": method,
                    "log_loss": float(log_loss(y, probs, labels=[0, 1])),
                    "ece": expected_calibration_error(y, probs),
                }
            )
            metric_rows.append(metrics)
            for row in calibration_curve_rows(y, probs):
                row.update(
                    {
                        "label": label,
                        "scope": first["scope"],
                        "selection": first["selection"],
                        "calibration_method": method,
                    }
                )
                curve_rows.append(row)
            if method in {"raw", "platt_cv", "isotonic_cv"}:
                tmp = part[["row_index", "source_mission", "target"]].copy()
                tmp["label"] = label
                tmp["calibration_method"] = method
                tmp["calibrated_score"] = probs
                calibrated_prediction_rows.append(tmp)

    metrics = pd.DataFrame(metric_rows)
    curves = pd.DataFrame(curve_rows)
    calibrated_preds = pd.concat(calibrated_prediction_rows, ignore_index=True)
    metrics.to_csv(RESULTS / "calibration_metrics.csv", index=False)
    curves.to_csv(RESULTS / "reliability_curve.csv", index=False)
    calibrated_preds.to_csv(RESULTS / "calibrated_prediction_samples.csv", index=False)

    best = metrics.sort_values(["label", "ece", "brier"]).groupby("label", as_index=False).head(1)
    best.to_csv(RESULTS / "best_calibration_by_label.csv", index=False)
    write_markdown_table(RESULTS / "mission_calibration_summary.md", "Case 19 Mission Calibration", best)
    print(f"Saved Case 19 results to {RESULTS}")


if __name__ == "__main__":
    main()
