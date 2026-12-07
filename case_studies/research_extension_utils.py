#!/usr/bin/env python3.12
"""Shared helpers for final research-extension case studies."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CASE17 = REPO_ROOT / "case_studies" / "case_17_mission_specific_meta" / "results_comprehensive"
PIPELINE2 = REPO_ROOT / "pipeline_2"
PHASE3 = REPO_ROOT / "processed_data" / "phase3_final.csv"
FINAL_RESULTS = CASE17 / "final_comprehensive_results.csv"
FINAL_OOF = CASE17 / "mission_specific_oof_predictions.csv"
ROUTER_PREDS = CASE17 / "mission_specific_router_predictions.csv"
META_DATASET = PIPELINE2 / "results" / "meta_dataset_oof.csv"

METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1", "roc_auc", "avg_precision", "brier", "ece"]


def ensure_results(case_dir: Path) -> Path:
    results = case_dir / "results"
    results.mkdir(parents=True, exist_ok=True)
    (case_dir / "scripts").mkdir(parents=True, exist_ok=True)
    return results


def clip_prob(values: Iterable[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return np.clip(arr, 1e-6, 1 - 1e-6)


def expected_calibration_error(y_true: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=int)
    scores = clip_prob(scores)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        if high == 1.0:
            mask = (scores >= low) & (scores <= high)
        else:
            mask = (scores >= low) & (scores < high)
        if not mask.any():
            continue
        ece += float(mask.mean() * abs(scores[mask].mean() - y_true[mask].mean()))
    return ece


def metric_payload(y_true: Iterable[int], scores: Iterable[float], threshold: float) -> dict[str, float | int]:
    y = np.asarray(y_true, dtype=int)
    s = clip_prob(scores)
    pred = (s >= float(threshold)).astype(int)
    return metric_payload_from_predictions(y, s, pred, threshold)


def metric_payload_from_predictions(
    y_true: Iterable[int],
    scores: Iterable[float],
    predictions: Iterable[int],
    threshold: float | None = None,
) -> dict[str, float | int]:
    y = np.asarray(y_true, dtype=int)
    s = clip_prob(scores)
    pred = np.asarray(predictions, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    payload: dict[str, float | int] = {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "negatives": int((1 - y).sum()),
        "threshold": float(threshold) if threshold is not None and np.isfinite(threshold) else math.nan,
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "avg_precision": float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else math.nan,
        "roc_auc": float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else math.nan,
        "brier": float(brier_score_loss(y, s)),
        "ece": expected_calibration_error(y, s),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return payload


def final_eval_predictions() -> pd.DataFrame:
    """Return one long table with all selected final OOF/routed predictions."""
    final = pd.read_csv(FINAL_RESULTS)
    oof = pd.read_csv(FINAL_OOF)
    router = pd.read_csv(ROUTER_PREDS)
    rows: list[pd.DataFrame] = []

    for _, spec in final.iterrows():
        scope = str(spec["scope"])
        selection = str(spec["selection"])
        model = str(spec["model"])
        threshold_raw = spec["threshold"]
        if scope == "ROUTED_ALL":
            subset = router[router["selection"] == selection].copy()
            if subset.empty:
                continue
            threshold = np.nan
            score_col = "routed_score"
            out = subset[
                ["row_index", "host_star_id", "source_mission", "target", "routed_score", "routed_threshold", "routed_prediction"]
            ].copy()
            out = out.rename(
                columns={
                    "routed_score": "score",
                    "routed_threshold": "threshold",
                    "routed_prediction": "prediction",
                }
            )
        else:
            subset = oof[oof["trained_scope"] == scope].copy()
            score_col = f"{model}_oof"
            if score_col not in subset.columns:
                continue
            threshold = float(threshold_raw)
            out = subset[["row_index", "host_star_id", "source_mission", "target", score_col]].copy()
            out = out.rename(columns={score_col: "score"})
            out["threshold"] = threshold
            out["prediction"] = (out["score"] >= threshold).astype(int)

        out["scope"] = scope
        out["selection"] = selection
        out["model"] = model
        out["strategy"] = str(spec["strategy"])
        out["label"] = scope + " / " + selection
        if scope != "ROUTED_ALL":
            out["threshold"] = threshold
            out["prediction"] = (out["score"] >= threshold).astype(int)
        out["score_source"] = score_col
        rows.append(out)

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def selected_metric_table(predictions: pd.DataFrame | None = None) -> pd.DataFrame:
    if predictions is None:
        predictions = final_eval_predictions()
    rows = []
    for label, part in predictions.groupby("label", sort=False):
        first = part.iloc[0]
        threshold = float(part["threshold"].median()) if np.isfinite(part["threshold"]).any() else 0.5
        metrics = metric_payload_from_predictions(part["target"], part["score"], part["prediction"], threshold)
        metrics.update(
            {
                "label": label,
                "scope": first["scope"],
                "selection": first["selection"],
                "model": first["model"],
                "strategy": first["strategy"],
            }
        )
        rows.append(metrics)
    return pd.DataFrame(rows)


def write_markdown_table(path: Path, title: str, df: pd.DataFrame, max_rows: int = 80) -> None:
    lines = [f"# {title}", ""]
    if df.empty:
        lines.append("No rows generated.")
    else:
        display = df.head(max_rows).copy()
        columns = list(display.columns)
        lines.append("| " + " | ".join(map(str, columns)) + " |")
        lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
        for _, row in display.iterrows():
            values = []
            for col in columns:
                value = row[col]
                if isinstance(value, float):
                    values.append(f"{value:.6f}")
                else:
                    values.append(str(value).replace("\n", " "))
            lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def numeric_feature_frame(df: pd.DataFrame, drop: set[str] | None = None) -> pd.DataFrame:
    drop = drop or set()
    out = df.select_dtypes(include=[np.number]).copy()
    out = out.drop(columns=[c for c in drop if c in out.columns], errors="ignore")
    out = out.replace([np.inf, -np.inf], np.nan)
    for col in out.columns:
        if out[col].isna().any():
            out[col] = out[col].fillna(out[col].median())
    return out
