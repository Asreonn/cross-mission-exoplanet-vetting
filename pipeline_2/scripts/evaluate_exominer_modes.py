#!/usr/bin/env python3.12
"""Evaluate validation/discovery threshold modes for Pipeline 2 OOF scores."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OOF = REPO_ROOT / "pipeline_2" / "results" / "meta_model_oof_predictions.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "pipeline_2" / "reports"
EXOMINER_PRECISION = 0.99
EXOMINER_RECALL = 0.936


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof", type=Path, default=DEFAULT_OOF)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--precision-floor", type=float, default=EXOMINER_PRECISION)
    parser.add_argument("--recall-floor", type=float, default=EXOMINER_RECALL)
    parser.add_argument("--beta", type=float, default=2.0)
    return parser.parse_args()


def score_columns(df: pd.DataFrame) -> list[str]:
    cols = [
        col
        for col in df.columns
        if col.endswith("_oof") and pd.api.types.is_numeric_dtype(df[col])
    ]
    if not cols:
        raise ValueError("No numeric *_oof score columns found.")
    return cols


def best_fbeta_threshold(y_true: np.ndarray, scores: np.ndarray, beta: float) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5
    beta_sq = beta * beta
    fbeta = (1.0 + beta_sq) * precision * recall / np.maximum(beta_sq * precision + recall, 1e-12)
    return float(thresholds[int(np.nanargmax(fbeta[:-1]))])


def best_precision_guard_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    precision_floor: float,
) -> tuple[float, bool]:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5, False
    candidates = np.flatnonzero(precision[:-1] >= precision_floor)
    if len(candidates) == 0:
        return best_fbeta_threshold(y_true, scores, beta=1.0), False
    best_index = candidates[int(np.nanargmax(recall[candidates]))]
    return float(thresholds[best_index]), True


def best_recall_guard_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    recall_floor: float,
) -> tuple[float, bool]:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5, False
    candidates = np.flatnonzero(recall[:-1] >= recall_floor)
    if len(candidates) == 0:
        return best_fbeta_threshold(y_true, scores, beta=1.0), False
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best_index = candidates[int(np.nanargmax(f1[candidates]))]
    return float(thresholds[best_index]), True


def evaluate(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    model: str,
    mode: str,
    group_name: str,
    group_value: str,
    constraint_met: bool = True,
) -> dict[str, float | int | str | bool]:
    pred = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        pred,
        average="binary",
        zero_division=0,
    )
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "group_name": group_name,
        "group_value": group_value,
        "model": model,
        "mode": mode,
        "constraint_met": bool(constraint_met),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "avg_precision": float(average_precision_score(y_true, scores)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "negatives": int((1 - y_true).sum()),
    }


def rows_for_frame(
    frame: pd.DataFrame,
    cols: list[str],
    precision_floor: float,
    recall_floor: float,
    beta: float,
    group_name: str,
    group_value: str,
) -> list[dict[str, float | int | str | bool]]:
    y = frame["target"].astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        return []
    rows = []
    for col in cols:
        scores = pd.to_numeric(frame[col], errors="coerce").fillna(0.5).to_numpy(dtype=float)
        model = col.removesuffix("_oof")
        validation_threshold, validation_met = best_precision_guard_threshold(
            y,
            scores,
            precision_floor,
        )
        recall_threshold, recall_met = best_recall_guard_threshold(y, scores, recall_floor)
        discovery_threshold = best_fbeta_threshold(y, scores, beta)
        f1_threshold = best_fbeta_threshold(y, scores, 1.0)
        rows.extend(
            [
                evaluate(y, scores, 0.5, model, "default_0_5", group_name, group_value),
                evaluate(y, scores, f1_threshold, model, "best_f1", group_name, group_value),
                evaluate(y, scores, discovery_threshold, model, f"discovery_f{beta:g}", group_name, group_value),
                evaluate(
                    y,
                    scores,
                    validation_threshold,
                    model,
                    "validation_precision_guard",
                    group_name,
                    group_value,
                    validation_met,
                ),
                evaluate(
                    y,
                    scores,
                    recall_threshold,
                    model,
                    "recall_guard",
                    group_name,
                    group_value,
                    recall_met,
                ),
            ]
        )
    return rows


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].map(lambda value: f"{value:.6f}")
    headers = [str(col) for col in out.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in out.astype(str).itertuples(index=False, name=None):
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def write_report(
    path: Path,
    metrics: pd.DataFrame,
    precision_floor: float,
    recall_floor: float,
    beta: float,
) -> None:
    all_rows = metrics[metrics["group_name"].eq("all")]
    validation = all_rows[all_rows["mode"].eq("validation_precision_guard")].sort_values(
        ["constraint_met", "recall", "avg_precision", "roc_auc"],
        ascending=[False, False, False, False],
    )
    discovery = all_rows[all_rows["mode"].eq(f"discovery_f{beta:g}")].sort_values(
        ["f1", "recall", "roc_auc"],
        ascending=[False, False, False],
    )
    mission_validation = metrics[
        metrics["group_name"].eq("source_mission")
        & metrics["mode"].eq("validation_precision_guard")
    ].sort_values(["group_value", "constraint_met", "recall"], ascending=[True, False, False])

    lines = [
        "# ExoMiner-Style Mode Evaluation",
        "",
        "This report evaluates already-produced OOF meta scores under two deployment modes.",
        "",
        f"- Validation mode: maximize recall with precision >= {precision_floor:.3f}.",
        f"- Discovery mode: maximize F{beta:g} to favor candidate recovery.",
        f"- ExoMiner paper reference target: precision {EXOMINER_PRECISION:.3f}, recall {EXOMINER_RECALL:.3f}.",
        "",
        "## Best Validation Rows",
        "",
        markdown_table(
            validation[
                [
                    "model",
                    "constraint_met",
                    "threshold",
                    "precision",
                    "recall",
                    "f1",
                    "roc_auc",
                    "avg_precision",
                    "fp",
                    "fn",
                ]
            ].head(10)
        ),
        "",
        "## Best Discovery Rows",
        "",
        markdown_table(
            discovery[
                [
                    "model",
                    "threshold",
                    "precision",
                    "recall",
                    "f1",
                    "roc_auc",
                    "avg_precision",
                    "fp",
                    "fn",
                ]
            ].head(10)
        ),
        "",
        "## Mission Validation Breakdown",
        "",
        markdown_table(
            mission_validation[
                [
                    "group_value",
                    "model",
                    "constraint_met",
                    "precision",
                    "recall",
                    "roc_auc",
                    "fp",
                    "fn",
                    "n",
                ]
            ].head(30)
        ),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.oof)
    cols = score_columns(df)
    rows = rows_for_frame(
        df,
        cols,
        args.precision_floor,
        args.recall_floor,
        args.beta,
        "all",
        "all",
    )
    for mission, group in df.groupby("source_mission", dropna=False):
        rows.extend(
            rows_for_frame(
                group,
                cols,
                args.precision_floor,
                args.recall_floor,
                args.beta,
                "source_mission",
                str(mission),
            )
        )
    metrics = pd.DataFrame(rows)
    csv_path = args.output_dir / "exominer_modes_evaluation.csv"
    report_path = args.output_dir / "exominer_modes_evaluation.md"
    metrics.to_csv(csv_path, index=False)
    write_report(report_path, metrics, args.precision_floor, args.recall_floor, args.beta)
    print(f"Saved mode metrics: {csv_path}")
    print(f"Saved mode report: {report_path}")


if __name__ == "__main__":
    main()
