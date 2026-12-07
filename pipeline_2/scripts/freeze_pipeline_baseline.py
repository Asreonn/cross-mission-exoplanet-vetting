#!/usr/bin/env python3.12
"""Freeze current Pipeline 2 metrics and schema into a baseline report."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd


PIPELINE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PIPELINE_DIR / "results"
REPORTS_DIR = PIPELINE_DIR / "reports"
MODELS_DIR = PIPELINE_DIR / "models"
METRICS_PATH = RESULTS_DIR / "meta_model_metrics.csv"
SCHEMA_PATH = RESULTS_DIR / "meta_dataset_schema.json"
FEATURE_SCHEMA_PATH = MODELS_DIR / "feature_schema.json"
FOLD_METRICS_PATH = RESULTS_DIR / "meta_model_fold_metrics.json"


def markdown_table(df: pd.DataFrame) -> list[str]:
    headers = [str(col) for col in df.columns]
    rows = [[str(value) for value in row] for row in df.astype(object).to_numpy().tolist()]
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows)) if rows else len(headers[index])
        for index in range(len(headers))
    ]

    def fmt(values: list[str]) -> str:
        return "| " + " | ".join(values[index].ljust(widths[index]) for index in range(len(values))) + " |"

    return [
        fmt(headers),
        "| " + " | ".join("-" * width for width in widths) + " |",
        *(fmt(row) for row in rows),
    ]


def compact_metrics(df: pd.DataFrame, top_n: int) -> pd.DataFrame:
    keep = [
        "model",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
        "avg_precision",
        "brier",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    cols = [col for col in keep if col in df.columns]
    sort_col = "roc_auc" if "roc_auc" in df.columns else cols[0]
    out = df.sort_values(sort_col, ascending=False).head(top_n)[cols].copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].map(lambda value: f"{value:.6f}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default=None, help="Optional baseline suffix.")
    parser.add_argument("--top-n", type=int, default=12)
    args = parser.parse_args()

    if not METRICS_PATH.exists():
        raise FileNotFoundError(f"Missing metrics file: {METRICS_PATH}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{args.name}" if args.name else ""
    report_path = REPORTS_DIR / f"pipeline_2_baseline_{timestamp}{suffix}.md"
    json_path = REPORTS_DIR / f"pipeline_2_baseline_{timestamp}{suffix}.json"

    metrics = pd.read_csv(METRICS_PATH)
    best = metrics.sort_values("roc_auc", ascending=False).iloc[0].to_dict()
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8")) if SCHEMA_PATH.exists() else {}
    feature_schema = json.loads(FEATURE_SCHEMA_PATH.read_text(encoding="utf-8")) if FEATURE_SCHEMA_PATH.exists() else {}
    fold_metrics = json.loads(FOLD_METRICS_PATH.read_text(encoding="utf-8")) if FOLD_METRICS_PATH.exists() else {}
    recommended = {}
    if feature_schema:
        default_model = feature_schema.get("default_model")
        default_threshold = feature_schema.get("default_threshold")
        default_strategy = feature_schema.get("default_strategy")
        if default_model is not None and default_threshold is not None and default_strategy is not None:
            match = metrics[
                (metrics["model"].astype(str) == str(default_model))
                & (metrics["strategy"].astype(str) == str(default_strategy))
            ]
            if not match.empty:
                recommended = match.iloc[0].to_dict()

    payload = {
        "timestamp": timestamp,
        "metrics_path": str(METRICS_PATH),
        "schema_path": str(SCHEMA_PATH),
        "best_by_roc_auc": best,
        "recommended": recommended,
        "selection_objective": feature_schema.get("selection_objective"),
        "recall_floor": feature_schema.get("recall_floor"),
        "precision_floor": feature_schema.get("precision_floor"),
        "agents": schema.get("agents", []),
        "skipped_optional_agents": schema.get("skipped_optional_agents", []),
        "feature_counts": {
            "engineered": len(schema.get("engineered_feature_columns", [])),
            "system_context": len(schema.get("system_context_columns", [])),
            "domain_evidence": len(schema.get("domain_evidence_columns", [])),
            "external_prediction": len(schema.get("external_prediction_feature_columns", [])),
            "prediction_evidence": len(schema.get("oof_prediction_evidence_columns", [])),
        },
        "fold_metrics_available": bool(fold_metrics),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Pipeline 2 Baseline",
        "",
        f"- Timestamp: `{timestamp}`",
        f"- Metrics: `{METRICS_PATH}`",
        f"- Schema: `{SCHEMA_PATH}`",
        "",
            "## Best By ROC-AUC",
            "",
    ]
    for key in ["model", "threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "avg_precision"]:
        if key in best:
            value = best[key]
            if isinstance(value, float):
                value = f"{value:.6f}"
            lines.append(f"- {key}: `{value}`")
    if recommended:
        lines.extend(["", "## Recommended By Selection Objective", ""])
        for key in [
            "strategy",
            "model",
            "threshold",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "average_precision",
            "avg_precision",
            "tn",
            "fp",
            "fn",
            "tp",
        ]:
            if key in recommended:
                value = recommended[key]
                if isinstance(value, float):
                    value = f"{value:.6f}"
                lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Top Models",
            "",
            *markdown_table(compact_metrics(metrics, args.top_n)),
            "",
            "## Dataset Schema",
            "",
            f"- Agents: `{', '.join(schema.get('agents', []))}`",
            f"- Skipped optional agents: `{', '.join(schema.get('skipped_optional_agents', []))}`",
            f"- Engineered features: `{payload['feature_counts']['engineered']}`",
            f"- System context features: `{payload['feature_counts']['system_context']}`",
            f"- Domain evidence features: `{payload['feature_counts']['domain_evidence']}`",
            f"- External prediction features: `{payload['feature_counts']['external_prediction']}`",
            f"- Prediction evidence features: `{payload['feature_counts']['prediction_evidence']}`",
            "",
            "## Note",
            "",
            "This file freezes the current OOF/CV state before ExoMiner-style diagnostic expansion.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Saved baseline report: {report_path}")
    print(f"Saved baseline JSON: {json_path}")


if __name__ == "__main__":
    main()
