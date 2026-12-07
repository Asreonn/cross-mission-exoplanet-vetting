#!/usr/bin/env python3.12
"""Select final threshold and summarize tuned Pipeline 2 architecture choices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


def find_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "agents").is_dir() and (parent / "processed_data").is_dir():
            return parent
    raise RuntimeError("Repository root could not be located.")


REPO_ROOT = find_repo_root()
CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = CASE_DIR / "results"
DEFAULT_META_OOF = (
    REPO_ROOT
    / "case_studies"
    / "case_11_meta_hyperparameter_tuning"
    / "results"
    / "meta_tuning_oof_predictions.csv"
)
CASE10_PARAMS = (
    REPO_ROOT
    / "case_studies"
    / "case_10_selected_agent_hyperparameter_tuning"
    / "results"
    / "best_agent_params.json"
)
CASE11_PARAMS = (
    REPO_ROOT
    / "case_studies"
    / "case_11_meta_hyperparameter_tuning"
    / "results"
    / "best_meta_params.json"
)


def score_columns(df: pd.DataFrame) -> list[str]:
    ignored = {"row_index", "host_star_id", "source_mission", "target", "planet_density_plausible"}
    return [col for col in df.columns if col not in ignored and col.endswith("_oof")]


def expected_calibration_error(y_true: np.ndarray, scores: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(scores, bins[1:-1], right=True)
    ece = 0.0
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        if not np.any(mask):
            continue
        confidence = float(np.mean(scores[mask]))
        observed = float(np.mean(y_true[mask]))
        ece += float(np.mean(mask)) * abs(confidence - observed)
    return ece


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[int(np.nanargmax(f1[:-1]))])


def youden_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    return float(thresholds[int(np.argmax(tpr - fpr))])


def recall_floor_threshold(y_true: np.ndarray, scores: np.ndarray, target_recall: float) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    valid = np.where(recall[:-1] >= target_recall)[0]
    if len(valid) == 0:
        return best_f1_threshold(y_true, scores)
    best_idx = valid[np.argmax(precision[:-1][valid])]
    return float(thresholds[int(best_idx)])


def precision_floor_threshold(y_true: np.ndarray, scores: np.ndarray, target_precision: float) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    valid = np.where(precision[:-1] >= target_precision)[0]
    if len(valid) == 0:
        return best_f1_threshold(y_true, scores)
    best_idx = valid[np.argmax(recall[:-1][valid])]
    return float(thresholds[int(best_idx)])


def evaluate_predictions(y_true: np.ndarray, scores: np.ndarray, pred: np.ndarray) -> dict[str, float | int]:
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "avg_precision": float(average_precision_score(y_true, scores)),
        "brier": float(brier_score_loss(y_true, np.clip(scores, 0, 1))),
        "ece": float(expected_calibration_error(y_true, np.clip(scores, 0, 1))),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float | int]:
    pred = (scores >= threshold).astype(int)
    return {"threshold": float(threshold), **evaluate_predictions(y_true, scores, pred)}


def threshold_rows(df: pd.DataFrame, target_recall: float, target_precision: float) -> pd.DataFrame:
    y = df["target"].astype(int).to_numpy()
    rows = []
    for col in score_columns(df):
        scores = df[col].to_numpy(dtype=float)
        strategies = {
            "default_0_5": 0.5,
            "best_f1": best_f1_threshold(y, scores),
            "youden_j": youden_threshold(y, scores),
            f"recall_floor_{target_recall:.2f}": recall_floor_threshold(y, scores, target_recall),
            f"precision_floor_{target_precision:.2f}": precision_floor_threshold(y, scores, target_precision),
        }
        for strategy, threshold in strategies.items():
            rows.append(
                {
                    "score_column": col,
                    "strategy": strategy,
                    "threshold_policy": "global",
                    "thresholds_json": "",
                    **evaluate(y, scores, threshold),
                }
            )
    return pd.DataFrame(rows)


def mission_thresholds(df: pd.DataFrame, score_col: str, strategy: str, target_recall: float, target_precision: float) -> dict[str, float]:
    thresholds = {}
    for mission, mission_df in df.groupby("source_mission"):
        y = mission_df["target"].astype(int).to_numpy()
        scores = mission_df[score_col].to_numpy(dtype=float)
        if len(np.unique(y)) < 2:
            continue
        if strategy == "mission_best_f1":
            thresholds[str(mission)] = best_f1_threshold(y, scores)
        elif strategy == "mission_recall_floor":
            thresholds[str(mission)] = recall_floor_threshold(y, scores, target_recall)
        elif strategy == "mission_precision_floor":
            thresholds[str(mission)] = precision_floor_threshold(y, scores, target_precision)
        else:
            raise ValueError(f"Unsupported mission strategy: {strategy}")
    return thresholds


def mission_specific_rows(df: pd.DataFrame, target_recall: float, target_precision: float) -> pd.DataFrame:
    y = df["target"].astype(int).to_numpy()
    rows = []
    for col in score_columns(df):
        scores = df[col].to_numpy(dtype=float)
        for strategy in ["mission_best_f1", "mission_recall_floor", "mission_precision_floor"]:
            thresholds = mission_thresholds(df, col, strategy, target_recall, target_precision)
            pred = np.zeros(len(df), dtype=int)
            for mission, threshold in thresholds.items():
                mask = df["source_mission"].astype(str).to_numpy() == mission
                pred[mask] = (scores[mask] >= threshold).astype(int)
            rows.append(
                {
                    "score_column": col,
                    "strategy": strategy,
                    "threshold_policy": "per_mission",
                    "threshold": np.nan,
                    "thresholds_json": json.dumps(thresholds, sort_keys=True),
                    **evaluate_predictions(y, scores, pred),
                }
            )
    return pd.DataFrame(rows)


def per_mission_metrics(df: pd.DataFrame, score_col: str, threshold: float | None, thresholds_json: str = "") -> pd.DataFrame:
    rows = []
    thresholds = json.loads(thresholds_json) if thresholds_json else {}
    for mission, mission_df in df.groupby("source_mission"):
        y = mission_df["target"].astype(int).to_numpy()
        scores = mission_df[score_col].to_numpy(dtype=float)
        if len(np.unique(y)) < 2:
            continue
        active_threshold = float(thresholds[str(mission)]) if thresholds else float(threshold)
        rows.append({"source_mission": mission, "n": len(mission_df), **evaluate(y, scores, active_threshold)})
    return pd.DataFrame(rows)


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def final_predictions(df: pd.DataFrame, final_row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = df["target"].astype(int).to_numpy()
    scores = df[str(final_row["score_column"])].to_numpy(dtype=float)
    thresholds_json = str(final_row.get("thresholds_json", "") or "")
    if thresholds_json:
        thresholds = json.loads(thresholds_json)
        pred = np.zeros(len(df), dtype=int)
        missions = df["source_mission"].astype(str).to_numpy()
        for mission, threshold in thresholds.items():
            mask = missions == str(mission)
            pred[mask] = (scores[mask] >= float(threshold)).astype(int)
        return y, scores, pred
    threshold = float(final_row["threshold"])
    return y, scores, (scores >= threshold).astype(int)


def bootstrap_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    pred: np.ndarray,
    iterations: int,
    seed: int,
) -> pd.DataFrame:
    if iterations <= 0:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    rows = []
    n = len(y_true)
    for _ in range(iterations):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        metrics = evaluate_predictions(y_true[idx], scores[idx], pred[idx])
        rows.append(metrics)
    boot = pd.DataFrame(rows)
    out_rows = []
    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "avg_precision", "brier", "ece"]:
        out_rows.append(
            {
                "metric": metric,
                "mean": float(boot[metric].mean()),
                "std": float(boot[metric].std(ddof=1)),
                "ci_low_2_5": float(boot[metric].quantile(0.025)),
                "ci_high_97_5": float(boot[metric].quantile(0.975)),
                "iterations": int(len(boot)),
            }
        )
    return pd.DataFrame(out_rows)


def to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_builtin(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_builtin(item) for item in value]
    if isinstance(value, tuple):
        return [to_builtin(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    text_df = df.copy()
    for col in text_df.columns:
        if pd.api.types.is_float_dtype(text_df[col]):
            text_df[col] = text_df[col].map(lambda value: f"{value:.4f}")
    lines = [
        "| " + " | ".join(text_df.columns.astype(str)) + " |",
        "| " + " | ".join(["---"] * len(text_df.columns)) + " |",
    ]
    for row in text_df.astype(str).itertuples(index=False, name=None):
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def baseline_comparison(final_row: dict[str, Any]) -> pd.DataFrame:
    baseline_path = REPO_ROOT / "pipeline_2" / "results" / "meta_model_metrics.csv"
    rows = [
        {
            "system": "case_12_tuned_final",
            "model": final_row["score_column"],
            "strategy": final_row["strategy"],
            "accuracy": final_row["accuracy"],
            "precision": final_row["precision"],
            "recall": final_row["recall"],
            "f1": final_row["f1"],
            "roc_auc": final_row["roc_auc"],
            "brier": final_row["brier"],
        }
    ]
    if baseline_path.exists():
        baseline = pd.read_csv(baseline_path)
        best = baseline.sort_values(["f1", "roc_auc"], ascending=False).iloc[0]
        rows.append(
            {
                "system": "pipeline_2_current",
                "model": best["model"],
                "strategy": best["strategy"],
                "accuracy": best["accuracy"],
                "precision": best["precision"],
                "recall": best["recall"],
                "f1": best["f1"],
                "roc_auc": best["roc_auc"],
                "brier": best["brier"],
            }
        )
    return pd.DataFrame(rows)


def write_summary(
    final_row: dict[str, Any],
    thresholds: pd.DataFrame,
    mission_df: pd.DataFrame,
    comparison: pd.DataFrame,
    bootstrap: pd.DataFrame,
) -> None:
    top_cols = [
        "score_column",
        "strategy",
        "threshold_policy",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "brier",
        "ece",
        "fp",
        "fn",
    ]
    lines = [
        "# Case 12 Final Threshold and Architecture Selection Summary",
        "",
        "This report selects the tuned Pipeline 2 decision threshold from OOF predictions.",
        "",
        "## Final Selection",
        "",
        markdown_table(pd.DataFrame([final_row])[top_cols]),
        "",
        "## Top Threshold Rows",
        "",
        markdown_table(thresholds.sort_values(["f1", "roc_auc"], ascending=False).head(10)[top_cols]),
        "",
        "## Per-Mission Final Metrics",
        "",
        markdown_table(mission_df),
        "",
        "## Baseline Comparison",
        "",
        markdown_table(comparison),
        "",
        "## Bootstrap Confidence Intervals",
        "",
        markdown_table(bootstrap),
        "",
        "Per-mission thresholds are calibration policies, not new predictive features. Report them separately if selected.",
        "",
        "Use this result as the tuned OOF validation claim. Full-fit results remain an optimistic upper-bound only.",
        "",
    ]
    (RESULTS_DIR / "final_threshold_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta-oof", default=str(DEFAULT_META_OOF))
    parser.add_argument("--target-recall", type=float, default=0.95)
    parser.add_argument("--target-precision", type=float, default=0.90)
    parser.add_argument(
        "--final-strategy",
        choices=["best_f1", "youden_j", "mission_best_f1", "mission_recall_floor", "mission_precision_floor"],
        default="best_f1",
    )
    parser.add_argument("--bootstrap-iterations", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    args = parser.parse_args()

    meta_oof_path = Path(args.meta_oof)
    if not meta_oof_path.exists():
        raise FileNotFoundError(f"Meta OOF file not found: {meta_oof_path}. Run Case 11 first.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(meta_oof_path)
    thresholds = pd.concat(
        [
            threshold_rows(df, args.target_recall, args.target_precision),
            mission_specific_rows(df, args.target_recall, args.target_precision),
        ],
        ignore_index=True,
    )
    thresholds.to_csv(RESULTS_DIR / "final_threshold_metrics.csv", index=False)

    candidate_rows = thresholds[thresholds["strategy"] == args.final_strategy].copy()
    final_row = candidate_rows.sort_values(["f1", "roc_auc"], ascending=False).iloc[0].to_dict()
    threshold = None if pd.isna(final_row["threshold"]) else float(final_row["threshold"])
    mission_df = per_mission_metrics(
        df,
        str(final_row["score_column"]),
        threshold,
        str(final_row.get("thresholds_json", "") or ""),
    )
    mission_df.to_csv(RESULTS_DIR / "per_mission_final_metrics.csv", index=False)

    comparison = baseline_comparison(final_row)
    comparison.to_csv(RESULTS_DIR / "baseline_comparison.csv", index=False)

    y_final, scores_final, pred_final = final_predictions(df, final_row)
    bootstrap = bootstrap_ci(
        y_final,
        scores_final,
        pred_final,
        args.bootstrap_iterations,
        args.bootstrap_seed,
    )
    bootstrap.to_csv(RESULTS_DIR / "final_bootstrap_ci.csv", index=False)

    agent_params = read_json(CASE10_PARAMS)
    meta_params = read_json(CASE11_PARAMS)
    selection = {
        "meta_oof": str(meta_oof_path),
        "selection_strategy": args.final_strategy,
        "target_recall": args.target_recall,
        "target_precision": args.target_precision,
        "final": to_builtin(final_row),
        "agent_architectures": agent_params,
        "meta_architectures": meta_params,
        "notes": [
            "Final selection is based on OOF predictions, not full-fit predictions.",
            "Agent 5 remains low-signal unless explicitly included by the meta feature set.",
            "Mission split metrics should be reported beside global metrics.",
        ],
    }
    (RESULTS_DIR / "final_model_selection.json").write_text(json.dumps(to_builtin(selection), indent=2), encoding="utf-8")
    config = {
        "meta_oof": str(meta_oof_path),
        "target_recall": args.target_recall,
        "target_precision": args.target_precision,
        "final_strategy": args.final_strategy,
        "bootstrap_iterations": args.bootstrap_iterations,
        "bootstrap_seed": args.bootstrap_seed,
    }
    (RESULTS_DIR / "final_threshold_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    write_summary(final_row, thresholds, mission_df, comparison, bootstrap)

    print(f"Saved threshold metrics: {RESULTS_DIR / 'final_threshold_metrics.csv'}")
    print(f"Saved final selection: {RESULTS_DIR / 'final_model_selection.json'}")
    print(f"Saved summary: {RESULTS_DIR / 'final_threshold_summary.md'}")


if __name__ == "__main__":
    main()
