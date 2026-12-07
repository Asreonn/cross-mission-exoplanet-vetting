#!/usr/bin/env python3.12
"""Train separate meta-models by mission plus a combined all-mission model."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parents[3]
PIPELINE_SCRIPTS = REPO_ROOT / "pipeline_2" / "scripts"
sys.path.insert(0, str(PIPELINE_SCRIPTS))

from feature_engineering import add_prediction_evidence_features, clean_model_features  # noqa: E402
from train_meta_model import (  # noqa: E402
    best_f1_threshold,
    best_fbeta_threshold,
    best_precision_guard_threshold,
    best_recall_guard_threshold,
    build_model as build_base_meta_model,
    evaluate,
    feature_columns,
    split_folds,
)
from config import RANDOM_STATE  # noqa: E402


DEFAULT_DATASET = REPO_ROOT / "pipeline_2" / "results" / "meta_dataset_oof.csv"
DEFAULT_RESULTS_DIR = (
    REPO_ROOT / "case_studies" / "case_17_mission_specific_meta" / "results"
)
DEFAULT_AGENT9 = (
    REPO_ROOT
    / "case_studies"
    / "case_16_exominer_reproduction"
    / "results"
    / "agent9_cuda"
    / "agent9_baseline_signal"
    / "agent9_oof_predictions.csv"
)
DEFAULT_AGENT10 = (
    REPO_ROOT
    / "case_studies"
    / "case_16_exominer_reproduction"
    / "results"
    / "fast2"
    / "agent10_timeseries"
    / "oof_predictions.csv"
)
MISSION_ORDER = ["ALL", "Kepler", "K2", "TESS"]
STANDARD_MODEL_NAMES = ["logistic_meta", "lightgbm_meta", "extra_trees_meta"]
COMPREHENSIVE_MODEL_NAMES = [
    "logistic_meta",
    "logistic_meta_low_c",
    "logistic_meta_high_c",
    "lightgbm_meta",
    "lightgbm_deeper_meta",
    "lightgbm_wide_meta",
    "lightgbm_regularized_meta",
    "extra_trees_meta",
    "extra_trees_large_meta",
    "extra_trees_precise_meta",
    "random_forest_large_meta",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--agent9-oof-override", type=Path, default=DEFAULT_AGENT9)
    parser.add_argument("--agent10-oof-override", type=Path, default=DEFAULT_AGENT10)
    parser.add_argument("--no-case16-overrides", action="store_true")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--precision-floor", type=float, default=0.99)
    parser.add_argument("--recall-floor", type=float, default=0.936)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument(
        "--model-suite",
        choices=["standard", "comprehensive"],
        default="standard",
        help="Use a broader CPU-only hyperparameter suite for final mission comparisons.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=max(1, min(20, (os.cpu_count() or 4) - 2)),
        help="Parallel worker count for tree models. Default leaves CPU/RAM headroom.",
    )
    return parser.parse_args()


def model_names_for_suite(model_suite: str) -> list[str]:
    if model_suite == "comprehensive":
        return COMPREHENSIVE_MODEL_NAMES
    return STANDARD_MODEL_NAMES


def build_case17_model(model_name: str, n_jobs: int) -> Any:
    """Build standard and comprehensive CPU meta-model variants."""
    if model_name in STANDARD_MODEL_NAMES:
        return build_base_meta_model(model_name, [])
    if model_name == "logistic_meta_low_c":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "logistic",
                    LogisticRegression(
                        C=0.25,
                        max_iter=4000,
                        class_weight="balanced",
                        solver="lbfgs",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
    if model_name == "logistic_meta_high_c":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "logistic",
                    LogisticRegression(
                        C=2.0,
                        max_iter=4000,
                        class_weight="balanced",
                        solver="lbfgs",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
    if model_name == "lightgbm_deeper_meta":
        return LGBMClassifier(
            n_estimators=2600,
            learning_rate=0.008,
            num_leaves=63,
            max_depth=8,
            min_child_samples=8,
            subsample=0.9,
            colsample_bytree=0.85,
            reg_alpha=0.03,
            reg_lambda=0.15,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=n_jobs,
            verbose=-1,
        )
    if model_name == "lightgbm_wide_meta":
        return LGBMClassifier(
            n_estimators=2200,
            learning_rate=0.01,
            num_leaves=95,
            max_depth=-1,
            min_child_samples=6,
            subsample=0.85,
            colsample_bytree=0.8,
            reg_alpha=0.02,
            reg_lambda=0.2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=n_jobs,
            verbose=-1,
        )
    if model_name == "lightgbm_regularized_meta":
        return LGBMClassifier(
            n_estimators=3000,
            learning_rate=0.006,
            num_leaves=31,
            max_depth=6,
            min_child_samples=18,
            subsample=0.95,
            colsample_bytree=0.75,
            reg_alpha=0.15,
            reg_lambda=0.5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=n_jobs,
            verbose=-1,
        )
    if model_name == "extra_trees_large_meta":
        return ExtraTreesClassifier(
            n_estimators=1600,
            max_depth=None,
            min_samples_leaf=1,
            max_features=0.75,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=n_jobs,
        )
    if model_name == "extra_trees_precise_meta":
        return ExtraTreesClassifier(
            n_estimators=2200,
            max_depth=None,
            min_samples_leaf=2,
            max_features=1.0,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=n_jobs,
        )
    if model_name == "random_forest_large_meta":
        return RandomForestClassifier(
            n_estimators=1400,
            max_depth=None,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=n_jobs,
        )
    raise ValueError(f"Unsupported Case 17 model: {model_name}")


def apply_override(
    df: pd.DataFrame, path: Path, label: str
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not path.exists():
        return df, {
            "label": label,
            "path": str(path),
            "applied": False,
            "reason": "missing",
        }
    override = pd.read_csv(path)
    if "row_index" not in override.columns:
        return df, {
            "label": label,
            "path": str(path),
            "applied": False,
            "reason": "missing_row_index",
        }
    override = override.drop_duplicates("row_index").set_index("row_index")
    updated_columns: list[str] = []
    added_columns: list[str] = []
    out = df.copy()
    for col in override.columns:
        if col in {"host_star_id", "source_mission", "target"}:
            continue
        mapped = out["row_index"].map(override[col])
        if col in out.columns:
            out[col] = mapped.combine_first(out[col])
            updated_columns.append(col)
        else:
            out[col] = mapped
            added_columns.append(col)
    return out, {
        "label": label,
        "path": str(path),
        "applied": True,
        "rows": int(len(override)),
        "updated_columns": updated_columns,
        "added_columns": added_columns,
    }


def refresh_prediction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute cross-agent/fusion features after Case 16 prediction overrides."""
    out = add_prediction_evidence_features(df)
    non_numeric = {"row_index", "host_star_id", "source_mission", "target"}
    for column in out.columns:
        if column not in non_numeric:
            out[column] = (
                pd.to_numeric(out[column], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .fillna(-1.0)
            )
    return out


def write_datasets(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    dataset_dir = output_dir / "datasets"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for scope in MISSION_ORDER:
        subset = df if scope == "ALL" else df[df["source_mission"].eq(scope)].copy()
        path = dataset_dir / f"meta_dataset_{scope}.csv"
        subset.to_csv(path, index=False)
        rows.append(
            {
                "scope": scope,
                "path": str(path),
                "rows": int(len(subset)),
                "positives": int(subset["target"].sum()),
                "negatives": int(len(subset) - subset["target"].sum()),
                "positive_rate": float(subset["target"].mean())
                if len(subset)
                else np.nan,
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "dataset_summary.csv", index=False)
    return summary


def constraint_met(
    row: dict[str, Any], strategy: str, precision_floor: float, recall_floor: float
) -> bool:
    if strategy == "precision_guard_oof":
        return float(row["precision"]) >= precision_floor
    if strategy == "recall_guard_oof":
        return float(row["recall"]) >= recall_floor
    return True


def recall_at_precision(
    y: pd.Series, scores: np.ndarray, floor: float = 0.99
) -> tuple[float, float]:
    """Highest recall with precision >= floor, and its threshold.

    A property of the PR curve, so it is fixed per scope and model; reported per mission
    and comparable with the R@P0.99 values quoted for ExoMiner and WATSON-Net.
    """
    y_arr = np.asarray(y, dtype=int)
    if len(np.unique(y_arr)) < 2:
        return float("nan"), float("nan")
    precision, recall, thresholds = precision_recall_curve(y_arr, scores)
    ok = precision[:-1] >= floor
    if not ok.any():
        return float("nan"), float("nan")
    idx = int(np.argmax(recall[:-1] * ok))
    return float(recall[idx]), float(thresholds[idx])


def threshold_rows(
    scope: str,
    model_name: str,
    split_strategy: str,
    y: pd.Series,
    scores: np.ndarray,
    precision_floor: float,
    recall_floor: float,
    beta: float,
) -> list[dict[str, Any]]:
    thresholds = {
        "default_0_5": 0.5,
        "best_f1_oof": best_f1_threshold(y, scores),
        f"best_f{beta:g}_oof": best_fbeta_threshold(y, scores, beta=beta),
        "precision_guard_oof": best_precision_guard_threshold(
            y, scores, precision_floor
        ),
        "recall_guard_oof": best_recall_guard_threshold(y, scores, recall_floor),
    }
    r_at_p99, thr_at_p99 = recall_at_precision(y, scores, 0.99)
    rows = []
    for strategy, threshold in thresholds.items():
        row = {
            "scope": scope,
            "strategy": strategy,
            "split_strategy": split_strategy,
            **evaluate(y, scores, threshold, model_name),
        }
        row["constraint_met"] = constraint_met(
            row, strategy, precision_floor, recall_floor
        )
        row["recall_at_p99"] = r_at_p99
        row["threshold_p99"] = thr_at_p99
        rows.append(row)
    return rows


def train_scope(
    scope: str,
    df: pd.DataFrame,
    folds: int,
    precision_floor: float,
    recall_floor: float,
    beta: float,
    model_names: list[str],
    n_jobs: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    subset = df if scope == "ALL" else df[df["source_mission"].eq(scope)].copy()
    subset = subset.reset_index(drop=True)
    if subset["target"].nunique() < 2:
        raise ValueError(f"{scope} has fewer than two target classes.")
    cols = feature_columns(subset, excluded_agents=[])
    X = clean_model_features(subset, cols)
    y = subset["target"].astype(int)
    groups = subset["host_star_id"].astype(str)
    max_folds = min(folds, int(y.value_counts().min()))
    if max_folds < 2:
        raise ValueError(
            f"{scope} does not have enough rows per class for OOF training."
        )

    metric_rows: list[dict[str, Any]] = []
    oof_frame = subset[["row_index", "host_star_id", "source_mission", "target"]].copy()
    fold_payload: dict[str, Any] = {"features": cols, "folds": max_folds}
    for model_name in model_names:
        oof, fold_rows, split_strategy = run_oof_model_local(
            model_name, X, y, groups, max_folds, n_jobs
        )
        oof_frame[f"{model_name}_oof"] = oof
        fold_payload[model_name] = fold_rows
        metric_rows.extend(
            threshold_rows(
                scope,
                model_name,
                split_strategy,
                y,
                oof,
                precision_floor,
                recall_floor,
                beta,
            )
        )

    tree_cols = [
        f"{name}_oof"
        for name in model_names
        if name.startswith(("lightgbm", "extra_trees", "random_forest"))
        and f"{name}_oof" in oof_frame.columns
    ]
    mean_tree = np.mean([oof_frame[col].to_numpy() for col in tree_cols], axis=0)
    oof_frame["mean_tree_meta_oof"] = mean_tree
    metric_rows.extend(
        threshold_rows(
            scope,
            "mean_tree_meta",
            "Tree OOF average",
            y,
            mean_tree,
            precision_floor,
            recall_floor,
            beta,
        )
    )

    auc_weights = {
        col: float(max(roc_auc_score(y, oof_frame[f"{col}_oof"]), 1e-6))
        for col in model_names
    }
    weight_sum = sum(auc_weights.values())
    auc_weighted = (
        sum(
            oof_frame[f"{col}_oof"].to_numpy() * auc_weights[col] for col in model_names
        )
        / weight_sum
    )
    oof_frame["auc_weighted_meta_oof"] = auc_weighted
    metric_rows.extend(
        threshold_rows(
            scope,
            "auc_weighted_meta",
            "OOF AUC weighted blend",
            y,
            auc_weighted,
            precision_floor,
            recall_floor,
            beta,
        )
    )
    fold_payload["auc_weights"] = auc_weights
    return pd.DataFrame(metric_rows), oof_frame, fold_payload


def run_oof_model_local(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_folds: int,
    n_jobs: int,
) -> tuple[np.ndarray, list[dict[str, Any]], str]:
    splits, split_strategy = split_folds(y, groups, n_folds)
    oof = np.zeros(len(X), dtype=float)
    fold_rows = []
    for fold_idx, (train_idx, val_idx) in enumerate(splits, start=1):
        model = build_case17_model(model_name, n_jobs)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        scores = model.predict_proba(X.iloc[val_idx])[:, 1]
        oof[val_idx] = scores
        threshold = best_f1_threshold(y.iloc[val_idx], scores)
        fold_rows.append(
            {
                "fold": fold_idx,
                **evaluate(y.iloc[val_idx], scores, threshold, model_name),
            }
        )
        print(f"{model_name} {fold_idx}/{len(splits)} done", flush=True)
    return oof, fold_rows, split_strategy


def best_rows(metrics: pd.DataFrame, beta: float) -> pd.DataFrame:
    discovery_strategy = f"best_f{beta:g}_oof"
    parts = []
    for scope, group in metrics.groupby("scope", sort=False):
        validation = (
            group[group["strategy"].eq("precision_guard_oof")]
            .sort_values(
                ["constraint_met", "recall", "avg_precision", "roc_auc", "f1"],
                ascending=[False, False, False, False, False],
            )
            .head(1)
        )
        discovery = (
            group[group["strategy"].eq(discovery_strategy)]
            .sort_values(
                ["f1", "recall", "roc_auc", "avg_precision"],
                ascending=[False, False, False, False],
            )
            .head(1)
        )
        parts.append(validation.assign(selection="validation_precision_guard"))
        parts.append(discovery.assign(selection="discovery_f2"))
    return pd.concat(parts, ignore_index=True)


def score_column_for_model(model_name: str) -> str:
    return f"{model_name}_oof"


def evaluate_routed_predictions(
    y_true: pd.Series,
    scores: np.ndarray,
    y_pred: np.ndarray,
    label: str,
) -> dict[str, Any]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "selection": label,
        "threshold_policy": "mission_specific",
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "avg_precision": float(average_precision_score(y_true, scores)),
        "brier": float(brier_score_loss(y_true, np.clip(scores, 0, 1))),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def build_router_outputs(
    best: pd.DataFrame,
    oof: pd.DataFrame,
    beta: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combine mission-specific models into one routed all-dataset decision output."""
    router_metric_rows: list[dict[str, Any]] = []
    router_prediction_frames: list[pd.DataFrame] = []
    selection_map = {
        "router_validation_precision_guard": "validation_precision_guard",
        f"router_discovery_f{beta:g}": "discovery_f2",
    }

    for router_label, best_selection in selection_map.items():
        frames = []
        for mission in [scope for scope in MISSION_ORDER if scope != "ALL"]:
            choice = best[
                best["scope"].eq(mission) & best["selection"].eq(best_selection)
            ].sort_values(["recall", "f1", "roc_auc"], ascending=[False, False, False])
            if choice.empty:
                continue
            row = choice.iloc[0]
            model_name = str(row["model"])
            threshold = float(row["threshold"])
            score_col = score_column_for_model(model_name)
            mission_oof = oof[oof["trained_scope"].eq(mission)].copy()
            if score_col not in mission_oof.columns:
                raise ValueError(
                    f"Missing routed score column {score_col} for {mission}."
                )
            routed = mission_oof[
                ["row_index", "host_star_id", "source_mission", "target", score_col]
            ].copy()
            routed = routed.rename(columns={score_col: "routed_score"})
            routed["selection"] = router_label
            routed["routed_model"] = model_name
            routed["routed_strategy"] = str(row["strategy"])
            routed["routed_threshold"] = threshold
            routed["routed_prediction"] = (routed["routed_score"] >= threshold).astype(
                int
            )
            frames.append(routed)
        if not frames:
            continue
        routed_all = pd.concat(frames, ignore_index=True).sort_values("row_index")
        router_prediction_frames.append(routed_all)
        router_metric_rows.append(
            evaluate_routed_predictions(
                routed_all["target"].astype(int),
                routed_all["routed_score"].to_numpy(),
                routed_all["routed_prediction"].to_numpy(),
                router_label,
            )
        )

    return pd.DataFrame(router_metric_rows), pd.concat(
        router_prediction_frames, ignore_index=True
    )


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
    dataset_summary: pd.DataFrame,
    metrics: pd.DataFrame,
    best: pd.DataFrame,
    router_metrics: pd.DataFrame,
    overrides: list[dict[str, Any]],
) -> None:
    display_cols = [
        "scope",
        "selection",
        "model",
        "strategy",
        "constraint_met",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "avg_precision",
        "fp",
        "fn",
    ]
    validation = metrics[metrics["strategy"].eq("precision_guard_oof")].sort_values(
        ["scope", "constraint_met", "recall"],
        ascending=[True, False, False],
    )
    discovery = metrics[metrics["strategy"].str.startswith("best_f2")].sort_values(
        ["scope", "f1"],
        ascending=[True, False],
    )
    lines = [
        "# Mission-Specific Meta Model Results",
        "",
        "Separate OOF meta-models were trained for `ALL`, `Kepler`, `K2`, and `TESS`.",
        "",
        "## Dataset Split",
        "",
        markdown_table(dataset_summary),
        "",
        "## Applied Overrides",
        "",
        "```json",
        json.dumps(overrides, indent=2),
        "```",
        "",
        "## Best Rows Per Scope",
        "",
        markdown_table(best[display_cols]),
        "",
        "## Routed Combined Results",
        "",
        markdown_table(router_metrics),
        "",
        "## Validation Candidates",
        "",
        markdown_table(validation[display_cols[:1] + display_cols[2:]].head(30)),
        "",
        "## Discovery Candidates",
        "",
        markdown_table(discovery[display_cols[:1] + display_cols[2:]].head(30)),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    start = time.time()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.dataset)
    overrides: list[dict[str, Any]] = []
    if not args.no_case16_overrides:
        df, payload = apply_override(
            df, args.agent9_oof_override, "agent9_baseline_signal"
        )
        overrides.append(payload)
        df, payload = apply_override(
            df, args.agent10_oof_override, "agent10_timeseries"
        )
        overrides.append(payload)
    df = refresh_prediction_features(df)
    dataset_summary = write_datasets(df, args.results_dir)
    model_names = model_names_for_suite(args.model_suite)

    metric_frames = []
    oof_frames = []
    fold_payload: dict[str, Any] = {
        "model_suite": args.model_suite,
        "model_names": model_names,
        "n_jobs": args.n_jobs,
    }
    for scope in MISSION_ORDER:
        print(f"\n===== Training scope: {scope} =====", flush=True)
        metrics, oof_frame, folds = train_scope(
            scope,
            df,
            args.folds,
            args.precision_floor,
            args.recall_floor,
            args.beta,
            model_names,
            args.n_jobs,
        )
        metric_frames.append(metrics)
        oof_frames.append(oof_frame.assign(trained_scope=scope))
        fold_payload[scope] = folds

    metrics = pd.concat(metric_frames, ignore_index=True)
    oof = pd.concat(oof_frames, ignore_index=True)
    best = best_rows(metrics, args.beta)
    router_metrics, router_predictions = build_router_outputs(best, oof, args.beta)
    metrics.insert(0, "elapsed_seconds_total", round(time.time() - start, 3))
    metrics_path = args.results_dir / "mission_specific_metrics.csv"
    best_path = args.results_dir / "mission_specific_best_rows.csv"
    oof_path = args.results_dir / "mission_specific_oof_predictions.csv"
    router_metrics_path = args.results_dir / "mission_specific_router_metrics.csv"
    router_predictions_path = (
        args.results_dir / "mission_specific_router_predictions.csv"
    )
    fold_path = args.results_dir / "mission_specific_fold_metrics.json"
    report_path = args.results_dir / "mission_specific_summary.md"
    metrics.to_csv(metrics_path, index=False)
    best.to_csv(best_path, index=False)
    oof.to_csv(oof_path, index=False)
    router_metrics.to_csv(router_metrics_path, index=False)
    router_predictions.to_csv(router_predictions_path, index=False)
    fold_path.write_text(json.dumps(fold_payload, indent=2), encoding="utf-8")
    write_report(report_path, dataset_summary, metrics, best, router_metrics, overrides)
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved best rows: {best_path}")
    print(f"Saved OOF predictions: {oof_path}")
    print(f"Saved routed metrics: {router_metrics_path}")
    print(f"Saved routed predictions: {router_predictions_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
