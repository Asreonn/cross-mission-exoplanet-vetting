#!/usr/bin/env python3.12
"""Tune LightGBM and ExtraTrees meta-models on tuned agent OOF outputs."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, ParameterGrid, StratifiedKFold


RANDOM_STATE = 42
DEFAULT_EXCLUDED_AGENTS = {"agent_5_contamination"}


def find_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "agents").is_dir() and (parent / "processed_data").is_dir():
            return parent
    raise RuntimeError("Repository root could not be located.")


REPO_ROOT = find_repo_root()
CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = CASE_DIR / "results"
DEFAULT_DATASET = (
    REPO_ROOT
    / "case_studies"
    / "case_10_selected_agent_hyperparameter_tuning"
    / "results"
    / "tuned_agent_oof_predictions.csv"
)


def probability_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col.endswith("_tuned_oof_probability") or col.endswith("_oof_probability")]


def agent_name_from_col(col: str) -> str:
    if col.endswith("_tuned_oof_probability"):
        return col.removesuffix("_tuned_oof_probability")
    return col.removesuffix("_oof_probability")


def parse_feature_sets(raw_value: str) -> list[str]:
    selected = [item.strip() for item in raw_value.split(",") if item.strip()]
    allowed = {"no5", "all", "no5_derived", "all_derived"}
    unknown = sorted(set(selected) - allowed)
    if unknown:
        raise ValueError(f"Unknown feature sets: {unknown}")
    return selected


def parse_seeds(raw_value: str) -> list[int]:
    return [int(item.strip()) for item in raw_value.split(",") if item.strip()]


def base_features(df: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    cols = probability_columns(df)
    if feature_set.startswith("no5"):
        cols = [col for col in cols if agent_name_from_col(col) not in DEFAULT_EXCLUDED_AGENTS]

    selected = cols.copy()
    if "planet_density_plausible" in df.columns:
        selected.append("planet_density_plausible")

    X = df[selected].copy()
    if feature_set.endswith("_derived"):
        proba_cols = cols
        arr = df[proba_cols].to_numpy()
        X["agent_mean"] = arr.mean(axis=1)
        X["agent_min"] = arr.min(axis=1)
        X["agent_max"] = arr.max(axis=1)
        X["agent_std"] = arr.std(axis=1)
        physics_cols = [
            col
            for col in proba_cols
            if any(token in col for token in ["agent_1_", "agent_2_", "agent_3_", "agent_4_"])
        ]
        if physics_cols:
            X["physics_mean"] = df[physics_cols].mean(axis=1)
            X["weakest_physics"] = df[physics_cols].min(axis=1)
            fp_cols = [col for col in proba_cols if "agent_8_false_positive" in col]
            if fp_cols:
                X["fp_control_gap"] = df[fp_cols[0]] - X["physics_mean"]
            multi_cols = [col for col in proba_cols if "agent_6_multi_system" in col]
            if multi_cols:
                X["multiplicity_gap"] = df[multi_cols[0]] - X["physics_mean"]
    return X


def cap_grid(grid: list[dict[str, Any]], max_combinations: int) -> list[dict[str, Any]]:
    if max_combinations <= 0 or len(grid) <= max_combinations:
        return grid
    rng = np.random.default_rng(RANDOM_STATE)
    selected = sorted(rng.choice(len(grid), size=max_combinations, replace=False).tolist())
    return [grid[idx] for idx in selected]


def param_grid(model_name: str, grid_kind: str, max_combinations: int) -> list[dict[str, Any]]:
    if model_name == "lightgbm_meta":
        if grid_kind == "paper":
            grid = list(
                ParameterGrid(
                    {
                        "n_estimators": [400, 700, 1000],
                        "learning_rate": [0.015, 0.025, 0.04],
                        "num_leaves": [7, 15, 31],
                        "max_depth": [2, 3, 4, 5],
                        "min_child_samples": [10, 20, 40, 80],
                        "subsample": [0.8, 0.9, 1.0],
                        "colsample_bytree": [0.8, 0.9, 1.0],
                        "reg_alpha": [0.0, 0.05, 0.2],
                        "reg_lambda": [0.0, 0.1, 0.5],
                    }
                )
            )
        elif grid_kind == "full":
            grid = list(
                ParameterGrid(
                    {
                        "n_estimators": [500, 800],
                        "learning_rate": [0.02, 0.03],
                        "num_leaves": [15, 31],
                        "max_depth": [3, 4, 5],
                        "min_child_samples": [15, 25, 40],
                        "subsample": [0.85, 1.0],
                        "colsample_bytree": [0.85, 1.0],
                    }
                )
            )
        else:
            grid = list(
                ParameterGrid(
                    {
                        "n_estimators": [500],
                        "learning_rate": [0.03],
                        "num_leaves": [15, 31],
                        "max_depth": [3, 4],
                        "min_child_samples": [20],
                        "subsample": [1.0],
                        "colsample_bytree": [1.0],
                    }
                )
            )
        return cap_grid(grid, max_combinations)

    if model_name == "extra_trees_meta":
        if grid_kind == "paper":
            grid = list(
                ParameterGrid(
                    {
                        "n_estimators": [500, 900, 1300],
                        "max_depth": [None, 3, 5, 8, 12],
                        "min_samples_leaf": [1, 2, 4, 8],
                        "max_features": ["sqrt", "log2", None],
                    }
                )
            )
        elif grid_kind == "full":
            grid = list(
                ParameterGrid(
                    {
                        "n_estimators": [500, 900],
                        "max_depth": [None, 4, 8],
                        "min_samples_leaf": [1, 2, 4],
                        "max_features": ["sqrt", None],
                    }
                )
            )
        else:
            grid = list(
                ParameterGrid(
                    {
                        "n_estimators": [500],
                        "max_depth": [None, 6],
                        "min_samples_leaf": [1, 2],
                        "max_features": ["sqrt"],
                    }
                )
            )
        return cap_grid(grid, max_combinations)

    raise ValueError(f"Unsupported meta model: {model_name}")


def build_model(model_name: str, params: dict[str, Any], seed: int) -> Any:
    if model_name == "lightgbm_meta":
        return LGBMClassifier(
            **params,
            class_weight="balanced",
            random_state=seed,
            n_jobs=2,
            verbose=-1,
        )
    if model_name == "extra_trees_meta":
        return ExtraTreesClassifier(
            **params,
            class_weight="balanced",
            random_state=seed,
            n_jobs=2,
        )
    raise ValueError(f"Unsupported meta model: {model_name}")


def split_folds(y: pd.Series, groups: pd.Series, n_folds: int, seed: int):
    if groups.nunique() >= n_folds:
        splitter = GroupKFold(n_splits=n_folds)
        splits = list(splitter.split(np.zeros(len(y)), y, groups))
        if all(y.iloc[val_idx].nunique() == 2 for _, val_idx in splits):
            return splits, "GroupKFold"
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y)), "StratifiedKFold"


def best_f1_threshold(y_true: pd.Series | np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[int(np.nanargmax(f1[:-1]))])


def evaluate_scores(y_true: pd.Series | np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float | int]:
    pred = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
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


def tune_model(
    model_name: str,
    feature_set: str,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    grid_kind: str,
    n_folds: int,
    optimize_metric: str,
    max_combinations: int,
    seeds: list[int],
) -> tuple[list[dict[str, Any]], dict[str, Any], np.ndarray]:
    splits, split_strategy = split_folds(y, groups, n_folds, seeds[0])
    rows: list[dict[str, Any]] = []
    best_row: dict[str, Any] | None = None
    best_oof: np.ndarray | None = None

    for params in param_grid(model_name, grid_kind, max_combinations):
        start = time.time()
        oof_sum = np.zeros(len(X), dtype=float)
        seed_metrics = []
        for seed in seeds:
            seed_oof = np.zeros(len(X), dtype=float)
            seed_splits, _ = split_folds(y, groups, n_folds, seed)
            for train_idx, val_idx in seed_splits:
                model = build_model(model_name, params, seed)
                model.fit(X.iloc[train_idx], y.iloc[train_idx])
                seed_oof[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]
            seed_threshold = best_f1_threshold(y, seed_oof)
            seed_metrics.append(evaluate_scores(y, seed_oof, seed_threshold))
            oof_sum += seed_oof

        oof = oof_sum / len(seeds)

        threshold = best_f1_threshold(y, oof)
        metrics = evaluate_scores(y, oof, threshold)
        seed_metric_df = pd.DataFrame(seed_metrics)
        row = {
            "model": model_name,
            "feature_set": feature_set,
            "split_strategy": split_strategy,
            "grid": grid_kind,
            "seeds_json": json.dumps(seeds),
            "n_seeds": len(seeds),
            "elapsed_seconds": round(time.time() - start, 3),
            "params_json": json.dumps(params, sort_keys=True),
            **metrics,
            "seed_mean_f1": float(seed_metric_df["f1"].mean()),
            "seed_std_f1": float(seed_metric_df["f1"].std(ddof=0)),
            "seed_mean_roc_auc": float(seed_metric_df["roc_auc"].mean()),
            "seed_std_roc_auc": float(seed_metric_df["roc_auc"].std(ddof=0)),
        }
        rows.append(row)
        if best_row is None or (float(row[optimize_metric]), float(row["f1"])) > (
            float(best_row[optimize_metric]),
            float(best_row["f1"]),
        ):
            best_row = row
            best_oof = oof.copy()

        print(
            f"{feature_set} {model_name} params={params} {optimize_metric}={row[optimize_metric]:.4f} "
            f"f1={row['f1']:.4f} auc={row['roc_auc']:.4f}",
            flush=True,
        )

    if best_row is None or best_oof is None:
        raise RuntimeError(f"No meta tuning result produced for {model_name}/{feature_set}")
    return rows, best_row, best_oof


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


def write_summary(best_df: pd.DataFrame, args: argparse.Namespace, dataset: Path) -> None:
    cols = ["model", "feature_set", "threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "avg_precision", "brier"]
    lines = [
        "# Case 11 Meta-Model Hyperparameter Tuning Summary",
        "",
        "This study tunes the selected final-layer families: LightGBM and ExtraTrees.",
        "",
        f"Dataset: `{dataset}`",
        f"Grid: `{args.grid}`",
        f"Folds: `{args.folds}`",
        f"Optimization metric: `{args.optimize_metric}`",
        "",
        "## Best Rows",
        "",
        markdown_table(best_df[cols]),
        "",
        "The final threshold is selected in Case 12 from the OOF scores saved here.",
        "",
    ]
    (RESULTS_DIR / "meta_tuning_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--grid", choices=["quick", "full", "paper"], default="quick")
    parser.add_argument("--feature-sets", default="no5")
    parser.add_argument("--optimize-metric", choices=["roc_auc", "f1", "avg_precision"], default="f1")
    parser.add_argument("--seeds", default="42")
    parser.add_argument(
        "--max-combinations",
        type=int,
        default=0,
        help="Deterministically sample at most this many parameter combinations per model/feature set; 0 means no cap.",
    )
    args = parser.parse_args()

    dataset = Path(args.dataset)
    if not dataset.exists():
        raise FileNotFoundError(f"Meta input dataset not found: {dataset}. Run Case 10 first.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(dataset)
    y = df["target"].astype(int)
    groups = df["host_star_id"].astype(str)
    seeds = parse_seeds(args.seeds)

    rows: list[dict[str, Any]] = []
    best_rows: list[dict[str, Any]] = []
    oof_output = df[["row_index", "host_star_id", "source_mission", "target"]].copy()
    if "planet_density_plausible" in df.columns:
        oof_output["planet_density_plausible"] = df["planet_density_plausible"]

    for feature_set in parse_feature_sets(args.feature_sets):
        X = base_features(df, feature_set)
        for model_name in ["lightgbm_meta", "extra_trees_meta"]:
            model_rows, best_row, best_oof = tune_model(
                model_name,
                feature_set,
                X,
                y,
                groups,
                args.grid,
                args.folds,
                args.optimize_metric,
                args.max_combinations,
                seeds,
            )
            rows.extend(model_rows)
            best_rows.append(best_row)
            oof_output[f"{model_name}_{feature_set}_oof"] = best_oof

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(RESULTS_DIR / "meta_tuning_metrics.csv", index=False)

    best_df = pd.DataFrame(best_rows)
    best_df = best_df.sort_values([args.optimize_metric, "f1"], ascending=[False, False]).reset_index(drop=True)
    best_df.to_csv(RESULTS_DIR / "meta_tuning_best_metrics.csv", index=False)

    best_by_model = (
        metrics_df.sort_values(["model", args.optimize_metric, "f1"], ascending=[True, False, False])
        .groupby("model", as_index=False)
        .head(1)
    )
    payload = {
        "dataset": str(dataset),
        "grid": args.grid,
        "folds": args.folds,
        "max_combinations": args.max_combinations,
        "seeds": seeds,
        "feature_sets": parse_feature_sets(args.feature_sets),
        "optimize_metric": args.optimize_metric,
        "overall_best": json.loads(best_df.iloc[0].to_json()),
        "best_by_model": {
            row["model"]: {
                "feature_set": row["feature_set"],
                "params": json.loads(row["params_json"]),
                "metrics": {
                    "roc_auc": row["roc_auc"],
                    "f1": row["f1"],
                    "precision": row["precision"],
                    "recall": row["recall"],
                    "threshold": row["threshold"],
                },
            }
            for row in best_by_model.to_dict(orient="records")
        },
    }
    (RESULTS_DIR / "best_meta_params.json").write_text(json.dumps(to_builtin(payload), indent=2), encoding="utf-8")

    best_cols = []
    for row in best_by_model.to_dict(orient="records"):
        best_cols.append(f"{row['model']}_{row['feature_set']}_oof")
    if len(best_cols) >= 2:
        oof_output["mean_best_meta_oof"] = oof_output[best_cols].mean(axis=1)
    oof_output.to_csv(RESULTS_DIR / "meta_tuning_oof_predictions.csv", index=False)

    config = {
        "dataset": str(dataset),
        "folds": args.folds,
        "grid": args.grid,
        "max_combinations": args.max_combinations,
        "seeds": seeds,
        "feature_sets": parse_feature_sets(args.feature_sets),
        "models": ["lightgbm_meta", "extra_trees_meta"],
        "optimize_metric": args.optimize_metric,
    }
    (RESULTS_DIR / "meta_tuning_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    write_summary(best_df, args, dataset)

    print(f"Saved metrics: {RESULTS_DIR / 'meta_tuning_metrics.csv'}")
    print(f"Saved best params: {RESULTS_DIR / 'best_meta_params.json'}")
    print(f"Saved OOF predictions: {RESULTS_DIR / 'meta_tuning_oof_predictions.csv'}")


if __name__ == "__main__":
    main()
