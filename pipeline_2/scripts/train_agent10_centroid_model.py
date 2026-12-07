#!/usr/bin/env python3.12
"""Train Agent 10 from extracted centroid/crowding features."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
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
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import PIPELINE_AGENTS_DIR, PIPELINE_DIR, PROCESSED_DATA_PATH, REPO_ROOT  # noqa: E402

PHASE3_PATH = PROCESSED_DATA_PATH
AGENT10_DIR = PIPELINE_AGENTS_DIR / "agent_10_centroid_pixel_contamination"
RESULTS_DIR = AGENT10_DIR / "results"
MODELS_DIR = AGENT10_DIR / "models"

PROB_OOF = "agent_10_centroid_pixel_contamination_oof_probability"
PROB_FULL = "agent_10_centroid_pixel_contamination_full_probability"

FEATURE_COLUMNS = [
    "agent_10_has_local_centroid",
    "agent_10_local_raw_fits_count",
    "agent_10_crowdsap_mean",
    "agent_10_flfrcsap_mean",
    "agent_10_quality_bad_fraction",
    "agent_10_in_transit_points",
    "agent_10_centroid_shift_px",
    "agent_10_centroid_shift_sigma",
    "agent_10_centroid_scatter_px",
    "agent_10_off_target_risk",
    "agent_10_pixel_contamination_score",
    "agent_10_centroid_consistency_score",
    "agent_10_difference_image_confidence",
]

EXTRA_COLUMNS = [
    *FEATURE_COLUMNS,
    "agent_10_missing_raw_fits_flag",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features", type=Path, default=RESULTS_DIR / "oof_predictions.csv"
    )
    parser.add_argument("--phase3", type=Path, default=PHASE3_PATH)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--include-missing-in-training",
        action="store_true",
        help="By default missing raw FITS rows are kept neutral and excluded from Agent10 training.",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run a compact model/weight search before fitting final Agent10 models.",
    )
    parser.add_argument(
        "--optimize-metric",
        choices=["roc_auc", "avg_precision", "f1"],
        default="roc_auc",
        help="Metric used to select tuned Agent10 candidates and ensemble weights.",
    )
    parser.add_argument(
        "--weight-step",
        type=float,
        default=0.1,
        help="Coarse grid step for tuned ensemble weights.",
    )
    return parser.parse_args()


def build_model(
    model_name: str, random_state: int = 42, params: dict[str, Any] | None = None
) -> Any:
    params = params or {}
    if model_name == "lightgbm":
        from lightgbm import LGBMClassifier

        model_params = {
            "n_estimators": 500,
            "learning_rate": 0.02,
            "num_leaves": 15,
            "max_depth": 4,
            "min_child_samples": 25,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "reg_lambda": 0.5,
            "class_weight": "balanced",
            "random_state": random_state,
            "n_jobs": -1,
            "verbose": -1,
        }
        model_params.update(params)
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    LGBMClassifier(**model_params),
                ),
            ]
        )
    if model_name == "extra_trees":
        model_params = {
            "n_estimators": 600,
            "max_depth": 6,
            "min_samples_leaf": 5,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "random_state": random_state,
            "n_jobs": -1,
        }
        model_params.update(params)
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    ExtraTreesClassifier(**model_params),
                ),
            ]
        )
    if model_name == "logistic":
        model_params = {
            "C": 0.5,
            "max_iter": 2000,
            "class_weight": "balanced",
            "solver": "lbfgs",
            "random_state": random_state,
        }
        model_params.update(params)
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(**model_params),
                ),
            ]
        )
    raise ValueError(f"Unknown model: {model_name}")


def split_folds(y: pd.Series, groups: pd.Series, n_folds: int):
    if groups.nunique() >= n_folds:
        splitter = GroupKFold(n_splits=n_folds)
        splits = list(splitter.split(np.zeros(len(y)), y, groups))
        if all(y.iloc[val_idx].nunique() == 2 for _, val_idx in splits):
            return splits, "GroupKFold"
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    return list(splitter.split(np.zeros(len(y)), y)), "StratifiedKFold"


def best_f1_threshold(y_true: pd.Series, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[int(np.nanargmax(f1[:-1]))])


def evaluate(
    y_true: pd.Series, scores: np.ndarray, threshold: float
) -> dict[str, float | int]:
    y_pred = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "threshold": float(threshold),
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


def default_model_configs() -> list[dict[str, Any]]:
    return [
        {
            "key": "lightgbm_default",
            "model_name": "lightgbm",
            "params": {},
            "family": "lightgbm",
        },
        {
            "key": "extra_trees_default",
            "model_name": "extra_trees",
            "params": {},
            "family": "extra_trees",
        },
        {
            "key": "logistic_default",
            "model_name": "logistic",
            "params": {},
            "family": "logistic",
        },
    ]


def tuned_model_configs() -> list[dict[str, Any]]:
    return [
        *default_model_configs(),
        {
            "key": "lightgbm_shallow_regularized",
            "model_name": "lightgbm",
            "family": "lightgbm",
            "params": {
                "n_estimators": 700,
                "learning_rate": 0.015,
                "num_leaves": 7,
                "max_depth": 3,
                "reg_lambda": 2.0,
            },
        },
        {
            "key": "lightgbm_deeper",
            "model_name": "lightgbm",
            "family": "lightgbm",
            "params": {
                "n_estimators": 700,
                "learning_rate": 0.015,
                "num_leaves": 31,
                "max_depth": 5,
                "min_child_samples": 15,
            },
        },
        {
            "key": "lightgbm_recall_bias",
            "model_name": "lightgbm",
            "family": "lightgbm",
            "params": {
                "n_estimators": 600,
                "learning_rate": 0.02,
                "num_leaves": 15,
                "max_depth": 4,
                "scale_pos_weight": 1.35,
            },
        },
        {
            "key": "extra_trees_deeper",
            "model_name": "extra_trees",
            "family": "extra_trees",
            "params": {
                "n_estimators": 900,
                "max_depth": 10,
                "min_samples_leaf": 3,
                "max_features": 0.8,
            },
        },
        {
            "key": "extra_trees_leaf2",
            "model_name": "extra_trees",
            "family": "extra_trees",
            "params": {
                "n_estimators": 900,
                "max_depth": 8,
                "min_samples_leaf": 2,
                "max_features": "sqrt",
            },
        },
        {
            "key": "logistic_c02",
            "model_name": "logistic",
            "family": "logistic",
            "params": {"C": 0.2},
        },
        {
            "key": "logistic_c1",
            "model_name": "logistic",
            "family": "logistic",
            "params": {"C": 1.0},
        },
    ]


def score_for_metric(y_true: pd.Series, scores: np.ndarray, metric: str) -> float:
    if metric == "roc_auc":
        return float(roc_auc_score(y_true, scores))
    if metric == "avg_precision":
        return float(average_precision_score(y_true, scores))
    if metric == "f1":
        return float(evaluate(y_true, scores, best_f1_threshold(y_true, scores))["f1"])
    raise ValueError(f"Unknown optimize metric: {metric}")


def fit_predict_ensemble(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_pred: pd.DataFrame,
    seed: int,
    configs: list[dict[str, Any]] | None = None,
    weights: dict[str, float] | None = None,
) -> np.ndarray:
    if configs is None:
        configs = default_model_configs()
        weights = {
            "lightgbm_default": 0.45,
            "extra_trees_default": 0.35,
            "logistic_default": 0.20,
        }
    weights = weights or {config["key"]: 1.0 / len(configs) for config in configs}
    scores = np.zeros(len(X_pred), dtype=float)
    total = 0.0
    for config in configs:
        weight = float(weights.get(config["key"], 0.0))
        if weight <= 0:
            continue
        model = build_model(config["model_name"], seed, config.get("params", {}))
        model.fit(X_train, y_train)
        scores += model.predict_proba(X_pred)[:, 1] * weight
        total += weight
    return scores / max(total, 1e-12)


def train_full_models(
    X: pd.DataFrame,
    y: pd.Series,
    models_dir: Path,
    configs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    models_dir.mkdir(parents=True, exist_ok=True)
    models: dict[str, Any] = {}
    configs = configs or default_model_configs()
    for config in configs:
        model = build_model(config["model_name"], 42, config.get("params", {}))
        model.fit(X, y)
        models[config["key"]] = model
        with (models_dir / f"{config['key']}.pkl").open("wb") as f:
            pickle.dump(model, f)
    return models


def ensemble_predict(
    models: dict[str, Any], X: pd.DataFrame, weights: dict[str, float] | None = None
) -> np.ndarray:
    weights = weights or {
        "lightgbm_default": 0.45,
        "extra_trees_default": 0.35,
        "logistic_default": 0.20,
    }
    scores = np.zeros(len(X), dtype=float)
    total = 0.0
    for name, model in models.items():
        weight = float(weights.get(name, 0.0))
        if weight <= 0:
            continue
        scores += model.predict_proba(X)[:, 1] * weight
        total += weight
    return scores / max(total, 1e-12)


def fit_oof_single_model(
    X: pd.DataFrame,
    y: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
    config: dict[str, Any],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    oof = np.zeros(len(X), dtype=float)
    fold_rows: list[dict[str, Any]] = []
    for fold_idx, (fit_idx, val_idx) in enumerate(splits, start=1):
        model = build_model(
            config["model_name"], 1000 + fold_idx, config.get("params", {})
        )
        model.fit(X.iloc[fit_idx], y.iloc[fit_idx])
        scores = model.predict_proba(X.iloc[val_idx])[:, 1]
        oof[val_idx] = scores
        fold_rows.append(
            {
                "candidate": config["key"],
                "family": config["family"],
                "fold": fold_idx,
                **evaluate(
                    y.iloc[val_idx], scores, best_f1_threshold(y.iloc[val_idx], scores)
                ),
            }
        )
    return oof, fold_rows


def weight_grid(keys: list[str], step: float) -> list[dict[str, float]]:
    if len(keys) == 1:
        return [{keys[0]: 1.0}]
    step = min(max(step, 0.05), 0.5)
    units = int(round(1.0 / step))
    combos: list[dict[str, float]] = []
    for values in product(range(units + 1), repeat=len(keys)):
        if sum(values) != units:
            continue
        if not any(values):
            continue
        combos.append(
            {key: value / units for key, value in zip(keys, values, strict=True)}
        )
    return combos


def tune_agent10(
    X: pd.DataFrame,
    y: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
    optimize_metric: str,
    weight_step: float,
) -> tuple[
    np.ndarray,
    list[dict[str, Any]],
    dict[str, float],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    oof_by_key: dict[str, np.ndarray] = {}
    config_by_key: dict[str, dict[str, Any]] = {}
    tuning_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    for config in tuned_model_configs():
        oof, model_fold_rows = fit_oof_single_model(X, y, splits, config)
        oof_by_key[config["key"]] = oof
        config_by_key[config["key"]] = config
        fold_rows.extend(model_fold_rows)
        threshold = best_f1_threshold(y, oof)
        metrics = evaluate(y, oof, threshold)
        tuning_rows.append(
            {
                "candidate": config["key"],
                "family": config["family"],
                "model_name": config["model_name"],
                "params_json": json.dumps(config.get("params", {}), sort_keys=True),
                "selection_metric": score_for_metric(y, oof, optimize_metric),
                **metrics,
            }
        )
        print(f"Agent 10 tuned candidate done: {config['key']}")

    tuning_df = pd.DataFrame(tuning_rows)
    selected_keys: list[str] = []
    for family, group in tuning_df.groupby("family", sort=False):
        best_row = group.sort_values(
            ["selection_metric", "roc_auc", "f1"], ascending=False
        ).iloc[0]
        selected_keys.append(str(best_row["candidate"]))

    best_weights: dict[str, float] = {
        key: 1.0 / len(selected_keys) for key in selected_keys
    }
    best_score = -np.inf
    best_oof = np.zeros(len(y), dtype=float)
    for weights in weight_grid(selected_keys, weight_step):
        blended = np.zeros(len(y), dtype=float)
        for key, weight in weights.items():
            blended += oof_by_key[key] * weight
        score = score_for_metric(y, blended, optimize_metric)
        if score > best_score:
            best_score = score
            best_weights = weights
            best_oof = blended

    selected_configs = [
        config_by_key[key] for key in selected_keys if best_weights.get(key, 0.0) > 0
    ]
    best_weights = {key: weight for key, weight in best_weights.items() if weight > 0}
    tuning_rows.append(
        {
            "candidate": "selected_weighted_ensemble",
            "family": "ensemble",
            "model_name": "weighted_blend",
            "params_json": json.dumps(best_weights, sort_keys=True),
            "selection_metric": best_score,
            **evaluate(y, best_oof, best_f1_threshold(y, best_oof)),
        }
    )
    return best_oof, selected_configs, best_weights, tuning_rows, fold_rows


def main() -> None:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)

    feature_df = pd.read_csv(args.features)
    phase = pd.read_csv(args.phase3).reset_index(names="row_index")
    df = phase[["row_index", "host_star_id", "source_mission", "target"]].merge(
        feature_df[["row_index", *EXTRA_COLUMNS]],
        on="row_index",
        how="left",
        validate="one_to_one",
    )
    for col in EXTRA_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    train_mask = np.ones(len(df), dtype=bool)
    if not args.include_missing_in_training:
        train_mask = df["agent_10_missing_raw_fits_flag"].fillna(1).eq(0).to_numpy()
    train_df = df.loc[train_mask].copy()
    active_features = [
        feature
        for feature in FEATURE_COLUMNS
        if pd.to_numeric(train_df[feature], errors="coerce").notna().any()
    ]
    if not active_features:
        raise ValueError("No usable Agent 10 features were available for training.")
    X_train_all = train_df[active_features].copy()
    y_train_all = train_df["target"].astype(int)
    groups = train_df["host_star_id"].astype(str)

    oof_local = np.zeros(len(train_df), dtype=float)
    fold_rows: list[dict[str, Any]] = []
    splits, split_strategy = split_folds(y_train_all, groups, args.folds)
    selected_configs = default_model_configs()
    ensemble_weights = {
        "lightgbm_default": 0.45,
        "extra_trees_default": 0.35,
        "logistic_default": 0.20,
    }
    tuning_rows: list[dict[str, Any]] = []
    if args.tune:
        oof_local, selected_configs, ensemble_weights, tuning_rows, fold_rows = (
            tune_agent10(
                X_train_all,
                y_train_all,
                splits,
                args.optimize_metric,
                args.weight_step,
            )
        )
        print(
            f"Agent 10 selected configs: {[config['key'] for config in selected_configs]}"
        )
        print(f"Agent 10 selected weights: {ensemble_weights}")
    else:
        for fold_idx, (fit_idx, val_idx) in enumerate(splits, start=1):
            fold_scores = fit_predict_ensemble(
                X_train_all.iloc[fit_idx],
                y_train_all.iloc[fit_idx],
                X_train_all.iloc[val_idx],
                seed=42 + fold_idx,
            )
            oof_local[val_idx] = fold_scores
            fold_threshold = best_f1_threshold(y_train_all.iloc[val_idx], fold_scores)
            fold_rows.append(
                {
                    "fold": fold_idx,
                    **evaluate(y_train_all.iloc[val_idx], fold_scores, fold_threshold),
                }
            )
            print(f"Agent 10 fold {fold_idx}/{len(splits)} done")

    oof_scores = np.full(len(df), 0.5, dtype=float)
    oof_scores[np.where(train_mask)[0]] = oof_local
    models = train_full_models(
        X_train_all, y_train_all, args.models_dir, selected_configs
    )
    full_scores = np.full(len(df), 0.5, dtype=float)
    full_scores[np.where(train_mask)[0]] = ensemble_predict(
        models, X_train_all, ensemble_weights
    )

    local_threshold = best_f1_threshold(y_train_all, oof_local)
    all_threshold = best_f1_threshold(df["target"].astype(int), oof_scores)
    metrics = {
        "split_strategy": split_strategy,
        "folds": args.folds,
        "tuned": bool(args.tune),
        "optimize_metric": args.optimize_metric if args.tune else None,
        "training_rows": int(train_mask.sum()),
        "neutral_missing_rows": int((~train_mask).sum()),
        "local_oof": evaluate(y_train_all, oof_local, local_threshold),
        "all_rows_oof": evaluate(df["target"].astype(int), oof_scores, all_threshold),
        "fold_metrics": fold_rows,
        "tuning_results": tuning_rows,
        "selected_configs": selected_configs,
        "ensemble_weights": ensemble_weights,
        "feature_columns": FEATURE_COLUMNS,
        "active_feature_columns": active_features,
    }

    out_base = df[["row_index", *EXTRA_COLUMNS]].copy()
    oof_out = out_base.copy()
    oof_out.insert(1, PROB_OOF, oof_scores)
    full_out = out_base.copy()
    full_out.insert(1, PROB_FULL, full_scores)

    oof_path = args.results_dir / "oof_predictions.csv"
    full_path = args.results_dir / "full_model_predictions.csv"
    metrics_path = args.results_dir / "metrics.json"
    oof_out.to_csv(oof_path, index=False)
    full_out.to_csv(full_path, index=False)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if tuning_rows:
        pd.DataFrame(tuning_rows).to_csv(
            args.results_dir / "agent10_tuning_results.csv", index=False
        )
    print(f"Saved Agent 10 trained OOF predictions: {oof_path}")
    print(f"Saved Agent 10 trained full predictions: {full_path}")
    print(f"Saved Agent 10 metrics: {metrics_path}")
    print(
        json.dumps(
            {
                k: metrics[k]
                for k in [
                    "training_rows",
                    "neutral_missing_rows",
                    "local_oof",
                    "all_rows_oof",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
