#!/usr/bin/env python3.12
"""Train Pipeline 2 specialist agents with group-aware OOF predictions."""

from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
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
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    N_JOBS,
    AGENT_CONFIGS,
    N_FOLDS,
    N_REPEATS,
    PIPELINE_AGENTS_DIR,
    PIPELINE_DISABLED_AGENTS,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    REPEAT_SEEDS,
    SOURCE_AGENTS_DIR,
)
from feature_engineering import (
    SYSTEM_CONTEXT_FEATURES,
    add_agent_domain_evidence_features,
    add_engineered_features,
    add_system_context_features,
    add_system_context_features_split_aware,
)


def is_trainable_agent(agent_name: str) -> bool:
    if agent_name in PIPELINE_DISABLED_AGENTS:
        return False
    return not bool(AGENT_CONFIGS[agent_name].get("external_predictions", False))


def module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def parse_agents(raw_value: str | None) -> list[str]:
    if not raw_value or raw_value == "all":
        return [agent for agent in AGENT_CONFIGS if is_trainable_agent(agent)]
    requested = [item.strip() for item in raw_value.split(",") if item.strip()]
    unknown = sorted(set(requested) - set(AGENT_CONFIGS))
    if unknown:
        raise ValueError(f"Unknown agents: {unknown}")
    disabled = sorted(set(requested) & PIPELINE_DISABLED_AGENTS)
    if disabled:
        raise ValueError(f"Disabled Pipeline 2 agents requested: {disabled}")
    external = [agent for agent in requested if not is_trainable_agent(agent)]
    if external:
        raise ValueError(
            "External agents are not trained from catalog CSVs by this script: "
            f"{external}. Run case_08 or provide prediction CSVs instead."
        )
    return requested


def build_model(model_name: str, params: dict[str, Any] | None = None, random_state: int = RANDOM_STATE) -> Any:
    params = dict(params or {})
    if model_name == "catboost":
        if module_available("catboost"):
            from catboost import CatBoostClassifier

            return CatBoostClassifier(
                iterations=params.pop("iterations", 700),
                learning_rate=params.pop("learning_rate", 0.03),
                depth=params.pop("depth", 6),
                l2_leaf_reg=params.pop("l2_leaf_reg", 3),
                loss_function="Logloss",
                auto_class_weights="Balanced",
                random_seed=random_state,
                thread_count=N_JOBS,
                verbose=False,
                allow_writing_files=False,
                **params,
            )
        model_name = "lightgbm"

    if model_name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=params.pop("n_estimators", 700),
            learning_rate=params.pop("learning_rate", 0.03),
            num_leaves=params.pop("num_leaves", 64),
            class_weight="balanced",
            random_state=random_state,
            n_jobs=N_JOBS,
            verbose=-1,
            **params,
        )

    if model_name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=params.pop("n_estimators", 700),
            learning_rate=params.pop("learning_rate", 0.03),
            max_depth=params.pop("max_depth", 5),
            subsample=params.pop("subsample", 0.85),
            colsample_bytree=params.pop("colsample_bytree", 0.85),
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=random_state,
            n_jobs=N_JOBS,
            **params,
        )

    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=params.pop("n_estimators", 500),
            max_depth=params.pop("max_depth", None),
            min_samples_leaf=params.pop("min_samples_leaf", 2),
            max_features=params.pop("max_features", "sqrt"),
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=N_JOBS,
            **params,
        )

    if model_name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=params.pop("n_estimators", 500),
            max_depth=params.pop("max_depth", None),
            min_samples_leaf=params.pop("min_samples_leaf", 2),
            max_features=params.pop("max_features", "sqrt"),
            class_weight="balanced",
            random_state=random_state,
            n_jobs=N_JOBS,
            **params,
        )

    if model_name == "logistic_regression":
        # sklearn >=1.8 deprecates explicitly setting penalty='l2'; the default
        # is already L2, so keep tuned C while avoiding noisy warnings.
        penalty = params.pop("penalty", None)
        if penalty not in (None, "l2"):
            params["penalty"] = penalty
        return LogisticRegression(
            C=params.pop("C", 1.0),
            max_iter=2000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=random_state,
            **params,
        )

    raise ValueError(f"Unsupported model: {model_name}")


def build_pipeline(
    model_name: str,
    X: pd.DataFrame,
    model_params: dict[str, Any] | None = None,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    categorical_cols = [col for col in X.columns if X[col].dtype == "object"]
    numeric_cols = [col for col in X.columns if col not in categorical_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[("preprocess", preprocessor), ("model", build_model(model_name, model_params, random_state))]
    )


def append_engineered_columns(df: pd.DataFrame, required_features: list[str]) -> pd.DataFrame:
    missing = [feature for feature in required_features if feature not in df.columns]
    needs_system_context_sources = any(feature in SYSTEM_CONTEXT_FEATURES for feature in required_features)
    system_context_source_columns = ["period", "depth", "snr", "planet_radius", "duration"]
    if needs_system_context_sources:
        missing.extend(
            column
            for column in system_context_source_columns
            if column not in df.columns and column not in missing
        )
    if not missing:
        return df

    base = pd.read_csv(PROCESSED_DATA_PATH)
    engineered = add_system_context_features(
        add_agent_domain_evidence_features(add_engineered_features(base))
    )
    if len(engineered) != len(df):
        raise ValueError(
            f"Cannot append engineered features: source rows={len(df)} processed rows={len(engineered)}"
        )

    unavailable = [feature for feature in missing if feature not in engineered.columns]
    if unavailable:
        raise ValueError(f"Missing required engineered features: {unavailable}")

    out = df.copy()
    for feature in missing:
        out[feature] = engineered[feature].to_numpy()
    return out


def build_agent_estimators(
    config: dict[str, Any],
    X: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> list[dict[str, Any]]:
    if config.get("ensemble_models"):
        entries = []
        for item in config["ensemble_models"]:
            entries.append(
                {
                    "name": item.get("name", item["model"]),
                    "model": item["model"],
                    "weight": float(item.get("weight", 1.0)),
                    "pipeline": build_pipeline(item["model"], X, item.get("model_params"), random_state),
                }
            )
        weight_sum = sum(max(entry["weight"], 0.0) for entry in entries)
        if weight_sum <= 0:
            raise ValueError(f"Invalid ensemble weights for {config['display']}")
        return entries

    return [
        {
            "name": str(config["model"]),
            "model": str(config["model"]),
            "weight": 1.0,
            "pipeline": build_pipeline(str(config["model"]), X, config.get("model_params"), random_state),
        }
    ]


def fit_estimators_and_predict(
    estimators: list[dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_pred: pd.DataFrame,
) -> np.ndarray:
    weighted_scores = np.zeros(len(X_pred), dtype=float)
    weight_sum = 0.0
    for entry in estimators:
        entry["pipeline"].fit(X_train, y_train)
        scores = entry["pipeline"].predict_proba(X_pred)[:, 1]
        weight = max(float(entry["weight"]), 0.0)
        weighted_scores += scores * weight
        weight_sum += weight
    return weighted_scores / max(weight_sum, 1e-12)


def split_folds(y: pd.Series, groups: pd.Series, n_folds: int, random_state: int = RANDOM_STATE):
    if groups.nunique() >= n_folds:
        try:
            splitter = GroupKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        except TypeError:
            splitter = GroupKFold(n_splits=n_folds)
        splits = list(splitter.split(np.zeros(len(y)), y, groups))
        if all(y.iloc[val_idx].nunique() == 2 for _, val_idx in splits):
            return splits, "GroupKFold"

    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    return list(splitter.split(np.zeros(len(y)), y)), "StratifiedKFold"


def best_f1_threshold(y_true: pd.Series, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[int(np.nanargmax(f1[:-1]))])


def evaluate_scores(y_true: pd.Series, scores: np.ndarray, threshold: float) -> dict[str, float | int]:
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


def _has_system_context_features(features: list[str]) -> bool:
    return any(f in SYSTEM_CONTEXT_FEATURES for f in features)


def train_agent(agent_name: str, n_folds: int, n_repeats: int = N_REPEATS) -> dict[str, Any]:
    config = AGENT_CONFIGS[agent_name]
    agent_source_path = SOURCE_AGENTS_DIR / agent_name / f"{agent_name}_data.csv"
    agent_out_dir = PIPELINE_AGENTS_DIR / agent_name
    models_dir = agent_out_dir / "models"
    results_dir = agent_out_dir / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(agent_source_path)
    features = config["features"]
    df = append_engineered_columns(df, features)
    X_base = df[features].copy()
    y = df["target"].astype(int)
    groups = df["host_star_id"].astype(str)

    uses_sys_ctx = _has_system_context_features(features)
    sys_ctx_cols = [f for f in features if f in SYSTEM_CONTEXT_FEATURES]
    non_sys_ctx_features = [f for f in features if f not in SYSTEM_CONTEXT_FEATURES]

    # Accumulated OOF across repeats
    oof_accum = np.zeros(len(df), dtype=float)
    all_fold_rows = []
    split_strategy = "unknown"

    start = time.time()
    for rep_idx, seed in enumerate(REPEAT_SEEDS[:n_repeats]):
        splits, split_strategy = split_folds(y, groups, n_folds, random_state=seed)
        oof_rep = np.zeros(len(df), dtype=float)

        for fold_idx, (train_idx, val_idx) in enumerate(splits, start=1):
            # Fold-aware system-context feature computation
            if uses_sys_ctx:
                X_fold = add_system_context_features_split_aware(df, train_idx, val_idx)
                X_fold_features = X_fold[features].copy()
            else:
                X_fold_features = X_base.copy()

            estimators = build_agent_estimators(config, X_fold_features.iloc[train_idx], random_state=seed)
            fold_scores = fit_estimators_and_predict(
                estimators,
                X_fold_features.iloc[train_idx],
                y.iloc[train_idx],
                X_fold_features.iloc[val_idx],
            )
            oof_rep[val_idx] = fold_scores

            fold_threshold = best_f1_threshold(y.iloc[val_idx], fold_scores)
            fold_metrics = evaluate_scores(y.iloc[val_idx], fold_scores, fold_threshold)
            all_fold_rows.append({"repeat": rep_idx + 1, "fold": fold_idx, **fold_metrics})

            with open(models_dir / f"fold_{fold_idx}_rep_{rep_idx}.pkl", "wb") as handle:
                pickle.dump(estimators, handle)
            print(
                f"{agent_name} rep {rep_idx + 1}/{n_repeats} fold {fold_idx}/{len(splits)} "
                f"done | AUC={fold_metrics['roc_auc']:.4f}"
            )

        oof_accum += oof_rep

    # Average OOF across repeats
    oof = oof_accum / n_repeats

    threshold = best_f1_threshold(y, oof)
    oof_metrics_default = evaluate_scores(y, oof, 0.5)
    oof_metrics_best = evaluate_scores(y, oof, threshold)

    # Final model: train on all data (with global system-context features)
    if uses_sys_ctx:
        X_final = add_system_context_features(df)[features].copy()
    else:
        X_final = X_base.copy()

    # Average full predictions across N_REPEATS final models
    full_scores_accum = np.zeros(len(df), dtype=float)
    for rep_idx, seed in enumerate(REPEAT_SEEDS[:n_repeats]):
        final_model = build_agent_estimators(config, X_final, random_state=seed)
        rep_scores = fit_estimators_and_predict(final_model, X_final, y, X_final)
        full_scores_accum += rep_scores
        if rep_idx == 0:
            with open(models_dir / "final_model.pkl", "wb") as handle:
                pickle.dump(final_model, handle)
    full_scores = full_scores_accum / n_repeats

    oof_frame = pd.DataFrame(
        {
            "row_index": np.arange(len(df)),
            "host_star_id": groups,
            "target": y,
            f"{agent_name}_oof_probability": oof,
        }
    )
    full_frame = pd.DataFrame(
        {
            "row_index": np.arange(len(df)),
            "host_star_id": groups,
            "target": y,
            f"{agent_name}_full_probability": full_scores,
        }
    )
    oof_frame.to_csv(results_dir / "oof_predictions.csv", index=False)
    full_frame.to_csv(results_dir / "full_model_predictions.csv", index=False)

    domain_rules: dict[str, Any] = {}
    if agent_name == "agent_6_multi_system":
        domain_rules["multiplicity_boost_num_planets_gt_1_rate"] = float((df["num_planets_in_system"] > 1).mean())
        domain_rules["high_confidence_multiplicity_ge_3_rate"] = float((df["num_planets_in_system"] >= 3).mean())
    if agent_name == "agent_8_false_positive":
        any_fp_flag = (df["fp_flag_co"] == 1) | (df["fp_flag_ss"] == 1)
        domain_rules["false_positive_risk_any_flag_rate"] = float(any_fp_flag.mean())

    payload = {
        "agent": agent_name,
        "display": config["display"],
        "model": config["model"],
        "model_params": config.get("model_params", {}),
        "ensemble_models": config.get("ensemble_models", []),
        "features": features,
        "role": config.get("role", "specialist_probability"),
        "low_signal": bool(config.get("low_signal", False)),
        "split_strategy": split_strategy,
        "n_folds": n_folds,
        "n_repeats": n_repeats,
        "repeat_seeds": REPEAT_SEEDS[:n_repeats],
        "n_samples": len(df),
        "elapsed_seconds": round(time.time() - start, 3),
        "oof_metrics_default_0_5": oof_metrics_default,
        "oof_metrics_best_f1_threshold": oof_metrics_best,
        "selected_threshold": threshold,
        "fold_metrics": all_fold_rows,
        "domain_rules": domain_rules,
    }
    (results_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", default="all", help="Comma-separated agent names, or 'all'.")
    parser.add_argument("--folds", type=int, default=N_FOLDS)
    parser.add_argument("--repeats", type=int, default=N_REPEATS, help="Number of OOF repeat iterations for bagging.")
    args = parser.parse_args()

    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(f"Missing processed dataset: {PROCESSED_DATA_PATH}")

    selected_agents = parse_agents(args.agents)
    all_metrics = []
    for agent_name in selected_agents:
        all_metrics.append(train_agent(agent_name, args.folds, n_repeats=args.repeats))

    summary = pd.DataFrame(
        [
            {
                "agent": item["agent"],
                "model": item["model"],
                "split_strategy": item["split_strategy"],
                "selected_threshold": item["selected_threshold"],
                "auc": item["oof_metrics_best_f1_threshold"]["roc_auc"],
                "f1": item["oof_metrics_best_f1_threshold"]["f1"],
                "precision": item["oof_metrics_best_f1_threshold"]["precision"],
                "recall": item["oof_metrics_best_f1_threshold"]["recall"],
                "low_signal": item["low_signal"],
            }
            for item in all_metrics
        ]
    )
    PIPELINE_AGENTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = PIPELINE_AGENTS_DIR / "agent_oof_summary.csv"
    if summary_path.exists() and len(selected_agents) < len(parse_agents("all")):
        existing = pd.read_csv(summary_path)
        existing = existing[~existing["agent"].isin(summary["agent"])]
        summary = pd.concat([existing, summary], ignore_index=True)
        order = {agent: idx for idx, agent in enumerate(AGENT_CONFIGS)}
        summary["_order"] = summary["agent"].map(order).fillna(999)
        summary = summary.sort_values("_order").drop(columns=["_order"])
    summary.to_csv(summary_path, index=False)
    print(f"\nSaved Pipeline 2 agent summary: {PIPELINE_AGENTS_DIR / 'agent_oof_summary.csv'}")


if __name__ == "__main__":
    main()
