#!/usr/bin/env python3.12
"""Train Pipeline 2 meta-models on OOF specialist-agent predictions."""

from __future__ import annotations

import argparse
import json
import pickle
import time
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier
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

from config import (
    AGENT_CONFIGS,
    DEFAULT_EXCLUDED_META_AGENTS,
    EXCLUDED_LABEL_ADJACENT_FEATURES,
    META_MODEL_CONFIGS,
    N_FOLDS,
    N_JOBS,
    PIPELINE_MODELS_DIR,
    PIPELINE_REPORTS_DIR,
    PIPELINE_RESULTS_DIR,
    RANDOM_STATE,
    RAW_CATALOG_META_FEATURES,
)
from feature_engineering import (
    AGENT_DOMAIN_EVIDENCE_FEATURES,
    META_ENGINEERED_FEATURES,
    PREDICTION_EVIDENCE_SUFFIXES,
    SYSTEM_CONTEXT_FEATURES,
    clean_model_features,
)


def parse_excluded_agents(raw_value: str | None, include_low_signal: bool) -> list[str]:
    if include_low_signal:
        return []
    if raw_value is None:
        return list(DEFAULT_EXCLUDED_META_AGENTS)
    if raw_value.strip() == "":
        return []
    requested = [item.strip() for item in raw_value.split(",") if item.strip()]
    unknown = sorted(set(requested) - set(AGENT_CONFIGS))
    if unknown:
        raise ValueError(f"Unknown excluded agents: {unknown}")
    return requested


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    text_df = df.copy()
    for col in text_df.columns:
        if pd.api.types.is_float_dtype(text_df[col]):
            text_df[col] = text_df[col].map(lambda value: f"{value:.4f}")
    headers = [str(col) for col in text_df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in text_df.astype(str).itertuples(index=False, name=None):
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def feature_columns(df: pd.DataFrame, excluded_agents: list[str]) -> list[str]:
    def uses_excluded_agent(column: str) -> bool:
        return any(agent_name in column for agent_name in excluded_agents)

    def is_prediction_evidence_column(column: str) -> bool:
        return any(column.endswith(suffix) for suffix in PREDICTION_EVIDENCE_SUFFIXES)

    cols = []
    for agent_name in AGENT_CONFIGS:
        if agent_name in excluded_agents:
            continue
        col = f"{agent_name}_oof_probability"
        if col in df.columns:
            cols.append(col)
    for col in [
        *RAW_CATALOG_META_FEATURES,
        *META_ENGINEERED_FEATURES,
        *SYSTEM_CONTEXT_FEATURES,
        *AGENT_DOMAIN_EVIDENCE_FEATURES,
    ]:
        if col in df.columns and col not in cols and not uses_excluded_agent(col):
            cols.append(col)
    for agent_name, config in AGENT_CONFIGS.items():
        if agent_name in excluded_agents:
            continue
        for col in config.get("extra_prediction_features", []):
            if col in df.columns and col not in cols and not uses_excluded_agent(col):
                cols.append(col)
    for col in df.columns:
        if (
            is_prediction_evidence_column(col)
            and col not in cols
            and not uses_excluded_agent(col)
        ):
            cols.append(col)
    banned = set(EXCLUDED_LABEL_ADJACENT_FEATURES) & set(cols)
    if banned:
        raise ValueError(
            f"label-adjacent features reached the meta feature list: {sorted(banned)}"
        )
    return cols


def split_folds(y: pd.Series, groups: pd.Series, n_folds: int):
    if groups.nunique() >= n_folds:
        splitter = GroupKFold(n_splits=n_folds)
        splits = list(splitter.split(np.zeros(len(y)), y, groups))
        if all(y.iloc[val_idx].nunique() == 2 for _, val_idx in splits):
            return splits, "GroupKFold"
    splitter = StratifiedKFold(
        n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE
    )
    return list(splitter.split(np.zeros(len(y)), y)), "StratifiedKFold"


def build_model(model_name: str, feature_names: list[str]) -> Any:
    if model_name == "logistic_meta":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "logistic",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        solver="lbfgs",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
    if model_name == "lightgbm_meta":
        return LGBMClassifier(
            **META_MODEL_CONFIGS["lightgbm_meta"],
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
            verbose=-1,
        )
    if model_name == "extra_trees_meta":
        return ExtraTreesClassifier(
            **META_MODEL_CONFIGS["extra_trees_meta"],
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
        )
    raise ValueError(f"Unsupported meta model: {model_name}")


def best_f1_threshold(y_true: pd.Series, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[int(np.nanargmax(f1[:-1]))])


def recall_at_precision_floor(
    y_true: pd.Series, scores: np.ndarray, floor: float
) -> float:
    """Highest recall whose precision is at least `floor`.

    A property of the PR curve, independent of the operating threshold, so threshold
    tuning cannot improve it.
    """
    y = np.asarray(y_true, dtype=int)
    if len(np.unique(y)) < 2:
        return float("nan")
    precision, recall, _ = precision_recall_curve(y, scores)
    ok = precision[:-1] >= floor
    return float(np.max(recall[:-1] * ok)) if ok.any() else float("nan")


def best_fbeta_threshold(y_true: pd.Series, scores: np.ndarray, beta: float) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5
    beta_sq = beta * beta
    fbeta = (
        (1.0 + beta_sq)
        * precision
        * recall
        / np.maximum(beta_sq * precision + recall, 1e-12)
    )
    return float(thresholds[int(np.nanargmax(fbeta[:-1]))])


def best_recall_guard_threshold(
    y_true: pd.Series, scores: np.ndarray, recall_floor: float
) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5
    candidate_indices = np.flatnonzero(recall[:-1] >= recall_floor)
    if len(candidate_indices) == 0:
        return best_f1_threshold(y_true, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best_index = candidate_indices[int(np.nanargmax(f1[candidate_indices]))]
    return float(thresholds[best_index])


def best_precision_guard_threshold(
    y_true: pd.Series, scores: np.ndarray, precision_floor: float
) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5
    candidate_indices = np.flatnonzero(precision[:-1] >= precision_floor)
    if len(candidate_indices) == 0:
        return best_f1_threshold(y_true, scores)
    best_index = candidate_indices[int(np.nanargmax(recall[candidate_indices]))]
    return float(thresholds[best_index])


def evaluate(
    y_true: pd.Series, scores: np.ndarray, threshold: float, label: str
) -> dict[str, float | int | str]:
    y_pred = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "model": label,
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


def run_oof_model(
    model_name: str, X: pd.DataFrame, y: pd.Series, groups: pd.Series, n_folds: int
):
    splits, split_strategy = split_folds(y, groups, n_folds)
    oof = np.zeros(len(X), dtype=float)
    fold_rows = []
    for fold_idx, (train_idx, val_idx) in enumerate(splits, start=1):
        model = build_model(model_name, list(X.columns))
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        fold_scores = model.predict_proba(X.iloc[val_idx])[:, 1]
        oof[val_idx] = fold_scores
        fold_threshold = best_f1_threshold(y.iloc[val_idx], fold_scores)
        fold_rows.append(
            {
                "fold": fold_idx,
                **evaluate(y.iloc[val_idx], fold_scores, fold_threshold, model_name),
            }
        )
        print(f"{model_name} fold {fold_idx}/{len(splits)} done")
    return oof, fold_rows, split_strategy


def percentile_rank(scores: np.ndarray) -> np.ndarray:
    return pd.Series(scores).rank(method="average", pct=True).to_numpy(dtype=float)


def run_oof_blender(X: pd.DataFrame, y: pd.Series, groups: pd.Series, n_folds: int):
    splits, split_strategy = split_folds(y, groups, n_folds)
    oof = np.zeros(len(X), dtype=float)
    fold_rows = []
    for fold_idx, (train_idx, val_idx) in enumerate(splits, start=1):
        model = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "logistic",
                    LogisticRegression(
                        C=0.5,
                        max_iter=2000,
                        class_weight="balanced",
                        solver="lbfgs",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        fold_scores = model.predict_proba(X.iloc[val_idx])[:, 1]
        oof[val_idx] = fold_scores
        fold_threshold = best_f1_threshold(y.iloc[val_idx], fold_scores)
        fold_rows.append(
            {
                "fold": fold_idx,
                **evaluate(
                    y.iloc[val_idx], fold_scores, fold_threshold, "stacked_meta_blend"
                ),
            }
        )
        print(f"stacked_meta_blend fold {fold_idx}/{len(splits)} done")
    return oof, fold_rows, split_strategy


def write_summary(
    metrics: pd.DataFrame,
    feature_cols: list[str],
    excluded_agents: list[str],
    recommended_model: str,
    recommended_threshold: float,
    selection_objective: str,
    recall_floor: float,
    precision_floor: float,
) -> None:
    lines = [
        "# Pipeline 2 Meta-Model Summary",
        "",
        "This report is based on OOF specialist-agent predictions and group-aware validation.",
        "",
        f"Excluded agents: `{', '.join(excluded_agents) if excluded_agents else 'none'}`",
        f"Recommended model: `{recommended_model}`",
        f"Recommended threshold: `{recommended_threshold:.6f}`",
        f"Selection objective: `{selection_objective}`",
        f"Recall floor: `{recall_floor:.6f}`",
        f"Precision floor: `{precision_floor:.6f}`",
        "",
        "## Features",
        "",
        *[f"- `{col}`" for col in feature_cols],
        "",
        "## Metrics",
        "",
        markdown_table(metrics),
        "",
    ]
    PIPELINE_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (PIPELINE_REPORTS_DIR / "pipeline_2_meta_summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", default=str(PIPELINE_RESULTS_DIR / "meta_dataset_oof.csv")
    )
    parser.add_argument("--folds", type=int, default=N_FOLDS)
    parser.add_argument("--exclude-agents", default=None)
    parser.add_argument("--include-low-signal", action="store_true")
    parser.add_argument(
        "--selection-objective",
        choices=[
            "roc_auc",
            "f1",
            "recall_guard",
            "precision_guard",
            "exominer_precision_guard",
        ],
        default="roc_auc",
        help=(
            "How to select the default deployment row. "
            "exominer_precision_guard maximizes recall while enforcing high precision."
        ),
    )
    parser.add_argument(
        "--recall-floor",
        type=float,
        default=0.969,
        help="Minimum recall for recall_guard rows.",
    )
    parser.add_argument(
        "--precision-floor",
        type=float,
        default=0.99,
        help="Minimum precision for precision_guard/exominer_precision_guard rows.",
    )
    args = parser.parse_args()

    start = time.time()
    PIPELINE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PIPELINE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PIPELINE_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.dataset)
    y = df["target"].astype(int)
    groups = df["host_star_id"].astype(str)
    excluded_agents = parse_excluded_agents(
        args.exclude_agents, args.include_low_signal
    )
    cols = feature_columns(df, excluded_agents)
    X = clean_model_features(df, cols)

    rows = []
    oof_frame = df[["row_index", "host_star_id", "source_mission", "target"]].copy()
    fold_payload: dict[str, Any] = {}

    model_names = ["logistic_meta", "lightgbm_meta", "extra_trees_meta"]
    for model_name in model_names:
        oof, fold_rows, split_strategy = run_oof_model(
            model_name, X, y, groups, args.folds
        )
        threshold = best_f1_threshold(y, oof)
        f2_threshold = best_fbeta_threshold(y, oof, beta=2.0)
        recall_guard_threshold = best_recall_guard_threshold(y, oof, args.recall_floor)
        precision_guard_threshold = best_precision_guard_threshold(
            y, oof, args.precision_floor
        )
        rows.append(
            {
                "strategy": "default_0_5",
                "split_strategy": split_strategy,
                **evaluate(y, oof, 0.5, model_name),
            }
        )
        rows.append(
            {
                "strategy": "best_f1_oof",
                "split_strategy": split_strategy,
                **evaluate(y, oof, threshold, model_name),
            }
        )
        rows.append(
            {
                "strategy": "best_f2_oof",
                "split_strategy": split_strategy,
                **evaluate(y, oof, f2_threshold, model_name),
            }
        )
        rows.append(
            {
                "strategy": "recall_guard_oof",
                "split_strategy": split_strategy,
                **evaluate(y, oof, recall_guard_threshold, model_name),
            }
        )
        rows.append(
            {
                "strategy": "precision_guard_oof",
                "split_strategy": split_strategy,
                **evaluate(y, oof, precision_guard_threshold, model_name),
            }
        )
        oof_frame[f"{model_name}_oof"] = oof
        fold_payload[model_name] = fold_rows

        final_model = build_model(model_name, cols)
        final_model.fit(X, y)
        with open(PIPELINE_MODELS_DIR / f"{model_name}.pkl", "wb") as handle:
            pickle.dump(final_model, handle)

    mean_oof = (
        oof_frame["lightgbm_meta_oof"].to_numpy()
        + oof_frame["extra_trees_meta_oof"].to_numpy()
    ) / 2
    mean_threshold = best_f1_threshold(y, mean_oof)
    mean_f2_threshold = best_fbeta_threshold(y, mean_oof, beta=2.0)
    mean_recall_guard_threshold = best_recall_guard_threshold(
        y, mean_oof, args.recall_floor
    )
    mean_precision_guard_threshold = best_precision_guard_threshold(
        y, mean_oof, args.precision_floor
    )
    rows.append(
        {
            "strategy": "default_0_5",
            "split_strategy": "Tree OOF average",
            **evaluate(y, mean_oof, 0.5, "mean_tree_meta"),
        }
    )
    rows.append(
        {
            "strategy": "best_f1_oof",
            "split_strategy": "Tree OOF average",
            **evaluate(y, mean_oof, mean_threshold, "mean_tree_meta"),
        }
    )
    rows.append(
        {
            "strategy": "best_f2_oof",
            "split_strategy": "Tree OOF average",
            **evaluate(y, mean_oof, mean_f2_threshold, "mean_tree_meta"),
        }
    )
    rows.append(
        {
            "strategy": "recall_guard_oof",
            "split_strategy": "Tree OOF average",
            **evaluate(y, mean_oof, mean_recall_guard_threshold, "mean_tree_meta"),
        }
    )
    rows.append(
        {
            "strategy": "precision_guard_oof",
            "split_strategy": "Tree OOF average",
            **evaluate(y, mean_oof, mean_precision_guard_threshold, "mean_tree_meta"),
        }
    )
    oof_frame["mean_tree_meta_oof"] = mean_oof

    base_oof_cols = ["logistic_meta_oof", "lightgbm_meta_oof", "extra_trees_meta_oof"]
    base_auc = {
        col: float(max(roc_auc_score(y, oof_frame[col]), 1e-6)) for col in base_oof_cols
    }
    weight_sum = sum(base_auc.values())
    auc_weighted_oof = (
        sum(oof_frame[col].to_numpy() * base_auc[col] for col in base_oof_cols)
        / weight_sum
    )
    auc_weighted_threshold = best_f1_threshold(y, auc_weighted_oof)
    auc_weighted_f2_threshold = best_fbeta_threshold(y, auc_weighted_oof, beta=2.0)
    auc_weighted_recall_guard_threshold = best_recall_guard_threshold(
        y, auc_weighted_oof, args.recall_floor
    )
    auc_weighted_precision_guard_threshold = best_precision_guard_threshold(
        y, auc_weighted_oof, args.precision_floor
    )
    rows.append(
        {
            "strategy": "default_0_5",
            "split_strategy": "OOF AUC weighted blend",
            **evaluate(y, auc_weighted_oof, 0.5, "auc_weighted_meta"),
        }
    )
    rows.append(
        {
            "strategy": "best_f1_oof",
            "split_strategy": "OOF AUC weighted blend",
            **evaluate(
                y, auc_weighted_oof, auc_weighted_threshold, "auc_weighted_meta"
            ),
        }
    )
    rows.append(
        {
            "strategy": "best_f2_oof",
            "split_strategy": "OOF AUC weighted blend",
            **evaluate(
                y, auc_weighted_oof, auc_weighted_f2_threshold, "auc_weighted_meta"
            ),
        }
    )
    rows.append(
        {
            "strategy": "recall_guard_oof",
            "split_strategy": "OOF AUC weighted blend",
            **evaluate(
                y,
                auc_weighted_oof,
                auc_weighted_recall_guard_threshold,
                "auc_weighted_meta",
            ),
        }
    )
    rows.append(
        {
            "strategy": "precision_guard_oof",
            "split_strategy": "OOF AUC weighted blend",
            **evaluate(
                y,
                auc_weighted_oof,
                auc_weighted_precision_guard_threshold,
                "auc_weighted_meta",
            ),
        }
    )
    oof_frame["auc_weighted_meta_oof"] = auc_weighted_oof

    rank_mean_oof = np.mean(
        [percentile_rank(oof_frame[col].to_numpy()) for col in base_oof_cols], axis=0
    )
    rank_mean_threshold = best_f1_threshold(y, rank_mean_oof)
    rank_mean_f2_threshold = best_fbeta_threshold(y, rank_mean_oof, beta=2.0)
    rank_mean_recall_guard_threshold = best_recall_guard_threshold(
        y, rank_mean_oof, args.recall_floor
    )
    rank_mean_precision_guard_threshold = best_precision_guard_threshold(
        y, rank_mean_oof, args.precision_floor
    )
    rows.append(
        {
            "strategy": "default_0_5",
            "split_strategy": "OOF rank average",
            **evaluate(y, rank_mean_oof, 0.5, "rank_mean_meta"),
        }
    )
    rows.append(
        {
            "strategy": "best_f1_oof",
            "split_strategy": "OOF rank average",
            **evaluate(y, rank_mean_oof, rank_mean_threshold, "rank_mean_meta"),
        }
    )
    rows.append(
        {
            "strategy": "best_f2_oof",
            "split_strategy": "OOF rank average",
            **evaluate(y, rank_mean_oof, rank_mean_f2_threshold, "rank_mean_meta"),
        }
    )
    rows.append(
        {
            "strategy": "recall_guard_oof",
            "split_strategy": "OOF rank average",
            **evaluate(
                y, rank_mean_oof, rank_mean_recall_guard_threshold, "rank_mean_meta"
            ),
        }
    )
    rows.append(
        {
            "strategy": "precision_guard_oof",
            "split_strategy": "OOF rank average",
            **evaluate(
                y, rank_mean_oof, rank_mean_precision_guard_threshold, "rank_mean_meta"
            ),
        }
    )
    oof_frame["rank_mean_meta_oof"] = rank_mean_oof

    blend_cols = [
        *base_oof_cols,
        "mean_tree_meta_oof",
        "auc_weighted_meta_oof",
        "rank_mean_meta_oof",
    ]
    blend_X = clean_model_features(oof_frame, blend_cols)
    stacked_oof, stacked_fold_rows, stacked_strategy = run_oof_blender(
        blend_X, y, groups, args.folds
    )
    stacked_threshold = best_f1_threshold(y, stacked_oof)
    stacked_f2_threshold = best_fbeta_threshold(y, stacked_oof, beta=2.0)
    stacked_recall_guard_threshold = best_recall_guard_threshold(
        y, stacked_oof, args.recall_floor
    )
    stacked_precision_guard_threshold = best_precision_guard_threshold(
        y, stacked_oof, args.precision_floor
    )
    rows.append(
        {
            "strategy": "default_0_5",
            "split_strategy": stacked_strategy,
            **evaluate(y, stacked_oof, 0.5, "stacked_meta_blend"),
        }
    )
    rows.append(
        {
            "strategy": "best_f1_oof",
            "split_strategy": stacked_strategy,
            **evaluate(y, stacked_oof, stacked_threshold, "stacked_meta_blend"),
        }
    )
    rows.append(
        {
            "strategy": "best_f2_oof",
            "split_strategy": stacked_strategy,
            **evaluate(y, stacked_oof, stacked_f2_threshold, "stacked_meta_blend"),
        }
    )
    rows.append(
        {
            "strategy": "recall_guard_oof",
            "split_strategy": stacked_strategy,
            **evaluate(
                y, stacked_oof, stacked_recall_guard_threshold, "stacked_meta_blend"
            ),
        }
    )
    rows.append(
        {
            "strategy": "precision_guard_oof",
            "split_strategy": stacked_strategy,
            **evaluate(
                y, stacked_oof, stacked_precision_guard_threshold, "stacked_meta_blend"
            ),
        }
    )
    oof_frame["stacked_meta_blend_oof"] = stacked_oof
    fold_payload["stacked_meta_blend"] = stacked_fold_rows

    blend_model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "logistic",
                LogisticRegression(
                    C=0.5,
                    max_iter=2000,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    blend_model.fit(blend_X, y)
    with open(PIPELINE_MODELS_DIR / "stacked_meta_blend.pkl", "wb") as handle:
        pickle.dump(blend_model, handle)
    blend_artifact = {
        "base_oof_columns": base_oof_cols,
        "blend_columns": blend_cols,
        "auc_weights": base_auc,
        "rank_average_models": base_oof_cols,
    }
    (PIPELINE_MODELS_DIR / "meta_blends.json").write_text(
        json.dumps(blend_artifact, indent=2), encoding="utf-8"
    )

    metrics = pd.DataFrame(rows)
    best_thresholds = {
        str(row["model"]): float(row["threshold"])
        for row in metrics[metrics["strategy"] == "best_f1_oof"].to_dict(
            orient="records"
        )
    }
    if args.selection_objective == "roc_auc":
        candidate_metrics = metrics[metrics["strategy"] == "best_f1_oof"]
        best_rows = candidate_metrics.sort_values(
            ["roc_auc", "avg_precision", "f1"], ascending=[False, False, False]
        )
    elif args.selection_objective == "f1":
        best_rows = metrics.sort_values(
            ["f1", "roc_auc", "avg_precision"], ascending=[False, False, False]
        )
    elif args.selection_objective == "recall_guard":
        candidate_metrics = metrics[metrics["strategy"] == "recall_guard_oof"]
        best_rows = candidate_metrics.sort_values(
            ["f1", "precision", "roc_auc"], ascending=[False, False, False]
        )
    elif args.selection_objective == "precision_guard":
        candidate_metrics = metrics[metrics["strategy"] == "precision_guard_oof"]
        best_rows = candidate_metrics.sort_values(
            ["recall", "f1", "roc_auc"], ascending=[False, False, False]
        )
    else:
        candidate_metrics = metrics[metrics["strategy"] == "precision_guard_oof"]
        best_rows = candidate_metrics.sort_values(
            ["recall", "avg_precision", "roc_auc", "f1"],
            ascending=[False, False, False, False],
        )
    recommended_row = best_rows.iloc[0].to_dict()
    recommended_model = str(recommended_row["model"])
    recommended_threshold = float(recommended_row["threshold"])
    fallback_model = (
        "lightgbm_meta"
        if recommended_model == "extra_trees_meta"
        else "extra_trees_meta"
    )
    metrics.insert(0, "elapsed_seconds", round(time.time() - start, 3))
    metrics_path = PIPELINE_RESULTS_DIR / "meta_model_metrics.csv"
    oof_path = PIPELINE_RESULTS_DIR / "meta_model_oof_predictions.csv"
    schema_path = PIPELINE_MODELS_DIR / "feature_schema.json"
    fold_path = PIPELINE_RESULTS_DIR / "meta_model_fold_metrics.json"

    metrics.to_csv(metrics_path, index=False)
    oof_frame.to_csv(oof_path, index=False)

    # Per-mission report, written to its own file so the schema of meta_model_metrics.csv
    # (read by case_25 and the archived figure scripts) stays unchanged. R@P0.99 is
    # reported per mission because the TESS gap shows up mainly at high precision.
    mission_rows: list[dict[str, Any]] = []
    for row in best_rows.to_dict("records"):
        model_name = str(row["model"])
        score_col = f"{model_name}_oof"
        if score_col not in oof_frame.columns:
            continue
        threshold = float(row["threshold"])
        for mission in ["ALL", *sorted(oof_frame["source_mission"].dropna().unique())]:
            mask = (
                pd.Series(True, index=oof_frame.index)
                if mission == "ALL"
                else oof_frame["source_mission"].eq(mission)
            )
            y_m = oof_frame.loc[mask, "target"]
            s_m = oof_frame.loc[mask, score_col].to_numpy()
            if y_m.nunique() < 2:
                continue
            payload = evaluate(y_m, s_m, threshold, model_name)
            payload.update(
                {
                    "scope": mission,
                    "strategy": str(row["strategy"]),
                    "recall_at_p99": recall_at_precision_floor(y_m, s_m, 0.99),
                }
            )
            mission_rows.append(payload)

    mission_metrics_path = PIPELINE_RESULTS_DIR / "meta_model_metrics_by_mission.csv"
    if mission_rows:
        mission_df = pd.DataFrame(mission_rows)
        lead = ["scope", "model", "strategy", "threshold"]
        mission_df = mission_df[lead + [c for c in mission_df.columns if c not in lead]]
        mission_df.to_csv(mission_metrics_path, index=False)
    schema_path.write_text(
        json.dumps(
            {
                "features": cols,
                "base_features": cols,
                "excluded_agents": excluded_agents,
                "training_dataset": args.dataset,
                "default_model": recommended_model,
                "default_model_input": (
                    "blend_predictions"
                    if recommended_model
                    in {"auc_weighted_meta", "rank_mean_meta", "stacked_meta_blend"}
                    else "engineered_meta_features"
                ),
                "default_blend_columns": blend_cols
                if recommended_model
                in {"auc_weighted_meta", "rank_mean_meta", "stacked_meta_blend"}
                else [],
                "default_threshold": recommended_threshold,
                "default_strategy": str(recommended_row["strategy"]),
                "selection_objective": args.selection_objective,
                "recall_floor": args.recall_floor,
                "precision_floor": args.precision_floor,
                "fallback_model": fallback_model,
                "mean_model": "mean_tree_meta",
                "blend_models": [
                    "auc_weighted_meta",
                    "rank_mean_meta",
                    "stacked_meta_blend",
                ],
                "blend_artifact": str(PIPELINE_MODELS_DIR / "meta_blends.json"),
                "best_f1_thresholds": best_thresholds,
                "meta_model_params": META_MODEL_CONFIGS,
                "threshold_source": "OOF",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    fold_path.write_text(json.dumps(fold_payload, indent=2), encoding="utf-8")
    write_summary(
        metrics,
        cols,
        excluded_agents,
        recommended_model,
        recommended_threshold,
        args.selection_objective,
        args.recall_floor,
        args.precision_floor,
    )

    print(f"Saved metrics: {metrics_path}")
    print(f"Saved OOF predictions: {oof_path}")
    print(f"Saved models: {PIPELINE_MODELS_DIR}")
    print(f"Saved report: {PIPELINE_REPORTS_DIR / 'pipeline_2_meta_summary.md'}")


if __name__ == "__main__":
    main()
