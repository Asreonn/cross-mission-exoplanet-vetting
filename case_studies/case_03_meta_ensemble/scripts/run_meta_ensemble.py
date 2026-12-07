#!/usr/bin/env python3.12
"""Train a second-level ensemble from expert-agent probability outputs."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42

AGENT_CONFIGS = {
    "agent_1_orbital_periodicity": {
        "name": "Orbital Periodicity",
        "features": ["period", "period_error", "duration", "semi_major_axis", "eccentricity", "eccentricity_available"],
    },
    "agent_2_transit_photometry": {
        "name": "Transit Photometry",
        "features": [
            "depth",
            "impact_parameter",
            "rp_rs_ratio",
            "a_rs_ratio",
            "impact_parameter_available",
            "rp_rs_ratio_available",
            "a_rs_ratio_available",
        ],
    },
    "agent_3_host_star": {
        "name": "Host Star",
        "features": [
            "star_temp",
            "star_radius",
            "star_logg",
            "star_mass",
            "star_density",
            "star_metallicity",
            "star_mass_available",
            "star_metallicity_available",
            "star_density_available",
        ],
    },
    "agent_4_planet_plausibility": {
        "name": "Planet Plausibility",
        "features": ["planet_radius", "equilibrium_temp", "insolation_flux"],
    },
    "agent_5_contamination": {
        "name": "Contamination",
        "features": [
            "g_magnitude",
            "r_magnitude",
            "j_magnitude",
            "h_magnitude",
            "k_magnitude",
            "g_minus_r",
            "j_minus_h",
            "h_minus_k",
            "distance",
        ],
    },
    "agent_6_multi_system": {
        "name": "Multi-System",
        "features": ["num_planets_in_system", "ttv_flag", "ttv_flag_available"],
    },
    "agent_7_signal_quality": {
        "name": "Signal Quality",
        "features": ["snr", "snr_available", "period_error"],
    },
    "agent_8_false_positive": {
        "name": "False-Positive Control",
        "features": [
            "fp_flag_co",
            "fp_flag_ss",
            "fp_flag_co_available",
            "fp_flag_ss_available",
            "source_mission",
        ],
    },
}


def find_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "agents").is_dir() and (parent / "processed_data").is_dir():
            return parent
    raise RuntimeError("Repository root could not be located from script path.")


def parse_agent_filter(raw_value: str | None) -> list[str]:
    if not raw_value:
        return list(AGENT_CONFIGS)
    requested = [item.strip() for item in raw_value.split(",") if item.strip()]
    unknown = sorted(set(requested) - set(AGENT_CONFIGS))
    if unknown:
        raise ValueError(f"Unknown agents: {unknown}")
    if len(requested) < 2:
        raise ValueError("Meta-ensemble requires at least two agents.")
    return requested


def build_base_pipeline(X: pd.DataFrame) -> Pipeline:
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

    model = LGBMClassifier(
        n_estimators=700,
        learning_rate=0.025,
        num_leaves=64,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=2,
        verbose=-1,
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def split_indices(y: pd.Series, groups: pd.Series, split_kind: str):
    all_indices = np.arange(len(y))
    if split_kind == "random":
        train_idx, test_idx = train_test_split(
            all_indices,
            test_size=0.2,
            stratify=y,
            random_state=RANDOM_STATE,
        )
        return train_idx, test_idx

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(all_indices, y, groups))
    if y.iloc[train_idx].nunique() < 2 or y.iloc[test_idx].nunique() < 2:
        return split_indices(y, groups, "random")
    return train_idx, test_idx


def oof_splits(y_train: pd.Series, groups_train: pd.Series, split_kind: str, folds: int):
    if split_kind == "group" and groups_train.nunique() >= folds:
        splitter = GroupKFold(n_splits=folds)
        splits = list(splitter.split(np.zeros(len(y_train)), y_train, groups_train))
        if all(y_train.iloc[val_idx].nunique() == 2 for _, val_idx in splits):
            return splits

    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    return list(splitter.split(np.zeros(len(y_train)), y_train))


def evaluate(y_true: pd.Series, scores: np.ndarray, label: str, threshold: float = 0.5) -> dict[str, float | int | str]:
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
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc_score(y_true, scores),
        "avg_precision": average_precision_score(y_true, scores),
        "brier": brier_score_loss(y_true, np.clip(scores, 0, 1)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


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


def write_summary(metrics: pd.DataFrame, importance: pd.DataFrame, output_path: Path, split_kind: str) -> None:
    lines = [
        "# Case 03 Meta-Ensemble Summary",
        "",
        f"Split strategy: `{split_kind}`",
        "",
        "## Test Metrics",
        "",
        markdown_table(metrics),
        "",
        "## Meta Feature Importance",
        "",
        markdown_table(importance),
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", help="Comma-separated agent folder names.")
    parser.add_argument("--split", choices=["group", "random"], default="group")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    repo_root = find_repo_root()
    results_dir = repo_root / "case_studies" / "case_03_meta_ensemble" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    selected_agents = parse_agent_filter(args.agents)
    first = pd.read_csv(repo_root / "agents" / selected_agents[0] / f"{selected_agents[0]}_data.csv")
    y = first["target"].astype(int)
    groups = first["host_star_id"].astype(str)

    for agent_name in selected_agents[1:]:
        current = pd.read_csv(repo_root / "agents" / agent_name / f"{agent_name}_data.csv")
        if len(current) != len(first) or not current["target"].astype(int).equals(y):
            raise ValueError(f"Agent dataset alignment failed for {agent_name}")

    train_idx, test_idx = split_indices(y, groups, args.split)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)
    groups_train = groups.iloc[train_idx].reset_index(drop=True)

    oof_train = np.zeros((len(train_idx), len(selected_agents)))
    test_scores = np.zeros((len(test_idx), len(selected_agents)))

    start = time.time()
    for agent_col, agent_name in enumerate(selected_agents):
        config = AGENT_CONFIGS[agent_name]
        df = pd.read_csv(repo_root / "agents" / agent_name / f"{agent_name}_data.csv")
        X = df[config["features"]].copy()
        X_train_full = X.iloc[train_idx].reset_index(drop=True)
        X_test = X.iloc[test_idx].reset_index(drop=True)

        splits = oof_splits(y_train, groups_train, args.split, args.folds)
        for fold, (fold_train_idx, fold_val_idx) in enumerate(splits, 1):
            pipeline = build_base_pipeline(X_train_full.iloc[fold_train_idx])
            pipeline.fit(X_train_full.iloc[fold_train_idx], y_train.iloc[fold_train_idx])
            oof_train[fold_val_idx, agent_col] = pipeline.predict_proba(X_train_full.iloc[fold_val_idx])[:, 1]
            print(f"{agent_name} | fold {fold}/{len(splits)} done")

        final_pipeline = build_base_pipeline(X_train_full)
        final_pipeline.fit(X_train_full, y_train)
        test_scores[:, agent_col] = final_pipeline.predict_proba(X_test)[:, 1]

    meta_columns = [f"{agent}_proba" for agent in selected_agents]
    X_meta_train = pd.DataFrame(oof_train, columns=meta_columns)
    X_meta_test = pd.DataFrame(test_scores, columns=meta_columns)

    rows = []
    rows.append(evaluate(y_test, X_meta_test.mean(axis=1).to_numpy(), "mean_probability"))

    logistic = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
    logistic.fit(X_meta_train, y_train)
    logistic_scores = logistic.predict_proba(X_meta_test)[:, 1]
    rows.append(evaluate(y_test, logistic_scores, "logistic_meta"))

    lgbm_meta = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=16,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=2,
        verbose=-1,
    )
    lgbm_meta.fit(X_meta_train, y_train)
    lgbm_scores = lgbm_meta.predict_proba(X_meta_test)[:, 1]
    rows.append(evaluate(y_test, lgbm_scores, "lightgbm_meta"))

    metrics = pd.DataFrame(rows)
    metrics.insert(1, "split", args.split)
    metrics.insert(2, "n_train", len(train_idx))
    metrics.insert(3, "n_test", len(test_idx))
    metrics.insert(4, "train_eval_seconds", round(time.time() - start, 3))

    importance_rows = []
    for agent_name, coef in zip(selected_agents, logistic.coef_[0]):
        importance_rows.append({"meta_model": "logistic_meta", "agent": agent_name, "importance": float(coef)})
    for agent_name, importance in zip(selected_agents, lgbm_meta.feature_importances_):
        importance_rows.append({"meta_model": "lightgbm_meta", "agent": agent_name, "importance": float(importance)})
    importance_df = pd.DataFrame(importance_rows)

    test_scores_df = X_meta_test.copy()
    test_scores_df.insert(0, "target", y_test.to_numpy())
    test_scores_df.insert(0, "host_star_id", groups.iloc[test_idx].to_numpy())

    metrics_path = results_dir / "meta_ensemble_metrics.csv"
    importance_path = results_dir / "meta_feature_importance.csv"
    test_scores_path = results_dir / "base_agent_test_scores.csv"
    summary_path = results_dir / "meta_ensemble_summary.md"
    config_path = results_dir / "meta_ensemble_config.json"

    metrics.to_csv(metrics_path, index=False)
    importance_df.to_csv(importance_path, index=False)
    test_scores_df.to_csv(test_scores_path, index=False)
    write_summary(metrics, importance_df, summary_path, args.split)
    config_path.write_text(
        json.dumps(
            {
                "python": "python3.12",
                "split": args.split,
                "folds": args.folds,
                "agents": selected_agents,
                "base_model": "LightGBM",
                "meta_models": ["mean_probability", "logistic_meta", "lightgbm_meta"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nSaved metrics: {metrics_path}")
    print(f"Saved importance: {importance_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
