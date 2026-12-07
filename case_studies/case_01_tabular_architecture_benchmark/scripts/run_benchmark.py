#!/usr/bin/env python3.12
"""Benchmark tabular model architectures for all expert-agent datasets."""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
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
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42

AGENT_CONFIGS = {
    "agent_1_orbital_periodicity": {
        "name": "Orbital Periodicity",
        "features": [
            "period",
            "period_error",
            "duration",
            "semi_major_axis",
            "eccentricity",
            "eccentricity_available",
        ],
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


def module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def parse_agent_filter(raw_value: str | None) -> list[str]:
    if not raw_value:
        return list(AGENT_CONFIGS)
    requested = [item.strip() for item in raw_value.split(",") if item.strip()]
    unknown = sorted(set(requested) - set(AGENT_CONFIGS))
    if unknown:
        raise ValueError(f"Unknown agents: {unknown}")
    return requested


def build_models(mode: str) -> dict[str, object]:
    models: dict[str, object] = {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=RANDOM_STATE,
        ),
        "knn": KNeighborsClassifier(n_neighbors=15, weights="distance"),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=2,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=2,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            l2_regularization=0.1,
            random_state=RANDOM_STATE,
        ),
    }

    if module_available("lightgbm"):
        from lightgbm import LGBMClassifier

        models["lightgbm"] = LGBMClassifier(
            n_estimators=600,
            learning_rate=0.03,
            num_leaves=64,
            max_depth=-1,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=2,
            verbose=-1,
        )

    if module_available("xgboost"):
        from xgboost import XGBClassifier

        models["xgboost"] = XGBClassifier(
            n_estimators=600,
            learning_rate=0.03,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=2,
        )

    if module_available("catboost"):
        from catboost import CatBoostClassifier

        models["catboost"] = CatBoostClassifier(
            iterations=600,
            learning_rate=0.03,
            depth=6,
            loss_function="Logloss",
            auto_class_weights="Balanced",
            random_seed=RANDOM_STATE,
            verbose=False,
            allow_writing_files=False,
        )

    if mode == "quick":
        keep = {"logistic_regression", "random_forest", "lightgbm"}
        return {name: model for name, model in models.items() if name in keep}
    return models


def build_pipeline(model: object, X: pd.DataFrame) -> Pipeline:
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
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def split_data(X: pd.DataFrame, y: pd.Series, groups: pd.Series, split_kind: str):
    if split_kind == "random":
        return train_test_split(
            X,
            y,
            groups,
            test_size=0.2,
            stratify=y,
            random_state=RANDOM_STATE,
        )

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    group_train, group_test = groups.iloc[train_idx], groups.iloc[test_idx]

    if y_train.nunique() < 2 or y_test.nunique() < 2:
        return train_test_split(
            X,
            y,
            groups,
            test_size=0.2,
            stratify=y,
            random_state=RANDOM_STATE,
        )
    return X_train, X_test, y_train, y_test, group_train, group_test


def positive_scores(pipeline: Pipeline, X_test: pd.DataFrame) -> np.ndarray:
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(X_test)[:, 1]
    if hasattr(pipeline, "decision_function"):
        scores = pipeline.decision_function(X_test)
        return 1.0 / (1.0 + np.exp(-scores))
    return pipeline.predict(X_test)


def evaluate(y_true: pd.Series, scores: np.ndarray, threshold: float = 0.5) -> dict[str, float | int | str]:
    y_pred = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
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


def write_summary(results: pd.DataFrame, output_path: Path, split_kind: str) -> None:
    best_auc = results.sort_values(["agent", "roc_auc"], ascending=[True, False]).groupby("agent").head(1)
    best_f1 = results.sort_values(["agent", "f1"], ascending=[True, False]).groupby("agent").head(1)

    lines = [
        "# Case 01 Benchmark Summary",
        "",
        f"Split strategy: `{split_kind}`",
        "",
        "## Best Model by ROC AUC",
        "",
        markdown_table(best_auc[["agent", "model", "roc_auc", "f1", "precision", "recall"]]),
        "",
        "## Best Model by F1",
        "",
        markdown_table(best_f1[["agent", "model", "f1", "roc_auc", "precision", "recall"]]),
        "",
        "## Full Results",
        "",
        markdown_table(results.sort_values(["agent", "roc_auc"], ascending=[True, False])),
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", help="Comma-separated agent folder names.")
    parser.add_argument("--split", choices=["group", "random"], default="group")
    parser.add_argument("--quick", action="store_true", help="Run a smaller model set.")
    args = parser.parse_args()

    repo_root = find_repo_root()
    results_dir = repo_root / "case_studies" / "case_01_tabular_architecture_benchmark" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    selected_agents = parse_agent_filter(args.agents)
    model_mode = "quick" if args.quick else "all"
    models = build_models(model_mode)

    rows = []
    for agent_name in selected_agents:
        config = AGENT_CONFIGS[agent_name]
        csv_path = repo_root / "agents" / agent_name / f"{agent_name}_data.csv"
        df = pd.read_csv(csv_path)
        X = df[config["features"]].copy()
        y = df["target"].astype(int)
        groups = df["host_star_id"].astype(str)
        X_train, X_test, y_train, y_test, _, _ = split_data(X, y, groups, args.split)

        for model_name, model in models.items():
            start = time.time()
            pipeline = build_pipeline(model, X_train)
            pipeline.fit(X_train, y_train)
            scores = positive_scores(pipeline, X_test)
            metrics = evaluate(y_test, scores)
            elapsed = time.time() - start
            rows.append(
                {
                    "agent": agent_name,
                    "agent_display": config["name"],
                    "model": model_name,
                    "split": args.split,
                    "n_train": len(X_train),
                    "n_test": len(X_test),
                    "n_features": len(config["features"]),
                    "train_eval_seconds": round(elapsed, 3),
                    **metrics,
                }
            )
            print(
                f"{agent_name} | {model_name} | "
                f"AUC={metrics['roc_auc']:.4f} F1={metrics['f1']:.4f} "
                f"Recall={metrics['recall']:.4f}"
            )

    results = pd.DataFrame(rows)
    metrics_path = results_dir / "benchmark_metrics.csv"
    summary_path = results_dir / "benchmark_summary.md"
    config_path = results_dir / "benchmark_config.json"

    results.to_csv(metrics_path, index=False)
    write_summary(results, summary_path, args.split)
    config_path.write_text(
        json.dumps(
            {
                "python": "python3.12",
                "split": args.split,
                "quick": args.quick,
                "agents": selected_agents,
                "models": list(models),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nSaved metrics: {metrics_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
