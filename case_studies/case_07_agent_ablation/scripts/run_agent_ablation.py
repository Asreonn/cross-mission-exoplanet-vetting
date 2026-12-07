#!/usr/bin/env python3.12
"""Measure ensemble performance after removing each expert agent."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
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
from sklearn.model_selection import GroupShuffleSplit, train_test_split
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
    raise RuntimeError("Repository root could not be located.")


def parse_agent_filter(raw_value: str | None) -> list[str]:
    if not raw_value:
        return list(AGENT_CONFIGS)
    requested = [item.strip() for item in raw_value.split(",") if item.strip()]
    unknown = sorted(set(requested) - set(AGENT_CONFIGS))
    if unknown:
        raise ValueError(f"Unknown agents: {unknown}")
    if len(requested) < 2:
        raise ValueError("Ablation requires at least two agents.")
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


def build_pipeline(X: pd.DataFrame) -> Pipeline:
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
        n_estimators=600,
        learning_rate=0.03,
        num_leaves=64,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=2,
        verbose=-1,
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def split_indices(y: pd.Series, groups: pd.Series, split_kind: str):
    indices = np.arange(len(y))
    if split_kind == "random":
        train_idx, test_idx = train_test_split(indices, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
        return train_idx, test_idx
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(indices, y, groups))
    if y.iloc[train_idx].nunique() < 2 or y.iloc[test_idx].nunique() < 2:
        return split_indices(y, groups, "random")
    return train_idx, test_idx


def evaluate(y_true: pd.Series, scores: np.ndarray, label: str) -> dict[str, float | int | str]:
    y_pred = (scores >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "experiment": label,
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


def write_summary(results: pd.DataFrame, output_path: Path, split_kind: str) -> None:
    lines = [
        "# Case 07 Agent Ablation Summary",
        "",
        f"Split strategy: `{split_kind}`",
        "",
        "Positive `delta_auc_vs_full` means performance dropped when that agent was removed.",
        "",
        "## Results",
        "",
        markdown_table(results),
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", help="Comma-separated agent folder names.")
    parser.add_argument("--split", choices=["group", "random"], default="group")
    args = parser.parse_args()

    repo_root = find_repo_root()
    results_dir = repo_root / "case_studies" / "case_07_agent_ablation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    selected_agents = parse_agent_filter(args.agents)
    first = pd.read_csv(repo_root / "agents" / selected_agents[0] / f"{selected_agents[0]}_data.csv")
    y = first["target"].astype(int)
    groups = first["host_star_id"].astype(str)
    train_idx, test_idx = split_indices(y, groups, args.split)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)

    score_train = {}
    score_test = {}
    start = time.time()
    for agent_name in selected_agents:
        config = AGENT_CONFIGS[agent_name]
        df = pd.read_csv(repo_root / "agents" / agent_name / f"{agent_name}_data.csv")
        if len(df) != len(first) or not df["target"].astype(int).equals(y):
            raise ValueError(f"Agent dataset alignment failed for {agent_name}")
        X = df[config["features"]].copy()
        X_train = X.iloc[train_idx].reset_index(drop=True)
        X_test = X.iloc[test_idx].reset_index(drop=True)
        pipeline = build_pipeline(X_train)
        pipeline.fit(X_train, y_train)
        score_train[agent_name] = pipeline.predict_proba(X_train)[:, 1]
        score_test[agent_name] = pipeline.predict_proba(X_test)[:, 1]
        print(f"{agent_name} trained")

    train_scores = pd.DataFrame(score_train)
    test_scores = pd.DataFrame(score_test)

    rows = []
    full_train = train_scores[selected_agents]
    full_test = test_scores[selected_agents]
    mean_full = full_test.mean(axis=1).to_numpy()
    rows.append(evaluate(y_test, mean_full, "full_mean_ensemble"))

    meta_model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
    meta_model.fit(full_train, y_train)
    meta_scores = meta_model.predict_proba(full_test)[:, 1]
    rows.append(evaluate(y_test, meta_scores, "full_logistic_meta"))

    full_auc = rows[-1]["roc_auc"]
    for removed_agent in selected_agents:
        kept_agents = [agent for agent in selected_agents if agent != removed_agent]
        ablated_model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
        ablated_model.fit(train_scores[kept_agents], y_train)
        ablated_scores = ablated_model.predict_proba(test_scores[kept_agents])[:, 1]
        row = evaluate(y_test, ablated_scores, f"remove_{removed_agent}")
        row["removed_agent"] = removed_agent
        row["kept_agents"] = ",".join(kept_agents)
        row["delta_auc_vs_full"] = float(full_auc - row["roc_auc"])
        rows.append(row)
        print(f"Removed {removed_agent} | delta AUC={row['delta_auc_vs_full']:.4f}")

    results = pd.DataFrame(rows)
    results.insert(1, "split", args.split)
    results.insert(2, "n_train", len(train_idx))
    results.insert(3, "n_test", len(test_idx))
    results.insert(4, "train_eval_seconds", round(time.time() - start, 3))

    metrics_path = results_dir / "agent_ablation_metrics.csv"
    summary_path = results_dir / "agent_ablation_summary.md"
    scores_path = results_dir / "agent_test_scores.csv"
    config_path = results_dir / "agent_ablation_config.json"

    results.to_csv(metrics_path, index=False)
    test_scores.assign(target=y_test.to_numpy()).to_csv(scores_path, index=False)
    write_summary(results, summary_path, args.split)
    config_path.write_text(
        json.dumps(
            {
                "python": "python3.12",
                "agents": selected_agents,
                "split": args.split,
                "base_model": "LightGBM",
                "ensemble_model": "LogisticRegression",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nSaved metrics: {metrics_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
