#!/usr/bin/env python3.12
"""Train on one mission and test on another mission."""

from __future__ import annotations

import argparse
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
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
        if (parent / "processed_data" / "phase3_final.csv").is_file():
            return parent
    raise RuntimeError("Repository root could not be located.")


def parse_agent_filter(raw_value: str | None) -> list[str]:
    if not raw_value:
        return list(AGENT_CONFIGS)
    requested = [item.strip() for item in raw_value.split(",") if item.strip()]
    unknown = sorted(set(requested) - set(AGENT_CONFIGS))
    if unknown:
        raise ValueError(f"Unknown agents: {unknown}")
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


def evaluate(y_true: pd.Series, scores: np.ndarray) -> dict[str, float | int]:
    y_pred = (scores >= 0.5).astype(int)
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


def load_agent_df(repo_root: Path, agent_name: str) -> pd.DataFrame:
    agent_df = pd.read_csv(repo_root / "agents" / agent_name / f"{agent_name}_data.csv")
    phase3 = pd.read_csv(repo_root / "processed_data" / "phase3_final.csv", usecols=["source_mission", "target"])
    if len(agent_df) != len(phase3):
        raise ValueError(f"Cannot align source_mission for {agent_name}; row counts differ.")
    if not agent_df["target"].astype(int).equals(phase3["target"].astype(int)):
        raise ValueError(f"Cannot align source_mission for {agent_name}; target order differs.")
    agent_df["source_mission_for_split"] = phase3["source_mission"].astype(str)
    return agent_df


def write_summary(results: pd.DataFrame, output_path: Path) -> None:
    best = results.sort_values(["agent", "roc_auc"], ascending=[True, False]).groupby("agent").head(3)
    lines = [
        "# Case 06 Mission Generalization Summary",
        "",
        "Mission identity is used only for splitting train/test domains. It should not be used as a shortcut feature.",
        "",
        "## Top Cross-Mission Results by Agent",
        "",
        markdown_table(best[["agent", "train_mission", "test_mission", "roc_auc", "f1", "precision", "recall"]]),
        "",
        "## Full Results",
        "",
        markdown_table(results),
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", help="Comma-separated agent folder names.")
    parser.add_argument("--min-class", type=int, default=20, help="Minimum samples per class in train and test split.")
    args = parser.parse_args()

    repo_root = find_repo_root()
    results_dir = repo_root / "case_studies" / "case_06_mission_generalization" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    selected_agents = parse_agent_filter(args.agents)

    for agent_name in selected_agents:
        config = AGENT_CONFIGS[agent_name]
        df = load_agent_df(repo_root, agent_name)
        features = [feature for feature in config["features"] if feature != "source_mission"]
        missions = sorted(df["source_mission_for_split"].dropna().unique())

        for train_mission, test_mission in permutations(missions, 2):
            train_df = df[df["source_mission_for_split"] == train_mission]
            test_df = df[df["source_mission_for_split"] == test_mission]
            y_train = train_df["target"].astype(int)
            y_test = test_df["target"].astype(int)
            if y_train.value_counts().min() < args.min_class or y_test.value_counts().min() < args.min_class:
                continue

            X_train = train_df[features].copy()
            X_test = test_df[features].copy()
            pipeline = build_pipeline(X_train)
            pipeline.fit(X_train, y_train)
            scores = pipeline.predict_proba(X_test)[:, 1]
            metrics = evaluate(y_test, scores)
            rows.append(
                {
                    "agent": agent_name,
                    "agent_display": config["name"],
                    "train_mission": train_mission,
                    "test_mission": test_mission,
                    "n_train": len(train_df),
                    "n_test": len(test_df),
                    "features_used": ",".join(features),
                    **metrics,
                }
            )
            print(f"{agent_name} | {train_mission}->{test_mission} | AUC={metrics['roc_auc']:.4f}")

    results = pd.DataFrame(rows)
    metrics_path = results_dir / "mission_generalization_metrics.csv"
    summary_path = results_dir / "mission_generalization_summary.md"
    config_path = results_dir / "mission_generalization_config.json"

    results.to_csv(metrics_path, index=False)
    write_summary(results, summary_path)
    config_path.write_text(
        json.dumps(
            {
                "python": "python3.12",
                "agents": selected_agents,
                "runtime_agent": False,
                "purpose": "offline domain-shift validation",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nSaved metrics: {metrics_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
