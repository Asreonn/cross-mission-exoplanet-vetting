#!/usr/bin/env python3.12
"""Study decision thresholds and special agent roles."""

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
    raise RuntimeError("Repository root could not be located from script path.")


def parse_agent_filter(raw_value: str | None) -> list[str]:
    if not raw_value:
        return list(AGENT_CONFIGS)
    requested = [item.strip() for item in raw_value.split(",") if item.strip()]
    unknown = sorted(set(requested) - set(AGENT_CONFIGS))
    if unknown:
        raise ValueError(f"Unknown agents: {unknown}")
    return requested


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
        n_estimators=800,
        learning_rate=0.02,
        num_leaves=64,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=2,
        verbose=-1,
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def three_way_split(X: pd.DataFrame, y: pd.Series, groups: pd.Series, split_kind: str):
    if split_kind == "random":
        X_train_val, X_test, y_train_val, y_test, groups_train_val, groups_test = train_test_split(
            X,
            y,
            groups,
            test_size=0.2,
            stratify=y,
            random_state=RANDOM_STATE,
        )
        X_train, X_val, y_train, y_val, groups_train, groups_val = train_test_split(
            X_train_val,
            y_train_val,
            groups_train_val,
            test_size=0.25,
            stratify=y_train_val,
            random_state=RANDOM_STATE,
        )
        return X_train, X_val, X_test, y_train, y_val, y_test, groups_train, groups_val, groups_test

    first = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_val_idx, test_idx = next(first.split(X, y, groups))
    X_train_val, X_test = X.iloc[train_val_idx], X.iloc[test_idx]
    y_train_val, y_test = y.iloc[train_val_idx], y.iloc[test_idx]
    groups_train_val, groups_test = groups.iloc[train_val_idx], groups.iloc[test_idx]

    second = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_STATE)
    train_idx, val_idx = next(second.split(X_train_val, y_train_val, groups_train_val))
    X_train, X_val = X_train_val.iloc[train_idx], X_train_val.iloc[val_idx]
    y_train, y_val = y_train_val.iloc[train_idx], y_train_val.iloc[val_idx]
    groups_train, groups_val = groups_train_val.iloc[train_idx], groups_train_val.iloc[val_idx]

    if min(y_train.nunique(), y_val.nunique(), y_test.nunique()) < 2:
        return three_way_split(X, y, groups, "random")
    return X_train, X_val, X_test, y_train, y_val, y_test, groups_train, groups_val, groups_test


def evaluate_scores(y_true: pd.Series, scores: np.ndarray, threshold: float, label: str) -> dict[str, float | int | str]:
    y_pred = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "strategy": label,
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


def best_f1_threshold(y_true: pd.Series, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    if len(thresholds) == 0:
        return 0.5
    best_idx = int(np.nanargmax(f1[:-1]))
    return float(thresholds[best_idx])


def youden_threshold(y_true: pd.Series, scores: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    best_idx = int(np.argmax(tpr - fpr))
    return float(thresholds[best_idx])


def high_recall_threshold(y_true: pd.Series, scores: np.ndarray, target_recall: float = 0.9) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    valid = np.where(recall[:-1] >= target_recall)[0]
    if len(valid) == 0:
        return best_f1_threshold(y_true, scores)
    best_idx = valid[np.argmax(precision[:-1][valid])]
    return float(thresholds[best_idx])


def binary_rule_metrics(y_true: pd.Series, y_pred: pd.Series | np.ndarray, label: str) -> dict[str, float | int | str]:
    y_pred = np.asarray(y_pred).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "rule": label,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision,
        "recall": recall,
        "f1": f1,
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


def write_summary(metrics: pd.DataFrame, rules: pd.DataFrame, output_path: Path, split_kind: str) -> None:
    best = metrics[metrics["strategy"] == "best_f1_validation"].copy()
    lines = [
        "# Case 02 Threshold Calibration Summary",
        "",
        f"Split strategy: `{split_kind}`",
        "",
        "## Best-F1 Validation Thresholds",
        "",
        markdown_table(best[["agent", "threshold", "f1", "precision", "recall", "roc_auc", "tn", "fp", "fn", "tp"]]),
        "",
        "## Agent 6 and Agent 8 Domain Rules",
        "",
        markdown_table(rules),
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", help="Comma-separated agent folder names.")
    parser.add_argument("--split", choices=["group", "random"], default="group")
    args = parser.parse_args()

    repo_root = find_repo_root()
    results_dir = repo_root / "case_studies" / "case_02_threshold_calibration" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    rule_rows = []
    selected_agents = parse_agent_filter(args.agents)

    for agent_name in selected_agents:
        config = AGENT_CONFIGS[agent_name]
        df = pd.read_csv(repo_root / "agents" / agent_name / f"{agent_name}_data.csv")
        X = df[config["features"]].copy()
        y = df["target"].astype(int)
        groups = df["host_star_id"].astype(str)

        X_train, X_val, X_test, y_train, y_val, y_test, _, _, _ = three_way_split(X, y, groups, args.split)
        pipeline = build_pipeline(X_train)

        start = time.time()
        pipeline.fit(X_train, y_train)
        val_scores = pipeline.predict_proba(X_val)[:, 1]
        test_scores = pipeline.predict_proba(X_test)[:, 1]
        elapsed = time.time() - start

        thresholds = {
            "default_0_5": 0.5,
            "best_f1_validation": best_f1_threshold(y_val, val_scores),
            "youden_validation": youden_threshold(y_val, val_scores),
            "high_recall_validation": high_recall_threshold(y_val, val_scores),
        }

        for strategy, threshold in thresholds.items():
            metrics = evaluate_scores(y_test, test_scores, threshold, strategy)
            rows.append(
                {
                    "agent": agent_name,
                    "agent_display": config["name"],
                    "n_train": len(X_train),
                    "n_val": len(X_val),
                    "n_test": len(X_test),
                    "train_eval_seconds": round(elapsed, 3),
                    **metrics,
                }
            )

        print(
            f"{agent_name} | default F1={rows[-4]['f1']:.4f} | "
            f"best-val-thr={thresholds['best_f1_validation']:.4f} "
            f"test F1={rows[-3]['f1']:.4f}"
        )

        if agent_name == "agent_6_multi_system":
            rule_rows.append(
                {
                    "agent": agent_name,
                    **binary_rule_metrics(
                        y_test,
                        (X_test["num_planets_in_system"] > 1).astype(int),
                        "multiplicity_boost_num_planets_gt_1",
                    ),
                }
            )
            rule_rows.append(
                {
                    "agent": agent_name,
                    **binary_rule_metrics(
                        y_test,
                        (X_test["num_planets_in_system"] >= 3).astype(int),
                        "high_confidence_multiplicity_num_planets_ge_3",
                    ),
                }
            )

        if agent_name == "agent_8_false_positive":
            no_flags = ((X_test["fp_flag_co"] == 0) & (X_test["fp_flag_ss"] == 0)).astype(int)
            any_flag = ((X_test["fp_flag_co"] == 1) | (X_test["fp_flag_ss"] == 1)).astype(int)
            rule_rows.append(
                {
                    "agent": agent_name,
                    **binary_rule_metrics(y_test, no_flags, "positive_if_no_false_positive_flags"),
                }
            )
            rule_rows.append(
                {
                    "agent": agent_name,
                    **binary_rule_metrics(1 - y_test, any_flag, "false_positive_risk_if_any_flag"),
                }
            )

    metrics_df = pd.DataFrame(rows)
    rules_df = pd.DataFrame(rule_rows)

    metrics_path = results_dir / "threshold_metrics.csv"
    rules_path = results_dir / "domain_rule_metrics.csv"
    summary_path = results_dir / "threshold_summary.md"
    config_path = results_dir / "threshold_config.json"

    metrics_df.to_csv(metrics_path, index=False)
    rules_df.to_csv(rules_path, index=False)
    write_summary(metrics_df, rules_df, summary_path, args.split)
    config_path.write_text(
        json.dumps(
            {
                "python": "python3.12",
                "split": args.split,
                "agents": selected_agents,
                "model": "LightGBM",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nSaved metrics: {metrics_path}")
    print(f"Saved rules: {rules_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
