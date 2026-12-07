#!/usr/bin/env python3.12
"""Tune selected Pipeline 2 agent architectures with group-aware OOF scoring."""

from __future__ import annotations

import argparse
import importlib.util
import json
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
from sklearn.model_selection import GroupKFold, ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42
EARTH_DENSITY_G_CM3 = 5.514
MIN_PHYSICAL_DENSITY_G_CM3 = 0.1
MAX_PHYSICAL_DENSITY_G_CM3 = 30.0

AGENT_CONFIGS: dict[str, dict[str, Any]] = {
    "agent_1_orbital_periodicity": {
        "display": "Orbital Periodicity",
        "model": "catboost",
        "features": ["period", "period_error", "duration", "semi_major_axis", "eccentricity", "eccentricity_available"],
    },
    "agent_2_transit_photometry": {
        "display": "Transit Photometry",
        "model": "catboost",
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
        "display": "Host Star",
        "model": "catboost",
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
        "display": "Planet Plausibility",
        "model": "catboost",
        "features": ["planet_radius", "equilibrium_temp", "insolation_flux"],
    },
    "agent_5_contamination": {
        "display": "Contamination",
        "model": "catboost",
        "low_signal": True,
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
        "display": "Multi-System",
        "model": "random_forest",
        "role": "multiplicity_evidence",
        "features": ["num_planets_in_system", "ttv_flag", "ttv_flag_available"],
    },
    "agent_7_signal_quality": {
        "display": "Signal Quality",
        "model": "catboost",
        "features": ["snr", "snr_available", "period_error"],
    },
    "agent_8_false_positive": {
        "display": "False-Positive Control",
        "model": "logistic_regression",
        "role": "false_positive_risk_evidence",
        "features": ["fp_flag_co", "fp_flag_ss", "fp_flag_co_available", "fp_flag_ss_available"],
    },
    "agent_9_transit_diagnostic": {
        "display": "Transit Diagnostic",
        "model": "external_light_curve_cnn",
        "role": "raw_light_curve_morphology_evidence",
        "external_predictions": True,
        "requires_light_curve_data": True,
        "features": [],
    },
}


def find_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "agents").is_dir() and (parent / "processed_data").is_dir():
            return parent
    raise RuntimeError("Repository root could not be located.")


REPO_ROOT = find_repo_root()
CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = CASE_DIR / "results"


def module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def is_tunable_agent(agent_name: str) -> bool:
    return not bool(AGENT_CONFIGS[agent_name].get("external_predictions", False))


def parse_agents(raw_value: str | None) -> list[str]:
    if not raw_value or raw_value == "all":
        return [agent for agent in AGENT_CONFIGS if is_tunable_agent(agent)]
    requested = [item.strip() for item in raw_value.split(",") if item.strip()]
    unknown = sorted(set(requested) - set(AGENT_CONFIGS))
    if unknown:
        raise ValueError(f"Unknown agents: {unknown}")
    external = [agent for agent in requested if not is_tunable_agent(agent)]
    if external:
        raise ValueError(
            "External light-curve agents are not tuned by this tabular case study: "
            f"{external}. Run case_08 with real light-curve arrays instead."
        )
    return requested


def cap_grid(grid: list[dict[str, Any]], max_combinations: int) -> list[dict[str, Any]]:
    if max_combinations <= 0 or len(grid) <= max_combinations:
        return grid
    rng = np.random.default_rng(RANDOM_STATE)
    selected = sorted(rng.choice(len(grid), size=max_combinations, replace=False).tolist())
    return [grid[idx] for idx in selected]


def param_grid(model_name: str, grid_kind: str, max_combinations: int) -> list[dict[str, Any]]:
    if model_name == "catboost":
        if grid_kind == "paper":
            grid = list(
                ParameterGrid(
                    {
                        "iterations": [500, 800, 1100],
                        "learning_rate": [0.015, 0.03, 0.05],
                        "depth": [4, 6, 8],
                        "l2_leaf_reg": [1, 3, 6],
                    }
                )
            )
        elif grid_kind == "full":
            grid = list(
                ParameterGrid(
                    {
                        "iterations": [500, 700],
                        "learning_rate": [0.02, 0.03, 0.05],
                        "depth": [4, 6],
                        "l2_leaf_reg": [3, 6],
                    }
                )
            )
        else:
            grid = list(
                ParameterGrid(
                    {
                        "iterations": [500, 700],
                        "learning_rate": [0.03],
                        "depth": [4, 6],
                        "l2_leaf_reg": [3],
                    }
                )
            )
        return cap_grid(grid, max_combinations)

    if model_name == "random_forest":
        if grid_kind == "paper":
            grid = list(
                ParameterGrid(
                    {
                        "n_estimators": [400, 800, 1200],
                        "max_depth": [None, 3, 5, 8],
                        "min_samples_leaf": [1, 2, 4, 8],
                        "max_features": ["sqrt", "log2", None],
                    }
                )
            )
        elif grid_kind == "full":
            grid = list(
                ParameterGrid(
                    {
                        "n_estimators": [400, 700],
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
                        "n_estimators": [400],
                        "max_depth": [None, 4],
                        "min_samples_leaf": [1, 2],
                        "max_features": ["sqrt"],
                    }
                )
            )
        return cap_grid(grid, max_combinations)

    if model_name == "extra_trees":
        if grid_kind == "paper":
            grid = list(
                ParameterGrid(
                    {
                        "n_estimators": [500, 900, 1300],
                        "max_depth": [None, 4, 8],
                        "min_samples_leaf": [1, 2, 4, 8],
                        "max_features": ["sqrt", "log2", None],
                    }
                )
            )
        else:
            grid = list(
                ParameterGrid(
                    {
                        "n_estimators": [400, 700] if grid_kind == "full" else [500],
                        "max_depth": [None, 6] if grid_kind == "full" else [None],
                        "min_samples_leaf": [1, 2, 4] if grid_kind == "full" else [1, 2],
                        "max_features": ["sqrt", None],
                    }
                )
            )
        return cap_grid(grid, max_combinations)

    if model_name == "logistic_regression":
        if grid_kind == "paper":
            values = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
        elif grid_kind == "full":
            values = [0.25, 0.5, 1.0, 2.0, 4.0]
        else:
            values = [0.5, 1.0, 2.0]
        grid = list(
            ParameterGrid(
                {
                    "C": values,
                    "penalty": ["l2"],
                }
            )
        )
        return cap_grid(grid, max_combinations)

    raise ValueError(f"Unsupported model for tuning: {model_name}")


def parse_seeds(raw_value: str) -> list[int]:
    return [int(item.strip()) for item in raw_value.split(",") if item.strip()]


def build_model(model_name: str, params: dict[str, Any], seed: int) -> Any:
    if model_name == "catboost":
        if not module_available("catboost"):
            raise RuntimeError("CatBoost is required for selected agent tuning.")
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            **params,
            loss_function="Logloss",
            auto_class_weights="Balanced",
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
        )

    if model_name == "random_forest":
        return RandomForestClassifier(
            **params,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=2,
        )

    if model_name == "extra_trees":
        return ExtraTreesClassifier(
            **params,
            class_weight="balanced",
            random_state=seed,
            n_jobs=2,
        )

    if model_name == "logistic_regression":
        return LogisticRegression(
            **params,
            max_iter=3000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=seed,
        )

    raise ValueError(f"Unsupported model: {model_name}")


def build_pipeline(model_name: str, params: dict[str, Any], X: pd.DataFrame, seed: int) -> Pipeline:
    categorical_cols = [col for col in X.columns if X[col].dtype == "object"]
    numeric_cols = [col for col in X.columns if col not in categorical_cols]
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric_cols,
            ),
            (
                "categorical",
                Pipeline(
                    [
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
    return Pipeline([("preprocess", preprocessor), ("model", build_model(model_name, params, seed))])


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


def tune_agent(
    agent_name: str,
    grid_kind: str,
    n_folds: int,
    optimize_metric: str,
    max_combinations: int,
    seeds: list[int],
) -> tuple[list[dict[str, Any]], np.ndarray]:
    config = AGENT_CONFIGS[agent_name]
    df = pd.read_csv(REPO_ROOT / "agents" / agent_name / f"{agent_name}_data.csv")
    X = df[config["features"]].copy()
    y = df["target"].astype(int)
    groups = df["host_star_id"].astype(str)
    splits, split_strategy = split_folds(y, groups, n_folds, seeds[0])

    rows = []
    best_row: dict[str, Any] | None = None
    best_oof: np.ndarray | None = None

    for params in param_grid(str(config["model"]), grid_kind, max_combinations):
        start = time.time()
        oof_sum = np.zeros(len(df), dtype=float)
        seed_metrics = []
        for seed in seeds:
            seed_oof = np.zeros(len(df), dtype=float)
            seed_splits, _ = split_folds(y, groups, n_folds, seed)
            for train_idx, val_idx in seed_splits:
                model = build_pipeline(str(config["model"]), params, X.iloc[train_idx], seed)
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
            "agent": agent_name,
            "display": config["display"],
            "model": config["model"],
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
            "low_signal": bool(config.get("low_signal", False)),
            "role": config.get("role", "decision_evidence"),
        }
        rows.append(row)

        if best_row is None or (float(row[optimize_metric]), float(row["f1"])) > (
            float(best_row[optimize_metric]),
            float(best_row["f1"]),
        ):
            best_row = row
            best_oof = oof.copy()

        print(
            f"{agent_name} params={params} {optimize_metric}={row[optimize_metric]:.4f} "
            f"f1={row['f1']:.4f} auc={row['roc_auc']:.4f}",
            flush=True,
        )

    if best_oof is None:
        raise RuntimeError(f"No tuning result produced for {agent_name}")
    return rows, best_oof


def estimate_mass_earth_radii(radius_re: float) -> float:
    if pd.isna(radius_re) or radius_re <= 0:
        return np.nan
    radius = float(radius_re)
    if radius < 1.23:
        return 0.9718 * radius**3.58
    if radius < 14.26:
        return 1.436 * radius**1.70
    if radius < 27.0:
        return 0.486 * radius**1.01
    return np.nan


def append_density_feature(df: pd.DataFrame) -> pd.DataFrame:
    mass_est = df["planet_radius"].apply(estimate_mass_earth_radii)
    density = (mass_est / df["planet_radius"].pow(3)) * EARTH_DENSITY_G_CM3
    density = density.replace([np.inf, -np.inf], np.nan)
    plausible = pd.Series(pd.NA, index=df.index, dtype="Int64")
    valid = density.notna()
    plausible.loc[valid] = (
        (density[valid] >= MIN_PHYSICAL_DENSITY_G_CM3)
        & (density[valid] <= MAX_PHYSICAL_DENSITY_G_CM3)
    ).astype("int64")
    df["planet_density_plausible"] = plausible.fillna(-1).astype("int8")
    return df


def build_oof_output(selected_agents: list[str], best_oofs: dict[str, np.ndarray]) -> pd.DataFrame:
    base = pd.read_csv(
        REPO_ROOT / "processed_data" / "phase3_final.csv",
        usecols=["host_star_id", "source_mission", "planet_radius", "target"],
    ).reset_index(names="row_index")
    base = append_density_feature(base)
    output = base[["row_index", "host_star_id", "source_mission", "target", "planet_density_plausible"]].copy()
    for agent_name in selected_agents:
        output[f"{agent_name}_tuned_oof_probability"] = best_oofs[agent_name]
    for agent_name, config in AGENT_CONFIGS.items():
        if not bool(config.get("external_predictions", False)):
            continue
        path = REPO_ROOT / "pipeline_2" / "agents" / agent_name / "results" / "oof_predictions.csv"
        expected_col = f"{agent_name}_oof_probability"
        if not path.is_file():
            continue
        external = pd.read_csv(path, usecols=["row_index", expected_col])
        output = output.merge(external, on="row_index", how="left", validate="one_to_one")
        if output[expected_col].isna().any():
            raise ValueError(f"External OOF predictions contain missing rows for {agent_name}: {path}")
    return output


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


def write_summary(best_df: pd.DataFrame, args: argparse.Namespace) -> None:
    cols = ["agent", "model", "threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "avg_precision", "low_signal"]
    lines = [
        "# Case 10 Selected Agent Hyperparameter Tuning Summary",
        "",
        "This study tunes the selected Pipeline 2 agent architectures only.",
        "",
        f"Grid: `{args.grid}`",
        f"Folds: `{args.folds}`",
        f"Optimization metric: `{args.optimize_metric}`",
        "",
        "## Best Params By Agent",
        "",
        markdown_table(best_df[cols]),
        "",
        "Agent 5 remains marked as low-signal; tuning it does not automatically include it in the final meta-model.",
        "Agent 9 is external and light-curve based, so this tabular tuning case does not optimize it.",
        "",
    ]
    (RESULTS_DIR / "agent_tuning_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", default="all")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--grid", choices=["quick", "full", "paper"], default="quick")
    parser.add_argument("--optimize-metric", choices=["roc_auc", "f1", "avg_precision"], default="roc_auc")
    parser.add_argument("--seeds", default="42")
    parser.add_argument(
        "--max-combinations",
        type=int,
        default=0,
        help="Deterministically sample at most this many parameter combinations per agent; 0 means no cap.",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    selected_agents = parse_agents(args.agents)
    seeds = parse_seeds(args.seeds)
    rows: list[dict[str, Any]] = []
    best_oofs: dict[str, np.ndarray] = {}

    for agent_name in selected_agents:
        agent_rows, best_oof = tune_agent(
            agent_name,
            args.grid,
            args.folds,
            args.optimize_metric,
            args.max_combinations,
            seeds,
        )
        rows.extend(agent_rows)
        best_oofs[agent_name] = best_oof

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(RESULTS_DIR / "agent_tuning_metrics.csv", index=False)

    best_df = (
        metrics_df.sort_values(["agent", args.optimize_metric, "f1"], ascending=[True, False, False])
        .groupby("agent", as_index=False)
        .head(1)
        .reset_index(drop=True)
    )
    best_df.to_csv(RESULTS_DIR / "agent_tuning_best_metrics.csv", index=False)

    best_payload = {
        "grid": args.grid,
        "folds": args.folds,
        "max_combinations": args.max_combinations,
        "seeds": seeds,
        "optimize_metric": args.optimize_metric,
        "agents": {
            row["agent"]: {
                "model": row["model"],
                "params": json.loads(row["params_json"]),
                "features": AGENT_CONFIGS[row["agent"]]["features"],
                "low_signal": bool(row["low_signal"]),
                "role": row["role"],
                "metrics": {
                    "roc_auc": row["roc_auc"],
                    "f1": row["f1"],
                    "precision": row["precision"],
                    "recall": row["recall"],
                    "threshold": row["threshold"],
                },
            }
            for row in best_df.to_dict(orient="records")
        },
    }
    (RESULTS_DIR / "best_agent_params.json").write_text(json.dumps(to_builtin(best_payload), indent=2), encoding="utf-8")

    oof_df = build_oof_output(selected_agents, best_oofs)
    oof_df.to_csv(RESULTS_DIR / "tuned_agent_oof_predictions.csv", index=False)

    config = {
        "selected_agents": selected_agents,
        "grid": args.grid,
        "folds": args.folds,
        "max_combinations": args.max_combinations,
        "seeds": seeds,
        "optimize_metric": args.optimize_metric,
        "source": "selected Pipeline 2 architecture families",
    }
    (RESULTS_DIR / "agent_tuning_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    write_summary(best_df, args)

    print(f"Saved metrics: {RESULTS_DIR / 'agent_tuning_metrics.csv'}")
    print(f"Saved best params: {RESULTS_DIR / 'best_agent_params.json'}")
    print(f"Saved tuned OOF meta input: {RESULTS_DIR / 'tuned_agent_oof_predictions.csv'}")


if __name__ == "__main__":
    main()
