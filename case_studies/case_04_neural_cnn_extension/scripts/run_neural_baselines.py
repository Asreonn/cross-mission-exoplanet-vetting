#!/usr/bin/env python3.12
"""Train neural tabular baselines for selected expert agents."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    os.environ.pop("CUDA_VISIBLE_DEVICES")

import numpy as np
import pandas as pd
import tensorflow as tf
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
    if raw_value in (None, ""):
        return ["agent_2_transit_photometry", "agent_6_multi_system", "agent_8_false_positive"]
    if raw_value == "all":
        return list(AGENT_CONFIGS)
    requested = [item.strip() for item in raw_value.split(",") if item.strip()]
    unknown = sorted(set(requested) - set(AGENT_CONFIGS))
    if unknown:
        raise ValueError(f"Unknown agents: {unknown}")
    return requested


def parse_seeds(raw_value: str) -> list[int]:
    return [int(item.strip()) for item in raw_value.split(",") if item.strip()]


def three_way_split(X: pd.DataFrame, y: pd.Series, groups: pd.Series, split_kind: str, seed: int):
    if split_kind == "random":
        X_train_val, X_test, y_train_val, y_test, groups_train_val, groups_test = train_test_split(
            X,
            y,
            groups,
            test_size=0.2,
            stratify=y,
            random_state=seed,
        )
        X_train, X_val, y_train, y_val, groups_train, groups_val = train_test_split(
            X_train_val,
            y_train_val,
            groups_train_val,
            test_size=0.25,
            stratify=y_train_val,
            random_state=seed,
        )
        return X_train, X_val, X_test, y_train, y_val, y_test, groups_train, groups_val, groups_test

    first = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_val_idx, test_idx = next(first.split(X, y, groups))
    X_train_val, X_test = X.iloc[train_val_idx], X.iloc[test_idx]
    y_train_val, y_test = y.iloc[train_val_idx], y.iloc[test_idx]
    groups_train_val, groups_test = groups.iloc[train_val_idx], groups.iloc[test_idx]

    second = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    train_idx, val_idx = next(second.split(X_train_val, y_train_val, groups_train_val))
    X_train, X_val = X_train_val.iloc[train_idx], X_train_val.iloc[val_idx]
    y_train, y_val = y_train_val.iloc[train_idx], y_train_val.iloc[val_idx]
    groups_train, groups_val = groups_train_val.iloc[train_idx], groups_train_val.iloc[val_idx]

    if min(y_train.nunique(), y_val.nunique(), y_test.nunique()) < 2:
        return three_way_split(X, y, groups, "random", seed)
    return X_train, X_val, X_test, y_train, y_val, y_test, groups_train, groups_val, groups_test


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical_cols = [col for col in X.columns if X[col].dtype == "object"]
    numeric_cols = [col for col in X.columns if col not in categorical_cols]
    return ColumnTransformer(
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


def class_weights(y: pd.Series) -> dict[int, float]:
    neg = int((y == 0).sum())
    pos = int((y == 1).sum())
    total = len(y)
    return {0: total / (2 * neg), 1: total / (2 * pos)}


def build_mlp(input_dim: int, learning_rate: float) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(input_dim,), name="features")
    x = tf.keras.layers.Dense(96, activation="relu")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    x = tf.keras.layers.Dense(48, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.15)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="tabular_mlp")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(name="auc"), tf.keras.metrics.AUC(curve="PR", name="pr_auc")],
    )
    return model


def build_tabular_cnn(input_dim: int, learning_rate: float) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(input_dim, 1), name="feature_sequence")
    x = tf.keras.layers.Conv1D(32, kernel_size=3, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Conv1D(24, kernel_size=3, padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="tabular_1d_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(name="auc"), tf.keras.metrics.AUC(curve="PR", name="pr_auc")],
    )
    return model


def best_f1_threshold(y_true: pd.Series, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    if len(thresholds) == 0:
        return 0.5
    best_idx = int(np.nanargmax(f1[:-1]))
    return float(thresholds[best_idx])


def evaluate(y_true: pd.Series, scores: np.ndarray, threshold: float, strategy: str) -> dict[str, float | int | str]:
    y_pred = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "strategy": strategy,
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


def write_summary(metrics: pd.DataFrame, output_path: Path, split_kind: str) -> None:
    lines = [
        "# Case 04 Neural Baselines Summary",
        "",
        f"Split strategy: `{split_kind}`",
        "",
        "The CNN model is a tabular 1D feature encoder. It is not a raw light-curve CNN.",
        "",
        "## Metrics",
        "",
        markdown_table(metrics),
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def train_and_score(
    model: tf.keras.Model,
    architecture: str,
    X_train_np: np.ndarray,
    X_val_np: np.ndarray,
    X_test_np: np.ndarray,
    y_train: pd.Series,
    y_val: pd.Series,
    epochs: int,
    batch_size: int,
    patience: int,
    min_delta: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    print(
        f"Training {architecture}: max_epochs={epochs}, patience={patience}, "
        f"batch_size={batch_size}, train={len(y_train)}, val={len(y_val)}",
        flush=True,
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=patience,
            min_delta=min_delta,
            restore_best_weights=True,
        )
    ]
    history = model.fit(
        X_train_np,
        y_train.to_numpy(),
        validation_data=(X_val_np, y_val.to_numpy()),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights(y_train),
        callbacks=callbacks,
        verbose=0,
    )
    val_scores = model.predict(X_val_np, verbose=0).reshape(-1)
    test_scores = model.predict(X_test_np, verbose=0).reshape(-1)
    print(f"{architecture} trained for {len(history.history['loss'])} epochs")
    return val_scores, test_scores, len(history.history["loss"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", help="Comma-separated agent folder names, or 'all'.")
    parser.add_argument("--split", choices=["group", "random"], default="group")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min-delta", type=float, default=0.0005)
    parser.add_argument("--seeds", default="42")
    args = parser.parse_args()

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    repo_root = find_repo_root()
    results_dir = repo_root / "case_studies" / "case_04_neural_cnn_extension" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    selected_agents = parse_agent_filter(args.agents)
    seeds = parse_seeds(args.seeds)
    rows = []
    start_all = time.time()

    for seed in seeds:
        tf.keras.utils.set_random_seed(seed)
        for agent_name in selected_agents:
            config = AGENT_CONFIGS[agent_name]
            df = pd.read_csv(repo_root / "agents" / agent_name / f"{agent_name}_data.csv")
            X = df[config["features"]].copy()
            y = df["target"].astype(int)
            groups = df["host_star_id"].astype(str)
            X_train, X_val, X_test, y_train, y_val, y_test, _, _, _ = three_way_split(X, y, groups, args.split, seed)

            preprocessor = build_preprocessor(X_train)
            X_train_np = preprocessor.fit_transform(X_train).astype("float32")
            X_val_np = preprocessor.transform(X_val).astype("float32")
            X_test_np = preprocessor.transform(X_test).astype("float32")
            input_dim = X_train_np.shape[1]

            for architecture in ["mlp", "tabular_1d_cnn"]:
                start = time.time()
                print(f"seed={seed} | {agent_name} | starting {architecture}", flush=True)
                if architecture == "mlp":
                    model = build_mlp(input_dim, args.learning_rate)
                    train_x, val_x, test_x = X_train_np, X_val_np, X_test_np
                else:
                    model = build_tabular_cnn(input_dim, args.learning_rate)
                    train_x = X_train_np.reshape((-1, input_dim, 1))
                    val_x = X_val_np.reshape((-1, input_dim, 1))
                    test_x = X_test_np.reshape((-1, input_dim, 1))

                val_scores, test_scores, epochs_ran = train_and_score(
                    model,
                    architecture,
                    train_x,
                    val_x,
                    test_x,
                    y_train,
                    y_val,
                    args.epochs,
                    args.batch_size,
                    args.patience,
                    args.min_delta,
                )
                best_threshold = best_f1_threshold(y_val, val_scores)

                for strategy, threshold in {"default_0_5": 0.5, "best_f1_validation": best_threshold}.items():
                    rows.append(
                        {
                            "seed": seed,
                            "agent": agent_name,
                            "agent_display": config["name"],
                            "architecture": architecture,
                            "split": args.split,
                            "n_train": len(X_train),
                            "n_val": len(X_val),
                            "n_test": len(X_test),
                            "input_dim": input_dim,
                            "epochs_ran": epochs_ran,
                            "train_eval_seconds": round(time.time() - start, 3),
                            **evaluate(y_test, test_scores, threshold, strategy),
                        }
                    )
                print(
                    f"seed={seed} | {agent_name} | {architecture} | "
                    f"AUC={rows[-1]['roc_auc']:.4f} F1={rows[-1]['f1']:.4f}"
                    ,
                    flush=True,
                )

    metrics = pd.DataFrame(rows)
    metrics_path = results_dir / "neural_metrics.csv"
    summary_path = results_dir / "neural_summary.md"
    config_path = results_dir / "neural_config.json"

    metrics.to_csv(metrics_path, index=False)
    write_summary(metrics, summary_path, args.split)
    config_path.write_text(
        json.dumps(
            {
                "python": "python3.12",
                "tensorflow": tf.__version__,
                "split": args.split,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "patience": args.patience,
                "min_delta": args.min_delta,
                "seeds": seeds,
                "agents": selected_agents,
                "elapsed_seconds": round(time.time() - start_all, 3),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nSaved metrics: {metrics_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
