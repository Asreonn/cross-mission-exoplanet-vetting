#!/usr/bin/env python3.12
"""Define and optionally prototype a CNN-based transit diagnostic agent."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    os.environ.pop("CUDA_VISIBLE_DEVICES")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


RANDOM_STATE = 42
AGENT_NAME = "agent_9_transit_diagnostic"


def find_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "case_studies").is_dir() and (parent / "agents").is_dir():
            return parent
    raise RuntimeError("Repository root could not be located.")


def diagnostic_contract() -> dict[str, object]:
    return {
        "agent_name": AGENT_NAME,
        "runtime_agent": True,
        "purpose": "Learn raw transit morphology evidence unavailable in catalog-only agents.",
        "literature_basis": [
            {
                "method": "AstroNet-style folded light-curve CNN",
                "adaptation": "Separate global and local phase-folded flux encoders.",
            },
            {
                "method": "TESS vetting CNN",
                "adaptation": "Secondary-eclipse view for eclipsing-binary rejection.",
            },
            {
                "method": "ExoMiner-style diagnostic branches",
                "adaptation": "Odd/even, centroid, and morphology scores exposed as expert evidence.",
            },
        ],
        "required_inputs": {
            "candidate_id": "Stable candidate identifier.",
            "global_phase": "1D global phase coordinates covering the full orbital period.",
            "global_flux": "1D normalized global folded light-curve flux array.",
            "local_phase": "1D local phase coordinates around the primary transit.",
            "local_flux": "1D normalized local transit-window flux array.",
            "secondary_flux": "Optional 1D local view around the strongest secondary-eclipse location.",
            "odd_flux": "Optional 1D odd-transit folded flux array.",
            "even_flux": "Optional 1D even-transit folded flux array.",
            "centroid_x": "Optional 1D centroid x-shift array during transit.",
            "centroid_y": "Optional 1D centroid y-shift array during transit.",
            "diagnostic_scalars": "Optional non-label vetting scalars such as odd/even delta and centroid shift.",
        },
        "outputs": {
            "agent_9_transit_diagnostic_oof_probability": "OOF probability used for validation-time meta training.",
            "agent_9_transit_diagnostic_full_probability": "Runtime-style probability produced by the final diagnostic model.",
            "transit_morphology_score": "Probability that morphology is planet-like.",
            "odd_even_consistency_score": "Consistency of odd/even transit depths.",
            "secondary_eclipse_risk": "Risk score for binary-like secondary eclipse.",
            "centroid_shift_risk": "Risk score for off-target source, when centroid exists.",
            "diagnostic_embedding": "Dense vector consumed by the meta-reasoning layer.",
        },
        "pipeline_prediction_files": {
            "oof": "pipeline_2/agents/agent_9_transit_diagnostic/results/oof_predictions.csv",
            "full": "pipeline_2/agents/agent_9_transit_diagnostic/results/full_model_predictions.csv",
        },
        "non_goals": [
            "Do not use final disposition labels as runtime inputs.",
            "Do not replace catalog expert agents.",
            "Do not claim ExoMiner-level raw transit validation without real light-curve arrays.",
        ],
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


def discover_light_curve_files(light_curve_dir: Path) -> pd.DataFrame:
    patterns = ["*.npy", "*.npz", "*.csv", "*.parquet"]
    rows = []
    for pattern in patterns:
        for path in light_curve_dir.glob(pattern):
            rows.append({"file": str(path), "suffix": path.suffix, "bytes": path.stat().st_size})
    return pd.DataFrame(rows)


def transit_profile(phase: np.ndarray, depth: float, width: float, shape_power: float) -> np.ndarray:
    return depth * np.exp(-0.5 * np.abs(phase / width) ** shape_power)


def synthetic_light_curve_views(n_samples: int, n_bins: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(RANDOM_STATE)
    global_phase = np.linspace(-0.5, 0.5, n_bins)
    local_bins = 61
    local_phase = np.linspace(-0.08, 0.08, local_bins)
    global_flux = np.zeros((n_samples, n_bins), dtype="float32")
    local_flux = np.zeros((n_samples, local_bins), dtype="float32")
    secondary_flux = np.zeros((n_samples, local_bins), dtype="float32")
    diagnostic_scalars = np.zeros((n_samples, 4), dtype="float32")
    y = np.zeros(n_samples, dtype="int32")

    for i in range(n_samples):
        is_planet = i < n_samples // 2
        y[i] = int(is_planet)
        depth = rng.uniform(0.006, 0.045) if is_planet else rng.uniform(0.035, 0.14)
        width = rng.uniform(0.018, 0.055) if is_planet else rng.uniform(0.035, 0.095)
        global_noise = rng.normal(0, 0.004, size=n_bins)
        local_noise = rng.normal(0, 0.003, size=local_bins)
        secondary_noise = rng.normal(0, 0.0035, size=local_bins)

        if is_planet:
            global_dip = transit_profile(global_phase, depth, width, 8.0)
            local_dip = transit_profile(local_phase, depth, width, 8.0)
            secondary_depth = depth * rng.uniform(0.0, 0.04)
            odd_even_delta = rng.uniform(0.0, 0.05)
            centroid_shift = rng.uniform(0.0, 0.06)
            v_shape_score = rng.uniform(0.0, 0.20)
        else:
            global_dip = depth * np.maximum(0, 1 - np.abs(global_phase) / width)
            local_dip = depth * np.maximum(0, 1 - np.abs(local_phase) / width)
            secondary_depth = depth * rng.uniform(0.15, 0.45)
            secondary_center = rng.choice([-0.25, 0.25])
            global_dip += transit_profile(global_phase - secondary_center, secondary_depth, width * 0.6, 2.0)
            odd_even_delta = rng.uniform(0.18, 0.80)
            centroid_shift = rng.uniform(0.15, 1.00)
            v_shape_score = rng.uniform(0.45, 1.00)

        global_flux[i] = 1.0 - global_dip + global_noise
        local_flux[i] = 1.0 - local_dip + local_noise
        secondary_flux[i] = 1.0 - transit_profile(local_phase, secondary_depth, width * 0.65, 2.0) + secondary_noise
        diagnostic_scalars[i] = [
            odd_even_delta,
            secondary_depth / max(depth, 1e-6),
            centroid_shift,
            v_shape_score,
        ]

    order = rng.permutation(n_samples)
    return (
        {
            "global_flux": global_flux[order],
            "local_flux": local_flux[order],
            "secondary_flux": secondary_flux[order],
            "diagnostic_scalars": diagnostic_scalars[order],
        },
        y[order],
    )


def build_synthetic_cnn(n_bins: int, local_bins: int, n_scalars: int):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    def conv_branch(name: str, bins: int, filters: int):
        inputs = tf.keras.Input(shape=(bins, 1), name=name)
        x = tf.keras.layers.Conv1D(filters, 5, padding="same", activation="relu")(inputs)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Conv1D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.MaxPooling1D(2)(x)
        x = tf.keras.layers.Conv1D(filters * 2, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.GlobalAveragePooling1D()(x)
        return inputs, x

    global_input, global_x = conv_branch("global_flux", n_bins, 32)
    local_input, local_x = conv_branch("local_flux", local_bins, 32)
    secondary_input, secondary_x = conv_branch("secondary_flux", local_bins, 16)
    scalar_input = tf.keras.Input(shape=(n_scalars,), name="diagnostic_scalars")
    scalar_x = tf.keras.layers.Dense(16, activation="relu")(scalar_input)

    x = tf.keras.layers.Concatenate(name="diagnostic_fusion")([global_x, local_x, secondary_x, scalar_x])
    residual = tf.keras.layers.Dense(96, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.15)(residual)
    x = tf.keras.layers.Dense(96, activation="relu")(x)
    x = tf.keras.layers.Add()([x, residual])
    x = tf.keras.layers.Dense(48, activation="relu", name="diagnostic_embedding")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="planet_like_score")(x)
    model = tf.keras.Model(
        inputs=[global_input, local_input, secondary_input, scalar_input],
        outputs=outputs,
        name="agent_9_transit_diagnostic_multiview_cnn",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(name="auc")],
    )
    return model


def model_inputs(views: dict[str, np.ndarray], indices: np.ndarray) -> dict[str, np.ndarray]:
    inputs: dict[str, np.ndarray] = {}
    for name, values in views.items():
        selected = values[indices]
        inputs[name] = selected[..., None] if name.endswith("_flux") else selected
    return inputs


def run_simulation(n_samples: int, n_bins: int, epochs: int) -> pd.DataFrame:
    views, y = synthetic_light_curve_views(n_samples, n_bins)
    indices = np.arange(len(y))
    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=0.25,
        stratify=y[train_val_idx],
        random_state=RANDOM_STATE,
    )
    model = build_synthetic_cnn(n_bins, views["local_flux"].shape[1], views["diagnostic_scalars"].shape[1])
    start = time.time()
    history = model.fit(
        model_inputs(views, train_idx),
        y[train_idx],
        validation_data=(model_inputs(views, val_idx), y[val_idx]),
        epochs=epochs,
        batch_size=64,
        verbose=0,
    )
    val_scores = model.predict(model_inputs(views, val_idx), verbose=0).reshape(-1)
    scores = model.predict(model_inputs(views, test_idx), verbose=0).reshape(-1)

    pr_precision, pr_recall, thresholds = precision_recall_curve(y[val_idx], val_scores)
    f1_values = 2 * pr_precision * pr_recall / np.maximum(pr_precision + pr_recall, 1e-12)
    best_threshold = float(thresholds[int(np.nanargmax(f1_values[:-1]))]) if len(thresholds) else 0.5

    rows = []
    for strategy, threshold in {"default_0_5": 0.5, "best_f1_validation": best_threshold}.items():
        y_pred = (scores >= threshold).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y[test_idx],
            y_pred,
            average="binary",
            zero_division=0,
        )
        tn, fp, fn, tp = confusion_matrix(y[test_idx], y_pred).ravel()
        rows.append(
            {
                "experiment": "synthetic_multiview_transit_diagnostic_cnn",
                "strategy": strategy,
                "threshold": threshold,
                "n_samples": n_samples,
                "global_bins": n_bins,
                "local_bins": views["local_flux"].shape[1],
                "epochs_ran": len(history.history["loss"]),
                "train_eval_seconds": round(time.time() - start, 3),
                "accuracy": accuracy_score(y[test_idx], y_pred),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "roc_auc": roc_auc_score(y[test_idx], scores),
                "avg_precision": average_precision_score(y[test_idx], scores),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )
    return pd.DataFrame(rows)


def write_summary(
    output_path: Path,
    contract: dict[str, object],
    discovered_files: pd.DataFrame,
    synthetic_metrics: pd.DataFrame | None,
) -> None:
    has_real_data = not discovered_files.empty
    lines = [
        "# Case 08 Transit Diagnostic Agent Summary",
        "",
        "Agent 9 is modeled as a runtime light-curve expert, not as a replacement for the catalog-agent system.",
        "",
        f"Raw light-curve files detected: `{has_real_data}`",
        "",
        "## Literature-Inspired Design",
        "",
        markdown_table(pd.DataFrame(contract["literature_basis"])),
        "",
        "## Required Inputs",
        "",
        markdown_table(pd.DataFrame([{"field": key, "description": value} for key, value in contract["required_inputs"].items()])),
        "",
        "## Agent Outputs",
        "",
        markdown_table(pd.DataFrame([{"field": key, "description": value} for key, value in contract["outputs"].items()])),
        "",
        "## Real Data Discovery",
        "",
        markdown_table(discovered_files.head(20)),
        "",
    ]
    if synthetic_metrics is not None:
        lines.extend(["## Synthetic CNN Proof of Concept", "", markdown_table(synthetic_metrics), ""])
    lines.extend(
        [
            "## Scientific Framing",
            "",
            "Use this agent for transit morphology evidence only when raw or phase-folded flux arrays exist.",
            "Without real light curves, CNN results should be described as a prototype, not as validation evidence.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--light-curve-dir", default="raw_data/light_curves")
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--bins", type=int, default=201)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()

    repo_root = find_repo_root()
    results_dir = repo_root / "case_studies" / "case_08_transit_diagnostic_agent" / "results"
    agent_dir = repo_root / "agents" / AGENT_NAME
    agent_results_dir = agent_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    agent_results_dir.mkdir(parents=True, exist_ok=True)

    light_curve_dir = repo_root / args.light_curve_dir
    discovered_files = discover_light_curve_files(light_curve_dir) if light_curve_dir.is_dir() else pd.DataFrame()
    contract = diagnostic_contract()

    synthetic_metrics = run_simulation(args.samples, args.bins, args.epochs) if args.simulate else None

    contract_path = results_dir / f"{AGENT_NAME}_contract.json"
    legacy_contract_path = results_dir / "transit_diagnostic_agent_contract.json"
    agent_contract_path = agent_dir / f"{AGENT_NAME}_contract.json"
    discovery_path = results_dir / "light_curve_file_discovery.csv"
    summary_path = results_dir / "transit_diagnostic_summary.md"
    metrics_path = results_dir / "synthetic_cnn_metrics.csv"

    contract_path.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    legacy_contract_path.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    agent_contract_path.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    discovered_files.to_csv(discovery_path, index=False)
    if synthetic_metrics is not None:
        synthetic_metrics.to_csv(metrics_path, index=False)
    write_summary(summary_path, contract, discovered_files, synthetic_metrics)

    print(f"Saved contract: {contract_path}")
    print(f"Saved agent contract: {agent_contract_path}")
    print(f"Saved discovery: {discovery_path}")
    if synthetic_metrics is not None:
        print(f"Saved synthetic metrics: {metrics_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
