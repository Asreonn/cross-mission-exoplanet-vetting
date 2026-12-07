"""
train_agent9_cnn.py — Agent 9 synthetic CNN training.

Builds a feature matrix from phase3_final.csv by generating synthetic
light-curve views for every row, trains a small 1D-CNN with 5-fold OOF
cross-validation, and saves OOF + full-model predictions plus the final
Keras model.
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Seeds — must be set before importing TF so TF op seeds are captured.
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

import tensorflow as tf  # noqa: E402

tf.keras.utils.set_random_seed(SEED)

# Enable memory growth so we don't OOM-allocate the whole GPU up front.
for _gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(_gpu, True)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = str(Path(__file__).resolve().parents[2])
SYNTH_MODULE_DIR = os.path.join(REPO_ROOT, "agents", "agent_9_transit_diagnostic")
DATA_PATH = os.path.join(REPO_ROOT, "processed_data", "phase3_final.csv")
RESULTS_DIR = os.path.join(SYNTH_MODULE_DIR, "results")
MODELS_DIR = os.path.join(SYNTH_MODULE_DIR, "models")

sys.path.insert(0, SYNTH_MODULE_DIR)
from lightcurve_synth import generate_views  # noqa: E402

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
INPUT_DIM = 323  # 201 global + 61 local + 61 secondary
N_FOLDS = 5
BATCH_SIZE = 64
MAX_EPOCHS = 30
PATIENCE = 5
CLASS_WEIGHT = {0: 1.64, 1: 1.0}
NOISE_SCALE_VALID = 0.003  # rows with valid transit params
NOISE_SCALE_FALLBACK = 0.01  # rows with missing/zero params
FALLBACK_PARAMS = {"depth": 0.001, "duration": 1.0, "period": 1.0}


# ---------------------------------------------------------------------------
# Step 1 — Build synthetic dataset
# ---------------------------------------------------------------------------
def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """
    Generate a (N, 323) float32 feature matrix from the catalog DataFrame.
    Each row: concat(global_flux[201], local_flux[61], secondary_flux[61]).
    """
    rng = np.random.default_rng(SEED)
    n = len(df)
    X = np.empty((n, INPUT_DIM), dtype=np.float32)

    for i, (_, row) in enumerate(df.iterrows()):
        depth = row["depth"]
        duration = row["duration"]
        period = row["period"]
        impact = row["impact_parameter"]
        ecc = row["eccentricity"]

        # Determine if params are valid
        valid = (
            pd.notna(depth)
            and depth > 0
            and pd.notna(duration)
            and duration > 0
            and pd.notna(period)
            and period > 0
        )

        if valid:
            views = generate_views(
                depth=float(depth),
                duration_hours=float(duration),
                period_days=float(period),
                impact_parameter=float(impact) if pd.notna(impact) else 0.0,
                eccentricity=float(ecc) if pd.notna(ecc) else 0.0,
                noise_scale=NOISE_SCALE_VALID,
                rng=rng,
            )
        else:
            views = generate_views(
                depth=FALLBACK_PARAMS["depth"],
                duration_hours=FALLBACK_PARAMS["duration"],
                period_days=FALLBACK_PARAMS["period"],
                impact_parameter=0.0,
                eccentricity=0.0,
                noise_scale=NOISE_SCALE_FALLBACK,
                rng=rng,
            )

        X[i] = np.concatenate(
            [views["global_flux"], views["local_flux"], views["secondary_flux"]]
        )

        if (i + 1) % 1000 == 0:
            print(f"  generated {i + 1}/{n} rows", flush=True)

    return X


# ---------------------------------------------------------------------------
# Step 2 — CNN architecture
# ---------------------------------------------------------------------------
def build_model(input_dim: int = INPUT_DIM) -> tf.keras.Model:
    inp = tf.keras.Input(shape=(input_dim, 1))
    x = tf.keras.layers.Conv1D(16, kernel_size=7, padding="same", activation="relu")(
        inp
    )
    x = tf.keras.layers.MaxPooling1D(pool_size=4)(x)
    x = tf.keras.layers.Conv1D(32, kernel_size=5, padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inp, out)


def compile_model(model: tf.keras.Model) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )


# ---------------------------------------------------------------------------
# Step 3 — OOF training
# ---------------------------------------------------------------------------
def run_oof(
    X: np.ndarray,
    y: np.ndarray,
    host_ids: np.ndarray,
) -> tuple[np.ndarray, list[dict]]:
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof_probs = np.zeros(len(y), dtype=np.float32)
    fold_histories = []

    X_3d = X.reshape(-1, INPUT_DIM, 1)

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        print(f"\n--- Fold {fold}/{N_FOLDS} ---", flush=True)

        X_tr, X_val = X_3d[train_idx], X_3d[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        model = build_model()
        compile_model(model)

        es = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE,
            restore_best_weights=True,
        )

        hist = model.fit(
            X_tr,
            y_tr,
            validation_data=(X_val, y_val),
            epochs=MAX_EPOCHS,
            batch_size=BATCH_SIZE,
            class_weight=CLASS_WEIGHT,
            callbacks=[es],
            verbose=1,
        )

        oof_probs[val_idx] = model.predict(
            X_val, batch_size=BATCH_SIZE, verbose=0
        ).ravel()

        fold_histories.append(
            {
                "fold": fold,
                "epochs_ran": len(hist.history["loss"]),
                "best_val_loss": float(min(hist.history["val_loss"])),
                "best_val_acc": float(max(hist.history["val_accuracy"])),
            }
        )
        print(
            f"  Fold {fold}: epochs={fold_histories[-1]['epochs_ran']}, "
            f"val_loss={fold_histories[-1]['best_val_loss']:.4f}, "
            f"val_acc={fold_histories[-1]['best_val_acc']:.4f}",
            flush=True,
        )

        tf.keras.backend.clear_session()

    return oof_probs, fold_histories


# ---------------------------------------------------------------------------
# Step 4 — Full model
# ---------------------------------------------------------------------------
def train_full_model(X: np.ndarray, y: np.ndarray) -> tf.keras.Model:
    print("\n--- Training full model on all data ---", flush=True)
    X_3d = X.reshape(-1, INPUT_DIM, 1)

    # 10 % held-out split just for early stopping reference (not used for OOF).
    from sklearn.model_selection import train_test_split

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_3d, y, test_size=0.10, random_state=SEED, stratify=y
    )

    model = build_model()
    compile_model(model)

    es = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE,
        restore_best_weights=True,
    )

    model.fit(
        X_tr,
        y_tr,
        validation_data=(X_val, y_val),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=CLASS_WEIGHT,
        callbacks=[es],
        verbose=1,
    )
    return model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("=== Agent 9 CNN Training ===", flush=True)
    print(f"TensorFlow {tf.__version__}", flush=True)
    gpus = tf.config.list_physical_devices("GPU")
    print(f"GPUs detected: {[g.name for g in gpus]}", flush=True)

    # ------------------------------------------------------------------
    # Load catalog
    # ------------------------------------------------------------------
    print("\nLoading catalog ...", flush=True)
    df = pd.read_csv(DATA_PATH)
    print(f"  Rows: {len(df)}, Columns: {len(df.columns)}", flush=True)
    print(f"  Target distribution: {df['target'].value_counts().to_dict()}", flush=True)

    y = df["target"].values.astype(np.int32)
    host_ids = df["host_star_id"].values

    # ------------------------------------------------------------------
    # Build features
    # ------------------------------------------------------------------
    print("\nGenerating synthetic light-curve views ...", flush=True)
    X = build_feature_matrix(df)
    print(f"  Feature matrix shape: {X.shape}", flush=True)

    # ------------------------------------------------------------------
    # OOF cross-validation
    # ------------------------------------------------------------------
    oof_probs, fold_histories = run_oof(X, y, host_ids)

    # ------------------------------------------------------------------
    # OOF metrics
    # ------------------------------------------------------------------
    from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

    oof_preds = (oof_probs >= 0.5).astype(int)
    oof_auc = roc_auc_score(y, oof_probs)
    oof_acc = accuracy_score(y, oof_preds)
    oof_f1 = f1_score(y, oof_preds)

    print(f"\nOOF ROC-AUC : {oof_auc:.4f}", flush=True)
    print(f"OOF Accuracy: {oof_acc:.4f}", flush=True)
    print(f"OOF F1      : {oof_f1:.4f}", flush=True)

    # ------------------------------------------------------------------
    # Full model + predictions
    # ------------------------------------------------------------------
    full_model = train_full_model(X, y)
    full_probs = full_model.predict(
        X.reshape(-1, INPUT_DIM, 1), batch_size=BATCH_SIZE, verbose=0
    ).ravel()

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    row_indices = np.arange(len(df))

    # OOF predictions
    oof_df = pd.DataFrame(
        {
            "row_index": row_indices,
            "host_star_id": host_ids,
            "target": y,
            "agent_9_transit_diagnostic_oof_probability": oof_probs,
        }
    )
    oof_path = os.path.join(RESULTS_DIR, "oof_predictions.csv")
    oof_df.to_csv(oof_path, index=False)
    print(f"\nSaved OOF predictions: {oof_path}", flush=True)

    # Full model predictions
    full_df = pd.DataFrame(
        {
            "row_index": row_indices,
            "host_star_id": host_ids,
            "target": y,
            "agent_9_transit_diagnostic_full_probability": full_probs,
        }
    )
    full_path = os.path.join(RESULTS_DIR, "full_model_predictions.csv")
    full_df.to_csv(full_path, index=False)
    print(f"Saved full model predictions: {full_path}", flush=True)

    # Keras model
    model_path = os.path.join(MODELS_DIR, "agent_9_transit_diagnostic_cnn.keras")
    full_model.save(model_path)
    print(f"Saved Keras model: {model_path}", flush=True)

    # Training metrics JSON
    metrics = {
        "oof_roc_auc": oof_auc,
        "oof_accuracy": oof_acc,
        "oof_f1": oof_f1,
        "n_samples": int(len(df)),
        "n_folds": N_FOLDS,
        "input_dim": INPUT_DIM,
        "class_weight": CLASS_WEIGHT,
        "seed": SEED,
        "fold_histories": fold_histories,
    }
    metrics_path = os.path.join(RESULTS_DIR, "training_metrics.json")
    with open(metrics_path, "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"Saved training metrics: {metrics_path}", flush=True)

    # ------------------------------------------------------------------
    # Verification printout
    # ------------------------------------------------------------------
    print("\n=== Verification ===", flush=True)
    print(f"OOF ROC-AUC: {oof_auc:.4f}", flush=True)
    print("\nOOF predictions sample (first 5 rows):", flush=True)
    print(oof_df.head().to_string(index=False), flush=True)
    print("\nFull model predictions sample (first 5 rows):", flush=True)
    print(full_df.head().to_string(index=False), flush=True)
    print(f"\nModel file exists: {os.path.exists(model_path)}", flush=True)

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
