#!/usr/bin/env python3.12
"""Train Agent 9 from downloaded light-curve view NPZ files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight


RANDOM_STATE = 42
FLUX_KEYS = ("global_flux", "local_flux", "secondary_flux")


def finite_median(values: np.ndarray, default: float = 0.0) -> float:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return default
    value = float(np.nanmedian(finite))
    return value if np.isfinite(value) else default


def vector_depth_features(flux: np.ndarray) -> dict[str, float]:
    """Extract cheap morphology features from a binned phase-folded view."""
    values = np.asarray(flux, dtype="float32")
    median = finite_median(values, 1.0)
    min_value = float(np.nanmin(values)) if np.isfinite(values).any() else median
    center_value = float(values[len(values) // 2]) if len(values) else median
    signal = median - values
    depth = max(0.0, median - min_value)
    center_depth = max(0.0, median - center_value)
    mad = finite_median(np.abs(values - median), 0.0)
    if depth > 0:
        half_depth_width = float(np.mean(signal >= 0.5 * depth))
    else:
        half_depth_width = 0.0
    edge_count = max(1, len(values) // 8)
    edge_level = finite_median(np.concatenate([values[:edge_count], values[-edge_count:]]), median)
    edge_contrast = max(0.0, edge_level - center_value)
    left = finite_median(values[: len(values) // 2], median)
    right = finite_median(values[len(values) // 2 + 1 :], median)
    asymmetry = abs(left - right) / max(depth, 1e-6)
    return {
        "depth": depth,
        "center_depth": center_depth,
        "snr_proxy": center_depth / max(mad, 1e-6),
        "half_depth_width": half_depth_width,
        "edge_contrast": edge_contrast,
        "asymmetry": asymmetry,
    }


def enhanced_diagnostic_scalars(data: np.lib.npyio.NpzFile) -> np.ndarray:
    """Augment saved light-curve diagnostics without regenerating all NPZ files."""
    base = data["diagnostic_scalars"].astype("float32")
    period_days = float(data["period_days"])
    duration_hours = float(data["duration_hours"])
    duration_phase = (duration_hours / 24.0) / max(period_days, 1e-6)

    global_features = vector_depth_features(data["global_flux"])
    local_features = vector_depth_features(data["local_flux"])
    secondary_features = vector_depth_features(data["secondary_flux"])
    secondary_to_primary = secondary_features["center_depth"] / max(local_features["center_depth"], 1e-6)
    secondary_to_global = secondary_features["depth"] / max(global_features["depth"], 1e-6)

    extra = np.array(
        [
            np.log1p(max(period_days, 0.0)),
            np.log1p(max(duration_hours, 0.0)),
            duration_phase,
            global_features["depth"],
            global_features["center_depth"],
            global_features["snr_proxy"],
            local_features["depth"],
            local_features["center_depth"],
            local_features["snr_proxy"],
            local_features["half_depth_width"],
            local_features["edge_contrast"],
            local_features["asymmetry"],
            secondary_features["depth"],
            secondary_features["center_depth"],
            secondary_features["snr_proxy"],
            secondary_to_primary,
            secondary_to_global,
        ],
        dtype="float32",
    )
    return np.concatenate([base, extra]).astype("float32")


def find_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "processed_data").is_dir() and (parent / "pipeline_2").is_dir():
            return parent
    raise RuntimeError("Repository root could not be located.")


def norm_id(value: object) -> str:
    text = str(value).strip()
    return text[:-2] if text.endswith(".0") else text


def load_views(view_dir: Path) -> tuple[dict[str, np.ndarray], pd.DataFrame, pd.DataFrame]:
    files = sorted(view_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No Agent 9 NPZ view files found in {view_dir}")
    repo_root = find_repo_root()
    expected = pd.read_csv(
        repo_root / "processed_data" / "phase3_final.csv",
        dtype={"host_star_id": str},
        usecols=["host_star_id", "source_mission", "target"],
    ).reset_index(names="row_index")
    expected["host_star_id"] = expected["host_star_id"].map(norm_id)
    expected["target"] = expected["target"].astype(int)
    expected_lookup = expected.set_index("row_index")[["host_star_id", "source_mission", "target"]].to_dict("index")

    arrays = {"global_flux": [], "local_flux": [], "secondary_flux": [], "diagnostic_scalars": []}
    rows = []
    discarded_rows = []
    for path in files:
        data = np.load(path, allow_pickle=False)
        row_index = int(data["row_index"])
        host_star_id = norm_id(data["host_star_id"])
        source_mission = str(data["source_mission"])
        target = int(data["target"])
        expected_row = expected_lookup.get(row_index)
        if expected_row is None:
            discarded_rows.append(
                {
                    "row_index": row_index,
                    "host_star_id": host_star_id,
                    "source_mission": source_mission,
                    "target": target,
                    "path": str(path),
                    "discard_reason": "row_index_not_in_phase3",
                }
            )
            continue
        if (
            host_star_id != expected_row["host_star_id"]
            or source_mission != expected_row["source_mission"]
        ):
            discarded_rows.append(
                {
                    "row_index": row_index,
                    "host_star_id": host_star_id,
                    "source_mission": source_mission,
                    "target": target,
                    "expected_host_star_id": expected_row["host_star_id"],
                    "expected_source_mission": expected_row["source_mission"],
                    "expected_target": int(expected_row["target"]),
                    "path": str(path),
                    "discard_reason": "metadata_mismatch",
                }
            )
            continue
        expected_target = int(expected_row["target"])
        for key in FLUX_KEYS:
            arrays[key].append(data[key].astype("float32"))
        arrays["diagnostic_scalars"].append(enhanced_diagnostic_scalars(data))
        rows.append(
            {
                "row_index": row_index,
                "host_star_id": host_star_id,
                "source_mission": source_mission,
                "target": expected_target,
                "npz_target": target,
                "target_corrected": int(target != expected_target),
                "path": str(path),
            }
        )
    raw_meta = pd.DataFrame(rows)
    if raw_meta.empty:
        raise FileNotFoundError(f"No valid Agent 9 NPZ view files found in {view_dir}")
    duplicate_mask = raw_meta.duplicated("row_index", keep="first")
    if duplicate_mask.any():
        discarded_rows.extend(
            {
                **row.to_dict(),
                "discard_reason": "duplicate_row_index_after_validation",
            }
            for _, row in raw_meta.loc[duplicate_mask].iterrows()
        )
        keep_positions = np.flatnonzero(~duplicate_mask.to_numpy())
        raw_meta = raw_meta.iloc[keep_positions].copy()
        arrays = {key: [values[pos] for pos in keep_positions] for key, values in arrays.items()}
    raw_meta = raw_meta.reset_index(drop=True)
    order = raw_meta.sort_values("row_index").index.to_numpy()
    meta = raw_meta.iloc[order].reset_index(drop=True)
    stacked = {key: np.stack(value)[order] for key, value in arrays.items()}
    return stacked, meta, pd.DataFrame(discarded_rows)


def transform_flux_views(views: dict[str, np.ndarray], mode: str) -> dict[str, np.ndarray]:
    """Convert normalized flux arrays into easier-to-learn transit signals."""
    out = {key: value.astype("float32", copy=True) for key, value in views.items()}
    if mode == "raw":
        return out
    if mode not in {"centered", "signal"}:
        raise ValueError(f"Unknown view transform: {mode}")

    for key in FLUX_KEYS:
        values = out[key]
        baseline = np.nanmedian(values, axis=1, keepdims=True).astype("float32")
        if mode == "signal":
            transformed = baseline - values
        else:
            transformed = values - baseline
        scale = np.nanpercentile(np.abs(transformed), 95, axis=1, keepdims=True).astype("float32")
        scale = np.where(np.isfinite(scale) & (scale > 1e-6), scale, 1.0)
        out[key] = np.clip(transformed / scale, -6.0, 6.0).astype("float32")
    scalars = out["diagnostic_scalars"]
    scalar_scale = np.nanpercentile(np.abs(scalars), 95, axis=0, keepdims=True).astype("float32")
    scalar_scale = np.where(np.isfinite(scalar_scale) & (scalar_scale > 1e-6), scalar_scale, 1.0)
    out["diagnostic_scalars"] = np.clip(scalars / scalar_scale, -10.0, 10.0).astype("float32")
    return out


def model_inputs(views: dict[str, np.ndarray], indices: np.ndarray) -> dict[str, np.ndarray]:
    out = {}
    for key, value in views.items():
        selected = value[indices]
        out[key] = selected[..., None] if key.endswith("_flux") else selected
    return out


def parse_seed_list(value: str) -> list[int]:
    seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not seeds:
        raise ValueError("--repeat-seeds must contain at least one integer seed.")
    return seeds


def build_model(views: dict[str, np.ndarray], architecture: str, seed: int, gpu_memory_limit_mb: int):
    import tensorflow as tf

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            if gpu_memory_limit_mb > 0:
                tf.config.set_logical_device_configuration(
                    gpu,
                    [tf.config.LogicalDeviceConfiguration(memory_limit=gpu_memory_limit_mb)],
                )
            else:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            # The first TensorFlow model initializes the device; later repeat models reuse it.
            pass

    def simple_branch(name: str, bins: int, filters: int):
        inputs = tf.keras.Input(shape=(bins, 1), name=name)
        x = tf.keras.layers.Conv1D(filters, 5, padding="same", activation="relu")(inputs)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Conv1D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.MaxPooling1D(2)(x)
        x = tf.keras.layers.Conv1D(filters * 2, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.GlobalAveragePooling1D()(x)
        return inputs, x

    def residual_block(x, filters: int, kernel_size: int, dilation_rate: int = 1):
        shortcut = x
        if x.shape[-1] != filters:
            shortcut = tf.keras.layers.Conv1D(filters, 1, padding="same")(shortcut)
        x = tf.keras.layers.Conv1D(filters, kernel_size, padding="same", dilation_rate=dilation_rate)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.SpatialDropout1D(0.08)(x)
        x = tf.keras.layers.Conv1D(filters, kernel_size, padding="same", dilation_rate=dilation_rate)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Add()([shortcut, x])
        return tf.keras.layers.Activation("relu")(x)

    def residual_branch(name: str, bins: int, filters: int, wide: bool = False):
        inputs = tf.keras.Input(shape=(bins, 1), name=name)
        x3 = tf.keras.layers.Conv1D(filters, 3, padding="same", activation="relu")(inputs)
        x5 = tf.keras.layers.Conv1D(filters, 5, padding="same", activation="relu")(inputs)
        x9 = tf.keras.layers.Conv1D(filters, 9, padding="same", activation="relu")(inputs)
        x = tf.keras.layers.Concatenate()([x3, x5, x9])
        x = tf.keras.layers.BatchNormalization()(x)
        x = residual_block(x, filters * 3, 5)
        x = tf.keras.layers.MaxPooling1D(2)(x)
        x = residual_block(x, filters * 4, 3, dilation_rate=1)
        x = residual_block(x, filters * 4, 3, dilation_rate=2)
        if wide:
            x = residual_block(x, filters * 5, 3, dilation_rate=4)
            x = tf.keras.layers.SpatialDropout1D(0.12)(x)
        avg = tf.keras.layers.GlobalAveragePooling1D()(x)
        mx = tf.keras.layers.GlobalMaxPooling1D()(x)
        return inputs, tf.keras.layers.Concatenate()([avg, mx])

    scalar_units = 24
    dense_units = (160, 64)
    dropout = (0.3, 0.15)
    if architecture == "baseline":
        branch = simple_branch
        global_input, global_x = branch("global_flux", views["global_flux"].shape[1], 32)
        local_input, local_x = branch("local_flux", views["local_flux"].shape[1], 32)
        secondary_input, secondary_x = branch("secondary_flux", views["secondary_flux"].shape[1], 16)
    elif architecture == "residual_multiview":
        branch = residual_branch
        global_input, global_x = branch("global_flux", views["global_flux"].shape[1], 24)
        local_input, local_x = branch("local_flux", views["local_flux"].shape[1], 32)
        secondary_input, secondary_x = branch("secondary_flux", views["secondary_flux"].shape[1], 16)
    elif architecture == "wide_residual_multiview":
        branch = residual_branch
        global_input, global_x = branch("global_flux", views["global_flux"].shape[1], 32, wide=True)
        local_input, local_x = branch("local_flux", views["local_flux"].shape[1], 48, wide=True)
        secondary_input, secondary_x = branch("secondary_flux", views["secondary_flux"].shape[1], 24, wide=True)
        scalar_units = 48
        dense_units = (256, 96)
        dropout = (0.35, 0.2)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    scalar_input = tf.keras.Input(shape=(views["diagnostic_scalars"].shape[1],), name="diagnostic_scalars")
    scalar_x = tf.keras.layers.BatchNormalization()(scalar_input)
    scalar_x = tf.keras.layers.Dense(scalar_units, activation="relu")(scalar_x)
    scalar_x = tf.keras.layers.Dropout(0.1)(scalar_x)

    x = tf.keras.layers.Concatenate()([global_x, local_x, secondary_x, scalar_x])
    x = tf.keras.layers.Dense(dense_units[0], activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(dropout[0])(x)
    x = tf.keras.layers.Dense(dense_units[1], activation="relu", name="diagnostic_embedding")(x)
    x = tf.keras.layers.Dropout(dropout[1])(x)
    output = tf.keras.layers.Dense(1, activation="sigmoid", name="agent_9_score")(x)
    model = tf.keras.Model([global_input, local_input, secondary_input, scalar_input], output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0007),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(name="auc"), tf.keras.metrics.AUC(name="pr_auc", curve="PR")],
    )
    return model


def make_dataset(
    views: dict[str, np.ndarray],
    indices: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    training: bool,
    augment: bool,
    cache_dataset: bool,
    seed: int,
):
    import tensorflow as tf

    features = model_inputs(views, indices)
    labels = y[indices].astype("float32")
    ds = tf.data.Dataset.from_tensor_slices((features, labels))
    if cache_dataset:
        ds = ds.cache()
    if training:
        ds = ds.shuffle(min(len(indices), 8192), seed=seed, reshuffle_each_iteration=True)

    if training and augment:
        def add_noise(batch_features, batch_label):
            updated = dict(batch_features)
            for key in FLUX_KEYS:
                x = updated[key]
                noise = tf.random.normal(tf.shape(x), mean=0.0, stddev=0.025, dtype=x.dtype)
                scale = tf.random.uniform((tf.shape(x)[0], 1, 1), 0.9, 1.1, dtype=x.dtype)
                updated[key] = tf.clip_by_value((x + noise) * scale, -6.0, 6.0)
            return updated, batch_label

        ds = ds.batch(batch_size).map(add_noise, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.batch(batch_size)
    return ds.prefetch(tf.data.AUTOTUNE)


def splits(y: np.ndarray, groups: np.ndarray, folds: int):
    if len(np.unique(groups)) >= folds:
        split = list(GroupKFold(folds).split(np.zeros(len(y)), y, groups))
        if all(len(np.unique(y[val])) == 2 for _, val in split):
            return split, "GroupKFold"
    return list(StratifiedKFold(folds, shuffle=True, random_state=RANDOM_STATE).split(np.zeros(len(y)), y)), "StratifiedKFold"


def train_oof(
    views: dict[str, np.ndarray],
    meta: pd.DataFrame,
    folds: int,
    epochs: int,
    batch_size: int,
    architecture: str,
    augment: bool,
    repeat_seeds: list[int],
    cache_dataset: bool,
    gpu_memory_limit_mb: int,
):
    y = meta["target"].to_numpy(dtype=int)
    groups = meta["host_star_id"].astype(str).to_numpy()
    min_class = int(np.bincount(y).min())
    if min_class < 2:
        raise ValueError("Agent 9 OOF training needs at least 2 downloaded examples from each class.")
    split_rows, split_name = splits(y, groups, min(folds, min_class))
    oof = np.zeros(len(y), dtype=float)
    fold_metrics = []
    repeat_metrics = []
    for fold_idx, (train_idx, val_idx) in enumerate(split_rows, start=1):
        class_weights = dict(
            enumerate(
                compute_class_weight(
                    class_weight="balanced",
                    classes=np.array([0, 1]),
                    y=y[train_idx],
                )
            )
        )
        fold_scores = []
        for seed in repeat_seeds:
            model = build_model(views, architecture, seed, gpu_memory_limit_mb)
            callbacks = [
                __import__("tensorflow").keras.callbacks.EarlyStopping(
                    monitor="val_auc",
                    mode="max",
                    patience=12,
                    restore_best_weights=True,
                ),
                __import__("tensorflow").keras.callbacks.ReduceLROnPlateau(
                    monitor="val_auc",
                    mode="max",
                    factor=0.5,
                    patience=5,
                    min_lr=1e-5,
                )
            ]
            model.fit(
                make_dataset(
                    views,
                    train_idx,
                    y,
                    batch_size,
                    training=True,
                    augment=augment,
                    cache_dataset=cache_dataset,
                    seed=seed,
                ),
                validation_data=(model_inputs(views, val_idx), y[val_idx]),
                epochs=epochs,
                verbose=0,
                callbacks=callbacks,
                class_weight=class_weights,
            )
            scores = model.predict(model_inputs(views, val_idx), verbose=0).reshape(-1)
            fold_scores.append(scores)
            repeat_metrics.append(
                {
                    "fold": fold_idx,
                    "seed": seed,
                    "roc_auc": float(roc_auc_score(y[val_idx], scores)),
                    "avg_precision": float(average_precision_score(y[val_idx], scores)),
                }
            )
            print(
                f"Agent 9 fold {fold_idx}/{len(split_rows)} seed={seed} "
                f"AUC={repeat_metrics[-1]['roc_auc']:.4f}"
            )
        scores = np.mean(fold_scores, axis=0)
        oof[val_idx] = scores
        pred = (scores >= 0.5).astype(int)
        fold_metrics.append(
            {
                "fold": fold_idx,
                "repeat_count": len(repeat_seeds),
                "roc_auc": float(roc_auc_score(y[val_idx], scores)),
                "avg_precision": float(average_precision_score(y[val_idx], scores)),
                "accuracy": float(accuracy_score(y[val_idx], pred)),
                "precision": float(precision_score(y[val_idx], pred, zero_division=0)),
                "recall": float(recall_score(y[val_idx], pred, zero_division=0)),
                "f1": float(f1_score(y[val_idx], pred, zero_division=0)),
            }
        )
        print(f"Agent 9 fold {fold_idx}/{len(split_rows)} ensemble AUC={fold_metrics[-1]['roc_auc']:.4f}")
    return oof, fold_metrics, repeat_metrics, split_name


def threshold_report(y: np.ndarray, scores: np.ndarray) -> tuple[dict[str, float], pd.DataFrame]:
    rows = []
    best = None
    for idx in range(1, 1000):
        threshold = idx / 1000
        pred = (scores >= threshold).astype(int)
        row = {
            "threshold": threshold,
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "predicted_positive": int(pred.sum()),
        }
        rows.append(row)
        if best is None or row["f1"] > best["f1"]:
            best = row
    assert best is not None
    return {key: float(value) if key != "predicted_positive" else int(value) for key, value in best.items()}, pd.DataFrame(rows)


def mission_metrics(meta: pd.DataFrame, scores: np.ndarray) -> dict[str, dict[str, float]]:
    out = {}
    for mission, idx in meta.groupby("source_mission").groups.items():
        indices = np.array(list(idx), dtype=int)
        y = meta.iloc[indices]["target"].to_numpy(dtype=int)
        s = scores[indices]
        if len(np.unique(y)) < 2:
            continue
        pred = (s >= 0.5).astype(int)
        out[str(mission)] = {
            "n": int(len(indices)),
            "roc_auc": float(roc_auc_score(y, s)),
            "avg_precision": float(average_precision_score(y, s)),
            "accuracy_at_0_5": float(accuracy_score(y, pred)),
            "f1_at_0_5": float(f1_score(y, pred, zero_division=0)),
        }
    return out


def train_full_models(
    views: dict[str, np.ndarray],
    y: np.ndarray,
    epochs: int,
    batch_size: int,
    architecture: str,
    augment: bool,
    repeat_seeds: list[int],
    cache_dataset: bool,
    results_dir: Path,
    save_model: bool,
    gpu_memory_limit_mb: int,
) -> np.ndarray:
    full_scores = []
    final_class_weights = dict(enumerate(compute_class_weight(class_weight="balanced", classes=np.array([0, 1]), y=y)))
    all_indices = np.arange(len(y))
    for seed in repeat_seeds:
        model = build_model(views, architecture, seed, gpu_memory_limit_mb)
        model.fit(
            make_dataset(
                views,
                all_indices,
                y,
                batch_size,
                training=True,
                augment=augment,
                cache_dataset=cache_dataset,
                seed=seed,
            ),
            epochs=epochs,
            verbose=0,
            class_weight=final_class_weights,
        )
        full_scores.append(model.predict(model_inputs(views, all_indices), verbose=0).reshape(-1))
        if save_model:
            if len(repeat_seeds) == 1:
                model_path = results_dir / "agent9_light_curve_model.keras"
            else:
                model_path = results_dir / f"agent9_light_curve_model_seed_{seed}.keras"
            model.save(model_path)
    return np.mean(full_scores, axis=0)


def full_size_predictions(
    repo_root: Path,
    meta: pd.DataFrame,
    score_column: str,
    scores: np.ndarray,
) -> pd.DataFrame:
    base = pd.read_csv(
        repo_root / "processed_data" / "phase3_final.csv",
        dtype={"host_star_id": str},
        usecols=["host_star_id", "source_mission", "target"],
    ).reset_index(names="row_index")
    output = base[["row_index", "host_star_id", "source_mission", "target"]].copy()
    score_df = pd.DataFrame({"row_index": meta["row_index"].to_numpy(dtype=int), score_column: scores})
    score_df = score_df.groupby("row_index", as_index=False)[score_column].mean()
    output = output.merge(score_df, on="row_index", how="left", validate="one_to_one")
    output["agent_9_transit_diagnostic_has_light_curve"] = output[score_column].notna().astype(int)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--view-dir", default="raw_data/light_curves/agent9/views")
    parser.add_argument("--results-dir", default="case_studies/case_08_transit_diagnostic_agent/results")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--architecture",
        choices=["baseline", "residual_multiview", "wide_residual_multiview"],
        default="residual_multiview",
    )
    parser.add_argument("--view-transform", choices=["raw", "centered", "signal"], default="signal")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--repeat-seeds", default=str(RANDOM_STATE), help="Comma-separated seeds for slower OOF/full ensembling.")
    parser.add_argument("--cache-dataset", action="store_true", help="Cache TensorFlow datasets in RAM. Keep disabled on memory-constrained machines.")
    parser.add_argument("--gpu-memory-limit-mb", type=int, default=0, help="Limit TensorFlow GPU allocation; 0 means allow growth.")
    parser.add_argument("--final-epochs", type=int, default=0, help="Epochs for final full-data models; 0 reuses --epochs.")
    parser.add_argument("--allow-high-resource", action="store_true", help="Allow wide multi-seed cached runs that can exhaust laptop RAM/VRAM.")
    parser.add_argument("--export-pipeline", action="store_true")
    parser.add_argument(
        "--allow-missing-export",
        action="store_true",
        help="Export full-size Pipeline 2 prediction files with NaN Agent 9 evidence for rows without views.",
    )
    parser.add_argument("--save-model", action="store_true")
    args = parser.parse_args()

    repo_root = find_repo_root()
    repeat_seeds = parse_seed_list(args.repeat_seeds)
    if not args.allow_high_resource:
        high_seed_count = len(repeat_seeds) > 2
        wide_multi_seed = args.architecture == "wide_residual_multiview" and len(repeat_seeds) > 1
        cached_multi_seed = args.cache_dataset and len(repeat_seeds) > 1
        unlimited_gpu = args.gpu_memory_limit_mb <= 0 and (high_seed_count or args.architecture == "wide_residual_multiview")
        if high_seed_count or wide_multi_seed or cached_multi_seed or unlimited_gpu:
            raise SystemExit(
                "Refusing high-resource Agent 9 run on default safety settings. "
                "Use residual_multiview, at most two seeds, CACHE_DATASET=0, and GPU_MEMORY_LIMIT_MB=4096. "
                "Pass --allow-high-resource only on a workstation."
            )
    views, meta, discarded_views = load_views(repo_root / args.view_dir)
    views = transform_flux_views(views, args.view_transform)
    if meta["target"].nunique() < 2:
        raise ValueError("Agent 9 training needs both positive and negative downloaded examples.")

    results_dir = repo_root / args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    total_base = pd.read_csv(
        repo_root / "processed_data" / "phase3_final.csv",
        dtype={"host_star_id": str},
        usecols=["host_star_id", "source_mission", "target"],
    ).reset_index(names="row_index")
    meta.to_csv(results_dir / "agent9_training_dataset_index.csv", index=False)
    discarded_views.to_csv(results_dir / "agent9_discarded_view_artifacts.csv", index=False)
    missing_training_rows = total_base[~total_base["row_index"].isin(meta["row_index"])]
    missing_training_rows.to_csv(results_dir / "agent9_missing_training_rows.csv", index=False)

    oof, fold_metrics, repeat_metrics, split_name = train_oof(
        views,
        meta,
        args.folds,
        args.epochs,
        args.batch_size,
        args.architecture,
        args.augment,
        repeat_seeds,
        args.cache_dataset,
        args.gpu_memory_limit_mb,
    )
    y = meta["target"].to_numpy(dtype=int)
    final_epochs = args.final_epochs if args.final_epochs > 0 else args.epochs
    full_scores = train_full_models(
        views,
        y,
        final_epochs,
        args.batch_size,
        args.architecture,
        args.augment,
        repeat_seeds,
        args.cache_dataset,
        results_dir,
        args.save_model,
        args.gpu_memory_limit_mb,
    )

    oof_df = meta[["row_index", "host_star_id", "source_mission", "target"]].copy()
    oof_df["agent_9_transit_diagnostic_oof_probability"] = oof
    full_df = meta[["row_index", "host_star_id", "source_mission", "target"]].copy()
    full_df["agent_9_transit_diagnostic_full_probability"] = full_scores
    oof_path = results_dir / "agent9_oof_predictions.csv"
    full_path = results_dir / "agent9_full_model_predictions.csv"
    oof_df.to_csv(oof_path, index=False)
    full_df.to_csv(full_path, index=False)

    best_threshold, threshold_df = threshold_report(meta["target"].to_numpy(dtype=int), oof)
    threshold_path = results_dir / "agent9_threshold_sweep.csv"
    threshold_df.to_csv(threshold_path, index=False)

    payload = {
        "architecture": args.architecture,
        "view_transform": args.view_transform,
        "augmentation_enabled": bool(args.augment),
        "cache_dataset": bool(args.cache_dataset),
        "gpu_memory_limit_mb": int(args.gpu_memory_limit_mb),
        "final_epochs": int(final_epochs),
        "repeat_seeds": repeat_seeds,
        "repeat_count": len(repeat_seeds),
        "n_downloaded": len(meta),
        "downloaded_unique_rows": int(meta["row_index"].nunique()),
        "total_phase3_rows": int(len(total_base)),
        "missing_training_rows": int(len(missing_training_rows)),
        "missing_training_rows_path": str(results_dir / "agent9_missing_training_rows.csv"),
        "training_dataset_index_path": str(results_dir / "agent9_training_dataset_index.csv"),
        "discarded_view_artifacts": int(len(discarded_views)),
        "discarded_view_artifacts_path": str(results_dir / "agent9_discarded_view_artifacts.csv"),
        "split_strategy": split_name,
        "fold_metrics": fold_metrics,
        "repeat_metrics": repeat_metrics,
        "oof_roc_auc": float(roc_auc_score(meta["target"], oof)),
        "oof_avg_precision": float(average_precision_score(meta["target"], oof)),
        "oof_accuracy_at_0_5": float(accuracy_score(meta["target"], (oof >= 0.5).astype(int))),
        "oof_precision_at_0_5": float(precision_score(meta["target"], (oof >= 0.5).astype(int), zero_division=0)),
        "oof_recall_at_0_5": float(recall_score(meta["target"], (oof >= 0.5).astype(int), zero_division=0)),
        "oof_f1_at_0_5": float(f1_score(meta["target"], (oof >= 0.5).astype(int), zero_division=0)),
        "best_oof_threshold_by_f1": best_threshold,
        "threshold_sweep_path": str(threshold_path),
        "mission_oof_metrics": mission_metrics(meta, oof),
        "pipeline_exported": False,
    }

    if args.save_model:
        if len(repeat_seeds) == 1:
            payload["model_path"] = str(results_dir / "agent9_light_curve_model.keras")
        else:
            payload["model_paths"] = [
                str(results_dir / f"agent9_light_curve_model_seed_{seed}.keras")
                for seed in repeat_seeds
            ]

    if args.export_pipeline:
        total_rows = len(pd.read_csv(repo_root / "processed_data" / "phase3_final.csv", usecols=["target"]))
        out_dir = repo_root / "pipeline_2" / "agents" / "agent_9_transit_diagnostic" / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        if len(meta["row_index"].unique()) == total_rows:
            export_oof = oof_df
            export_full = full_df
        elif args.allow_missing_export:
            export_oof = full_size_predictions(
                repo_root,
                meta,
                "agent_9_transit_diagnostic_oof_probability",
                oof,
            )
            export_full = full_size_predictions(
                repo_root,
                meta,
                "agent_9_transit_diagnostic_full_probability",
                full_scores,
            )
            missing_rows = int(export_oof["agent_9_transit_diagnostic_oof_probability"].isna().sum())
            payload["pipeline_export_missing_rows"] = missing_rows
            payload["pipeline_export_note"] = (
                "Rows without CNN-ready light-curve views are exported with NaN Agent 9 evidence; "
                "Pipeline 2 fills missing numeric evidence with its configured missing-value sentinel."
            )
        else:
            payload["pipeline_export_warning"] = (
                f"Downloaded coverage {len(meta['row_index'].unique())}/{total_rows}; "
                "not exporting partial Agent 9 predictions to Pipeline 2. "
                "Use --allow-missing-export after documenting exclusions."
            )
            export_oof = None
            export_full = None
        if export_oof is not None and export_full is not None:
            export_oof.to_csv(out_dir / "oof_predictions.csv", index=False)
            export_full.to_csv(out_dir / "full_model_predictions.csv", index=False)
            payload["pipeline_exported"] = True
            payload["pipeline_export_dir"] = str(out_dir)

    metrics_path = results_dir / "agent9_training_metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved Agent 9 OOF: {oof_path}")
    print(f"Saved Agent 9 full predictions: {full_path}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
