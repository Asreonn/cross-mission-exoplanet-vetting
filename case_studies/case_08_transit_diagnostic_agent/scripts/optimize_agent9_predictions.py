#!/usr/bin/env python3.12
"""Calibrate Agent 9 light-curve predictions and export them for Pipeline 2."""

from __future__ import annotations

import json
from pathlib import Path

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
from sklearn.model_selection import GroupKFold, StratifiedKFold


RANDOM_STATE = 42
AGENT = "agent_9_transit_diagnostic"
OOF_COLUMN = f"{AGENT}_oof_probability"
FULL_COLUMN = f"{AGENT}_full_probability"
VIEW_DIR = Path("raw_data/light_curves/agent9/views")
DIAGNOSTIC_FEATURE_COLUMNS = [
    "agent_9_lc_odd_even_delta",
    "agent_9_lc_secondary_depth_ratio",
    "agent_9_lc_primary_depth",
    "agent_9_lc_transit_points_log",
    "agent_9_lc_duration_phase",
    "agent_9_lc_global_depth",
    "agent_9_lc_global_center_depth",
    "agent_9_lc_global_snr_proxy",
    "agent_9_lc_local_depth",
    "agent_9_lc_local_center_depth",
    "agent_9_lc_local_snr_proxy",
    "agent_9_lc_local_half_depth_width",
    "agent_9_lc_local_asymmetry",
    "agent_9_lc_local_edge_contrast",
    "agent_9_lc_secondary_depth",
    "agent_9_lc_secondary_center_depth",
    "agent_9_lc_secondary_snr_proxy",
    "agent_9_lc_secondary_to_primary",
    "agent_9_lc_secondary_to_global",
    "agent_9_lc_local_global_depth_agreement",
    "agent_9_lc_per_transit_consistency_proxy",
    "agent_9_lc_v_shape_proxy",
    "agent_9_lc_morphology_quality_score",
    "agent_8_lc_false_positive_risk",
    "agent_5_lc_contamination_proxy",
    "agent_7_lc_signal_quality_score",
    "agent_2_lc_photometry_shape_score",
    "agent_9_lc_kepler_evidence",
    "agent_9_lc_k2_evidence",
    "agent_9_lc_tess_evidence",
    "agent_9_lc_mission_rank_score",
]


def find_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pipeline_2").is_dir() and (parent / "processed_data").is_dir():
            return parent
    raise RuntimeError("Repository root could not be located.")


def percentile_rank(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(method="average", pct=True).to_numpy(dtype=float)


def finite_median(values: np.ndarray, default: float = 0.0) -> float:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return default
    value = float(np.nanmedian(finite))
    return value if np.isfinite(value) else default


def vector_depth_features(flux: np.ndarray) -> dict[str, float]:
    values = np.asarray(flux, dtype="float32")
    median = finite_median(values, 1.0)
    min_value = float(np.nanmin(values)) if np.isfinite(values).any() else median
    center_value = float(values[len(values) // 2]) if len(values) else median
    signal = median - values
    depth = max(0.0, median - min_value)
    center_depth = max(0.0, median - center_value)
    mad = finite_median(np.abs(values - median), 0.0)
    half_depth_width = float(np.mean(signal >= 0.5 * depth)) if depth > 0 else 0.0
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


def quality_score(value: float, scale: float) -> float:
    return float(1.0 - np.exp(-max(value, 0.0) / max(scale, 1e-6)))


def diagnostic_features_from_npz(path: Path) -> dict[str, float]:
    data = np.load(path, allow_pickle=False)
    base = data["diagnostic_scalars"].astype("float32")
    odd_even_delta = float(base[0]) if len(base) > 0 else np.nan
    secondary_depth_ratio = float(base[1]) if len(base) > 1 else np.nan
    primary_depth = float(base[2]) if len(base) > 2 else np.nan
    transit_points = float(base[3]) if len(base) > 3 else np.nan
    period_days = float(data["period_days"])
    duration_hours = float(data["duration_hours"])
    duration_phase = (duration_hours / 24.0) / max(period_days, 1e-6)

    global_f = vector_depth_features(data["global_flux"])
    local_f = vector_depth_features(data["local_flux"])
    secondary_f = vector_depth_features(data["secondary_flux"])
    secondary_to_primary = secondary_f["center_depth"] / max(local_f["center_depth"], 1e-6)
    secondary_to_global = secondary_f["depth"] / max(global_f["depth"], 1e-6)
    depth_agreement = 1.0 - abs(local_f["center_depth"] - global_f["center_depth"]) / max(
        local_f["center_depth"], global_f["center_depth"], 1e-6
    )
    per_transit_consistency = 1.0 / (1.0 + max(odd_even_delta, 0.0))
    v_shape_proxy = local_f["edge_contrast"] / max(local_f["center_depth"], 1e-6)
    secondary_risk = quality_score(secondary_to_primary, 0.35)
    odd_even_risk = quality_score(max(odd_even_delta - 0.25, 0.0), 1.0)
    asymmetry_risk = quality_score(local_f["asymmetry"], 1.5)
    v_shape_risk = quality_score(v_shape_proxy, 1.0)
    false_positive_risk = float(np.clip(np.mean([secondary_risk, odd_even_risk, asymmetry_risk, v_shape_risk]), 0, 1))
    signal_quality = float(
        np.clip(
            np.mean(
                [
                    quality_score(local_f["snr_proxy"], 8.0),
                    quality_score(global_f["snr_proxy"], 8.0),
                    per_transit_consistency,
                    max(depth_agreement, 0.0),
                ]
            ),
            0,
            1,
        )
    )
    morphology_quality = float(np.clip((signal_quality + (1.0 - false_positive_risk)) / 2.0, 0, 1))
    contamination_proxy = float(
        np.clip(np.mean([secondary_risk, asymmetry_risk, quality_score(secondary_f["snr_proxy"], 8.0)]), 0, 1)
    )
    photometry_shape = float(
        np.clip(np.mean([quality_score(local_f["center_depth"], 0.002), max(depth_agreement, 0.0), signal_quality]), 0, 1)
    )

    return {
        "agent_9_lc_odd_even_delta": odd_even_delta,
        "agent_9_lc_secondary_depth_ratio": secondary_depth_ratio,
        "agent_9_lc_primary_depth": primary_depth,
        "agent_9_lc_transit_points_log": float(np.log1p(max(transit_points, 0.0))),
        "agent_9_lc_duration_phase": float(duration_phase),
        "agent_9_lc_global_depth": global_f["depth"],
        "agent_9_lc_global_center_depth": global_f["center_depth"],
        "agent_9_lc_global_snr_proxy": global_f["snr_proxy"],
        "agent_9_lc_local_depth": local_f["depth"],
        "agent_9_lc_local_center_depth": local_f["center_depth"],
        "agent_9_lc_local_snr_proxy": local_f["snr_proxy"],
        "agent_9_lc_local_half_depth_width": local_f["half_depth_width"],
        "agent_9_lc_local_asymmetry": local_f["asymmetry"],
        "agent_9_lc_local_edge_contrast": local_f["edge_contrast"],
        "agent_9_lc_secondary_depth": secondary_f["depth"],
        "agent_9_lc_secondary_center_depth": secondary_f["center_depth"],
        "agent_9_lc_secondary_snr_proxy": secondary_f["snr_proxy"],
        "agent_9_lc_secondary_to_primary": secondary_to_primary,
        "agent_9_lc_secondary_to_global": secondary_to_global,
        "agent_9_lc_local_global_depth_agreement": depth_agreement,
        "agent_9_lc_per_transit_consistency_proxy": per_transit_consistency,
        "agent_9_lc_v_shape_proxy": v_shape_proxy,
        "agent_9_lc_morphology_quality_score": morphology_quality,
        "agent_8_lc_false_positive_risk": false_positive_risk,
        "agent_5_lc_contamination_proxy": contamination_proxy,
        "agent_7_lc_signal_quality_score": signal_quality,
        "agent_2_lc_photometry_shape_score": photometry_shape,
    }


def build_diagnostic_feature_frame(repo_root: Path, meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in meta.iterrows():
        path = Path(str(row.get("path", "")))
        if not path.is_absolute():
            path = repo_root / path
        payload = {"row_index": int(row["row_index"])}
        if path.exists():
            payload.update(diagnostic_features_from_npz(path))
        rows.append(payload)
    return pd.DataFrame(rows)


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def logit(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def split_folds(y: np.ndarray, groups: np.ndarray, folds: int = 5):
    if len(np.unique(groups)) >= folds:
        splits = list(GroupKFold(folds).split(np.zeros(len(y)), y, groups))
        if all(len(np.unique(y[val])) == 2 for _, val in splits):
            return splits, "GroupKFold"
    return list(StratifiedKFold(folds, shuffle=True, random_state=RANDOM_STATE).split(np.zeros(len(y)), y)), "StratifiedKFold"


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[int(np.nanargmax(f1[:-1]))])


def evaluate(y_true: np.ndarray, scores: np.ndarray, threshold: float, strategy: str) -> dict[str, float | int | str]:
    pred = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        pred,
        average="binary",
        zero_division=0,
    )
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "strategy": strategy,
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "avg_precision": float(average_precision_score(y_true, scores)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def fold_rank_scores(raw: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, str]:
    splits, split_name = split_folds(y, groups)
    out = np.zeros_like(raw, dtype=float)
    for _, val_idx in splits:
        out[val_idx] = percentile_rank(raw[val_idx])
    return out, split_name


def fold_logit_z_scores(raw: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, str]:
    splits, split_name = split_folds(y, groups)
    out = np.zeros_like(raw, dtype=float)
    transformed = logit(raw)
    for _, val_idx in splits:
        fold_values = transformed[val_idx]
        scale = float(np.std(fold_values))
        if not np.isfinite(scale) or scale < 1e-6:
            scale = 1.0
        out[val_idx] = sigmoid((fold_values - float(np.mean(fold_values))) / scale)
    return out, split_name


def mission_rank_scores(frame: pd.DataFrame, score_column: str) -> np.ndarray:
    return (
        frame.groupby("source_mission", group_keys=False)[score_column]
        .rank(method="average", pct=True)
        .to_numpy(dtype=float)
    )


def add_mission_evidence(frame: pd.DataFrame, score_column: str) -> pd.DataFrame:
    out = frame.copy()
    score = pd.to_numeric(out[score_column], errors="coerce")
    mission = out["source_mission"].astype(str)
    out["agent_9_lc_kepler_evidence"] = np.where(mission == "Kepler", score, 0.0)
    out["agent_9_lc_k2_evidence"] = np.where(mission == "K2", score, 0.0)
    out["agent_9_lc_tess_evidence"] = np.where(mission == "TESS", score, 0.0)
    out["agent_9_lc_mission_rank_score"] = mission_rank_scores(out.assign(_score=score), "_score")
    return out


def main() -> None:
    repo_root = find_repo_root()
    results_dir = repo_root / "case_studies" / "case_08_transit_diagnostic_agent" / "results"
    pipeline_dir = repo_root / "pipeline_2" / "agents" / AGENT / "results"
    pipeline_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(results_dir / "agent9_training_dataset_index.csv", dtype={"host_star_id": str})
    oof = pd.read_csv(results_dir / "agent9_oof_predictions.csv", dtype={"host_star_id": str})
    full = pd.read_csv(results_dir / "agent9_full_model_predictions.csv", dtype={"host_star_id": str})
    diagnostic_features = build_diagnostic_feature_frame(repo_root, meta)
    base = pd.read_csv(
        repo_root / "processed_data" / "phase3_final.csv",
        dtype={"host_star_id": str},
        usecols=["host_star_id", "source_mission", "target"],
    ).reset_index(names="row_index")

    frame = meta[["row_index", "host_star_id", "source_mission", "target"]].merge(
        oof[["row_index", OOF_COLUMN]],
        on="row_index",
        how="inner",
        validate="one_to_one",
    )
    frame = frame.sort_values("row_index").reset_index(drop=True)
    raw = frame[OOF_COLUMN].to_numpy(dtype=float)
    y = frame["target"].to_numpy(dtype=int)
    groups = frame["host_star_id"].astype(str).to_numpy()

    fold_rank, split_name = fold_rank_scores(raw, y, groups)
    fold_logit_z, _ = fold_logit_z_scores(raw, y, groups)
    variants = {
        "raw": raw,
        "global_rank": percentile_rank(raw),
        "mission_rank": mission_rank_scores(frame.assign(raw=raw), "raw"),
        "fold_rank": fold_rank,
        "fold_logit_z": fold_logit_z,
        "raw_fold_rank_blend": 0.5 * raw + 0.5 * fold_rank,
    }

    metric_rows = []
    for strategy, scores in variants.items():
        metric_rows.append(evaluate(y, scores, 0.5, f"{strategy}_default_0_5"))
        threshold = best_f1_threshold(y, scores)
        metric_rows.append(evaluate(y, scores, threshold, f"{strategy}_best_f1"))
    metrics = pd.DataFrame(metric_rows)
    metrics_path = results_dir / "agent9_calibration_metrics.csv"
    metrics.to_csv(metrics_path, index=False)

    best = metrics[metrics["strategy"].str.endswith("_best_f1")].sort_values(
        ["roc_auc", "avg_precision", "f1"],
        ascending=[False, False, False],
    ).iloc[0]
    selected_strategy = str(best["strategy"]).removesuffix("_best_f1")
    selected_scores = variants[selected_strategy]

    full_frame = full[["row_index", "host_star_id", "source_mission", "target", FULL_COLUMN]].copy()
    full_raw = full_frame[FULL_COLUMN].to_numpy(dtype=float)
    if selected_strategy == "mission_rank":
        full_scores = mission_rank_scores(full_frame.assign(raw=full_raw), "raw")
    elif selected_strategy in {"global_rank", "fold_rank", "fold_logit_z"}:
        full_scores = percentile_rank(full_raw)
    elif selected_strategy == "raw_fold_rank_blend":
        full_scores = 0.5 * full_raw + 0.5 * percentile_rank(full_raw)
    else:
        full_scores = full_raw

    optimized_oof = frame.copy()
    optimized_oof[f"{AGENT}_raw_oof_probability"] = raw
    optimized_oof[f"{AGENT}_calibrated_strategy"] = selected_strategy
    optimized_oof[OOF_COLUMN] = selected_scores
    optimized_oof["agent_9_selected_threshold"] = float(best["threshold"])
    optimized_oof = optimized_oof.merge(diagnostic_features, on="row_index", how="left", validate="one_to_one")
    optimized_oof = add_mission_evidence(optimized_oof, OOF_COLUMN)

    optimized_full = full_frame.copy()
    optimized_full[f"{AGENT}_raw_full_probability"] = full_raw
    optimized_full[f"{AGENT}_calibrated_strategy"] = selected_strategy
    optimized_full[FULL_COLUMN] = full_scores
    optimized_full["agent_9_selected_threshold"] = float(best["threshold"])
    optimized_full = optimized_full.merge(diagnostic_features, on="row_index", how="left", validate="one_to_one")
    optimized_full = add_mission_evidence(optimized_full, FULL_COLUMN)

    pred = (optimized_oof[OOF_COLUMN].to_numpy(dtype=float) >= float(best["threshold"])).astype(int)
    hard_errors = optimized_oof[pred != optimized_oof["target"].to_numpy(dtype=int)].copy()
    hard_errors["agent_9_error_confidence"] = np.where(
        hard_errors["target"].to_numpy(dtype=int) == 1,
        1.0 - hard_errors[OOF_COLUMN].to_numpy(dtype=float),
        hard_errors[OOF_COLUMN].to_numpy(dtype=float),
    )
    hard_errors = hard_errors.sort_values("agent_9_error_confidence", ascending=False)
    hard_errors_path = results_dir / "agent9_hard_negative_examples.csv"
    hard_errors.to_csv(hard_errors_path, index=False)

    export_oof = base.merge(
        optimized_oof[
            [
                "row_index",
                OOF_COLUMN,
                f"{AGENT}_raw_oof_probability",
                "agent_9_selected_threshold",
                *DIAGNOSTIC_FEATURE_COLUMNS,
            ]
        ],
        on="row_index",
        how="left",
        validate="one_to_one",
    )
    export_oof[f"{AGENT}_has_light_curve"] = export_oof[OOF_COLUMN].notna().astype(int)
    export_oof[f"{AGENT}_calibrated_strategy"] = selected_strategy

    export_full = base.merge(
        optimized_full[
            [
                "row_index",
                FULL_COLUMN,
                f"{AGENT}_raw_full_probability",
                "agent_9_selected_threshold",
                *DIAGNOSTIC_FEATURE_COLUMNS,
            ]
        ],
        on="row_index",
        how="left",
        validate="one_to_one",
    )
    export_full[f"{AGENT}_has_light_curve"] = export_full[FULL_COLUMN].notna().astype(int)
    export_full[f"{AGENT}_calibrated_strategy"] = selected_strategy

    optimized_oof.to_csv(results_dir / "agent9_oof_predictions_optimized.csv", index=False)
    optimized_full.to_csv(results_dir / "agent9_full_model_predictions_optimized.csv", index=False)
    export_oof.to_csv(pipeline_dir / "oof_predictions.csv", index=False)
    export_full.to_csv(pipeline_dir / "full_model_predictions.csv", index=False)

    payload = {
        "selected_strategy": selected_strategy,
        "selected_threshold": float(best["threshold"]),
        "split_strategy": split_name,
        "selected_metrics": best.to_dict(),
        "metrics_path": str(metrics_path),
        "diagnostic_feature_columns": DIAGNOSTIC_FEATURE_COLUMNS,
        "hard_negative_examples_path": str(hard_errors_path),
        "hard_negative_examples": int(len(hard_errors)),
        "pipeline_oof_export": str(pipeline_dir / "oof_predictions.csv"),
        "pipeline_full_export": str(pipeline_dir / "full_model_predictions.csv"),
        "note": (
            "OOF fold-rank/logit strategies align validation-fold score scales without labels. "
            "Full predictions use the closest deployable global or mission rank transform."
        ),
    }
    config_path = results_dir / "agent9_calibration_config.json"
    config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(metrics.sort_values(["roc_auc", "avg_precision", "f1"], ascending=False).head(10).to_string(index=False))
    print(f"Selected Agent 9 calibration: {selected_strategy} threshold={float(best['threshold']):.6f}")
    print(f"Saved calibration config: {config_path}")


if __name__ == "__main__":
    main()
