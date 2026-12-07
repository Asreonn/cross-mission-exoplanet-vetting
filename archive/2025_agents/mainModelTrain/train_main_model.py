#!/usr/bin/env python3
"""Meta-model training pipeline for NASA exoplanet stacking.

Trains calibrated logistic and LightGBM stackers (plus their ensemble) on
specialist agent probabilities and a density plausibility flag. Produces
cross-validated diagnostics, calibrated models, and persisted artifacts for
deployment.
"""
from __future__ import annotations

import json
import pickle
import warnings
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Tuple

import lightgbm as lgb
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Set plotting style
sns.set_style("whitegrid")
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

try:  # Optional explainability support
    import shap  # type: ignore
except Exception:  # pragma: no cover
    shap = None

# ---------------------------------------------------------------------------
# CONFIGURATION (edit values below to change training behaviour)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[1]
STACKING_DATA_PATH = BASE_DIR / "mainModel" / "main_model_dataset.csv"
ARTIFACT_DIR = BASE_DIR / "mainModelTrain" / "artifacts"

N_FOLDS = 5
RANDOM_SEED = 42
CALIBRATION_METHOD = "sigmoid"  # options: "sigmoid", "isotonic"
COMPUTE_SHAP = False             # enable only if shap is installed
SHAP_MAX_SAMPLES = 5000
SUPPRESS_LGBM_SPLIT_WARNINGS = True

LOGISTIC_PARAMS: Dict[str, Any] = {
    "solver": "liblinear",
    "penalty": "l2",
    "C": 0.75,
    "class_weight": "balanced",
    "max_iter": 2000,
    "random_state": 0,
}

LIGHTGBM_PARAMS: Dict[str, Any] = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "max_depth": 3,
    "num_leaves": 8,
    "subsample": 0.9,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "min_child_samples": 25,
    "reg_alpha": 0.15,
    "reg_lambda": 0.25,
    "min_split_gain": 0.0,
    "objective": "binary",
    "class_weight": {0: 1.0, 1: 1.64},
    "n_jobs": -1,
    "verbosity": -1,
}

EARLY_STOPPING_ROUNDS = 50
MIN_CLASS_PROB = 1e-6
MAX_CLASS_PROB = 1 - 1e-6
FOLD_METRIC_KEYS = [
    "roc_auc",
    "pr_auc",
    "log_loss",
    "brier_score",
    "accuracy",
    "precision",
    "recall",
    "f1",
]

if SUPPRESS_LGBM_SPLIT_WARNINGS:
    class _FilteredLogger:
        def info(self, message: str) -> None:
            if "No further splits with positive gain" in message:
                return
            print(message, end="")

        def warning(self, message: str) -> None:
            if "No further splits with positive gain" in message:
                return
            print(message, end="")

    lgb.register_logger(_FilteredLogger())


# ---------------------------------------------------------------------------
# LOGGING UTILITIES
# ---------------------------------------------------------------------------

def log_step(message: str) -> None:
    timestamp = time.strftime('%H:%M:%S')
    print(f"[{timestamp}] {message}")

def format_duration(seconds: float) -> str:
    mins, secs = divmod(int(seconds), 60)
    hours, mins = divmod(mins, 60)
    parts = []
    if hours:
        parts.append(f"{hours}h")
    if mins or hours:
        parts.append(f"{mins}m")
    parts.append(f"{secs}s")
    return ' '.join(parts)


@dataclass
class CVResult:
    name: str
    models: List[Any]
    oof_predictions: np.ndarray
    fold_metrics: List[Dict[str, float]]
    aggregate_metrics: Dict[str, float]


# ---------------------------------------------------------------------------
# DATA LOADING & PREPARATION
# ---------------------------------------------------------------------------

def ensure_paths(base_dir: Path) -> Dict[str, Path]:
    models_dir = base_dir / "models"
    reports_dir = base_dir / "reports"
    diagnostics_dir = base_dir / "diagnostics"
    visualizations_dir = base_dir / "visualizations"
    plots_dir = visualizations_dir / "plots"
    tables_dir = visualizations_dir / "tables"
    for directory in (models_dir, reports_dir, diagnostics_dir, visualizations_dir, plots_dir, tables_dir):
        directory.mkdir(parents=True, exist_ok=True)
    return {
        "root": base_dir,
        "models": models_dir,
        "reports": reports_dir,
        "diagnostics": diagnostics_dir,
        "visualizations": visualizations_dir,
        "plots": plots_dir,
        "tables": tables_dir,
    }


def load_dataset(path: Path) -> Tuple[pd.DataFrame, pd.Series, pd.Series, List[str]]:
    if not path.exists():
        raise FileNotFoundError(f"Stacking dataset not found: {path}")

    df = pd.read_csv(path)
    required_cols = {"host_star_id", "target", "planet_density_plausible"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    probability_cols = sorted(col for col in df.columns if col.endswith("_probability"))
    if not probability_cols:
        raise ValueError("Dataset must contain agent probability columns ending with '_probability'.")

    feature_cols = probability_cols + ["planet_density_plausible"]
    features = df[feature_cols].copy()
    features["planet_density_plausible"] = features["planet_density_plausible"].fillna(-1).astype(np.float32)
    for col in probability_cols:
        features[col] = features[col].astype(np.float32)

    target = df["target"].astype(int)
    identifiers = df["host_star_id"].astype(str)
    return features, target, identifiers, feature_cols


# ---------------------------------------------------------------------------
# MODEL FACTORIES
# ---------------------------------------------------------------------------

def build_logistic_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(**LOGISTIC_PARAMS)),
        ]
    )


def build_lightgbm_classifier(monotone_constraints: Iterable[int]) -> LGBMClassifier:
    params = LIGHTGBM_PARAMS.copy()
    params["random_state"] = RANDOM_SEED
    params["monotone_constraints"] = list(monotone_constraints)
    return LGBMClassifier(**params)


# ---------------------------------------------------------------------------
# METRICS & VALIDATION UTILITIES
# ---------------------------------------------------------------------------

def evaluate_predictions(y_true: pd.Series, y_prob: np.ndarray) -> Dict[str, float]:
    clipped = np.clip(y_prob, MIN_CLASS_PROB, MAX_CLASS_PROB)
    y_pred = (clipped >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, clipped)),
        "pr_auc": float(average_precision_score(y_true, clipped)),
        "log_loss": float(log_loss(y_true, clipped)),
        "brier_score": float(brier_score_loss(y_true, clipped)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }


def run_cross_validation(
    name: str,
    model_factory: Callable[[], Any],
    X: pd.DataFrame,
    y: pd.Series,
) -> CVResult:
    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    oof = np.zeros(len(X), dtype=float)
    models: List[Any] = []
    fold_metrics: List[Dict[str, float]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(X, y), start=1):
        fold_start = time.time()
        log_step(f"[{name}] Fold {fold_idx}/{N_FOLDS} training...")

        model = model_factory()
        if isinstance(model, LGBMClassifier):
            fit_kwargs = {
                "eval_set": [(X.iloc[val_idx], y.iloc[val_idx])],
                "eval_metric": "auc",
                "callbacks": [
                    early_stopping(stopping_rounds=EARLY_STOPPING_ROUNDS, verbose=False),
                    log_evaluation(0),
                ],
            }
        else:
            fit_kwargs = {}

        model.fit(X.iloc[train_idx], y.iloc[train_idx], **fit_kwargs)
        proba = model.predict_proba(X.iloc[val_idx])[:, 1]
        oof[val_idx] = proba
        metrics = evaluate_predictions(y.iloc[val_idx], proba)
        metrics["fold"] = float(fold_idx)
        best_iter = getattr(model, "best_iteration_", None)
        if best_iter is not None:
            metrics["best_iteration"] = float(best_iter)

        duration = time.time() - fold_start
        log_step(
            f"[{name}] Fold {fold_idx}/{N_FOLDS} complete in {format_duration(duration)} | "
            f"ROC AUC: {metrics['roc_auc']:.4f}, PR AUC: {metrics['pr_auc']:.4f}"
        )

        fold_metrics.append(metrics)
        models.append(model)

    aggregate = evaluate_predictions(y, oof)
    log_step(
        f"[{name}] Cross-validation complete | ROC AUC: {aggregate['roc_auc']:.4f}, "
        f"PR AUC: {aggregate['pr_auc']:.4f}, Log Loss: {aggregate['log_loss']:.4f}"
    )
    return CVResult(name=name, models=models, oof_predictions=oof, fold_metrics=fold_metrics, aggregate_metrics=aggregate)


def aggregate_fold_metrics(fold_metrics: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}
    for key in FOLD_METRIC_KEYS:
        values = [metrics[key] for metrics in fold_metrics if key in metrics]
        if values:
            summary[key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=0)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
    return summary


def fit_calibrated_model(estimator_factory: Callable[[], Any], X: pd.DataFrame, y: pd.Series) -> CalibratedClassifierCV:
    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    calibrator = CalibratedClassifierCV(
        estimator=estimator_factory(),
        cv=splitter,
        method=CALIBRATION_METHOD,
    )
    calibrator.fit(X, y)
    return calibrator


# ---------------------------------------------------------------------------
# VISUALIZATION UTILITIES
# ---------------------------------------------------------------------------

def plot_roc_curves(
    y_true: pd.Series,
    predictions: Dict[str, np.ndarray],
    output_path: Path,
    title: str = "ROC Curves Comparison"
) -> None:
    """Plot ROC curves for multiple models with detailed statistics."""
    fig, ax = plt.subplots(figsize=(10, 8))

    colors = plt.cm.Set2(np.linspace(0, 1, len(predictions)))

    for (name, y_pred), color in zip(predictions.items(), colors):
        fpr, tpr, thresholds = roc_curve(y_true, y_pred)
        auc_score = roc_auc_score(y_true, y_pred)

        ax.plot(fpr, tpr, lw=2.5, alpha=0.8, color=color,
                label=f'{name} (AUC = {auc_score:.4f})')

    # Plot diagonal reference line
    ax.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.5, label='Random Classifier')

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='lower right', fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    log_step(f"Saved ROC curves to {output_path}")


def plot_precision_recall_curves(
    y_true: pd.Series,
    predictions: Dict[str, np.ndarray],
    output_path: Path,
    title: str = "Precision-Recall Curves Comparison"
) -> None:
    """Plot PR curves for multiple models with detailed statistics."""
    fig, ax = plt.subplots(figsize=(10, 8))

    colors = plt.cm.Set2(np.linspace(0, 1, len(predictions)))
    baseline = y_true.sum() / len(y_true)

    for (name, y_pred), color in zip(predictions.items(), colors):
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred)
        ap_score = average_precision_score(y_true, y_pred)

        ax.plot(recall, precision, lw=2.5, alpha=0.8, color=color,
                label=f'{name} (AP = {ap_score:.4f})')

    # Plot baseline
    ax.axhline(y=baseline, color='k', linestyle='--', lw=1.5, alpha=0.5,
               label=f'Baseline (No Skill = {baseline:.4f})')

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel('Recall', fontsize=12, fontweight='bold')
    ax.set_ylabel('Precision', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='best', fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    log_step(f"Saved PR curves to {output_path}")


def plot_confusion_matrices(
    y_true: pd.Series,
    predictions: Dict[str, np.ndarray],
    output_path: Path,
    title: str = "Confusion Matrices"
) -> None:
    """Plot confusion matrices for multiple models in a grid."""
    n_models = len(predictions)
    n_cols = min(3, n_models)
    n_rows = (n_models + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
    if n_models == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for idx, (name, y_pred) in enumerate(predictions.items()):
        y_pred_binary = (y_pred >= 0.5).astype(int)
        cm = confusion_matrix(y_true, y_pred_binary)

        # Normalize to percentages
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

        # Create annotations with both count and percentage
        annot = np.empty_like(cm, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot[i, j] = f'{cm[i, j]}\n({cm_norm[i, j]:.1f}%)'

        sns.heatmap(cm, annot=annot, fmt='', cmap='Blues', ax=axes[idx],
                    cbar_kws={'label': 'Count'}, square=True,
                    xticklabels=['Negative', 'Positive'],
                    yticklabels=['Negative', 'Positive'])

        axes[idx].set_ylabel('True Label', fontsize=11, fontweight='bold')
        axes[idx].set_xlabel('Predicted Label', fontsize=11, fontweight='bold')
        axes[idx].set_title(f'{name}\nAccuracy: {accuracy_score(y_true, y_pred_binary):.4f}',
                           fontsize=12, fontweight='bold', pad=10)

    # Hide empty subplots
    for idx in range(len(predictions), len(axes)):
        axes[idx].axis('off')

    plt.suptitle(title, fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    log_step(f"Saved confusion matrices to {output_path}")


def plot_calibration_curves(
    y_true: pd.Series,
    predictions: Dict[str, np.ndarray],
    output_path: Path,
    n_bins: int = 10,
    title: str = "Calibration Curves (Reliability Diagrams)"
) -> None:
    """Plot calibration curves to assess probability calibration quality."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    colors = plt.cm.Set2(np.linspace(0, 1, len(predictions)))

    # Calibration curve
    for (name, y_pred), color in zip(predictions.items(), colors):
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true, y_pred, n_bins=n_bins, strategy='uniform'
        )

        ax1.plot(mean_predicted_value, fraction_of_positives, 's-',
                lw=2.5, alpha=0.8, color=color, markersize=8, label=name)

    ax1.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.5, label='Perfect Calibration')
    ax1.set_xlabel('Mean Predicted Probability', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Fraction of Positives', fontsize=12, fontweight='bold')
    ax1.set_title('Calibration Curve', fontsize=13, fontweight='bold', pad=10)
    ax1.legend(loc='best', fontsize=10, framealpha=0.9)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_xlim([-0.02, 1.02])
    ax1.set_ylim([-0.02, 1.02])

    # Histogram of predicted probabilities
    for (name, y_pred), color in zip(predictions.items(), colors):
        ax2.hist(y_pred, bins=30, alpha=0.6, color=color, label=name, edgecolor='black', linewidth=0.5)

    ax2.set_xlabel('Predicted Probability', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax2.set_title('Distribution of Predicted Probabilities', fontsize=13, fontweight='bold', pad=10)
    ax2.legend(loc='best', fontsize=10, framealpha=0.9)
    ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

    plt.suptitle(title, fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    log_step(f"Saved calibration curves to {output_path}")


def plot_feature_importance(
    model: LGBMClassifier,
    feature_names: List[str],
    output_path: Path,
    top_n: int = 20,
    title: str = "Feature Importance (LightGBM)"
) -> None:
    """Plot feature importance from LightGBM model."""
    importance = model.feature_importances_
    indices = np.argsort(importance)[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(12, max(8, top_n * 0.4)))

    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(indices)))

    y_pos = np.arange(len(indices))
    ax.barh(y_pos, importance[indices], color=colors, edgecolor='black', linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([feature_names[i] for i in indices], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel('Importance Score', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.grid(True, alpha=0.3, linestyle='--', axis='x')

    # Add value labels
    for i, (idx, val) in enumerate(zip(indices, importance[indices])):
        ax.text(val + max(importance) * 0.01, i, f'{val:.1f}',
                va='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    log_step(f"Saved feature importance to {output_path}")


def plot_fold_metrics_comparison(
    cv_results: Dict[str, CVResult],
    output_path: Path,
    title: str = "Cross-Validation Metrics by Fold"
) -> None:
    """Plot metrics comparison across folds for multiple models."""
    metrics_to_plot = ['roc_auc', 'pr_auc', 'f1', 'accuracy']
    n_metrics = len(metrics_to_plot)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    colors = plt.cm.Set2(np.linspace(0, 1, len(cv_results)))

    for metric_idx, metric in enumerate(metrics_to_plot):
        ax = axes[metric_idx]

        for (model_name, cv_result), color in zip(cv_results.items(), colors):
            folds = [m['fold'] for m in cv_result.fold_metrics]
            values = [m[metric] for m in cv_result.fold_metrics]

            ax.plot(folds, values, 'o-', lw=2.5, markersize=8, alpha=0.8,
                   color=color, label=f'{model_name} (μ={np.mean(values):.4f})')

            # Add mean line
            ax.axhline(y=np.mean(values), color=color, linestyle='--',
                      lw=1.5, alpha=0.4)

        ax.set_xlabel('Fold', fontsize=11, fontweight='bold')
        ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=11, fontweight='bold')
        ax.set_title(f'{metric.replace("_", " ").upper()}', fontsize=12, fontweight='bold', pad=10)
        ax.legend(loc='best', fontsize=9, framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xticks(folds)

    plt.suptitle(title, fontsize=15, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    log_step(f"Saved fold metrics comparison to {output_path}")


def plot_model_agreement(
    predictions: Dict[str, np.ndarray],
    y_true: pd.Series,
    output_path: Path,
    title: str = "Model Agreement Analysis"
) -> None:
    """Visualize agreement between different models."""
    model_names = list(predictions.keys())
    n_models = len(model_names)

    # Calculate correlation matrix of predictions
    pred_df = pd.DataFrame(predictions)
    corr_matrix = pred_df.corr()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Correlation heatmap
    sns.heatmap(corr_matrix, annot=True, fmt='.4f', cmap='RdYlGn',
                center=0.5, vmin=0, vmax=1, square=True, ax=ax1,
                cbar_kws={'label': 'Correlation'}, linewidths=1)
    ax1.set_title('Prediction Correlation Matrix', fontsize=13, fontweight='bold', pad=10)

    # Scatter plot for pairwise comparison (if 2 or more models)
    if n_models >= 2:
        model1, model2 = model_names[0], model_names[1]

        # Color by correctness
        correct_mask = ((predictions[model1] >= 0.5) == y_true) & ((predictions[model2] >= 0.5) == y_true)

        ax2.scatter(predictions[model1][correct_mask], predictions[model2][correct_mask],
                   alpha=0.5, s=20, c='green', label='Both Correct', edgecolors='none')
        ax2.scatter(predictions[model1][~correct_mask], predictions[model2][~correct_mask],
                   alpha=0.5, s=20, c='red', label='At Least One Wrong', edgecolors='none')

        ax2.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.5, label='Perfect Agreement')
        ax2.set_xlabel(f'{model1} Prediction', fontsize=11, fontweight='bold')
        ax2.set_ylabel(f'{model2} Prediction', fontsize=11, fontweight='bold')
        ax2.set_title(f'{model1} vs {model2}', fontsize=13, fontweight='bold', pad=10)
        ax2.legend(loc='best', fontsize=9, framealpha=0.9)
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.set_xlim([-0.02, 1.02])
        ax2.set_ylim([-0.02, 1.02])

    plt.suptitle(title, fontsize=15, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    log_step(f"Saved model agreement analysis to {output_path}")


def plot_threshold_analysis(
    y_true: pd.Series,
    y_pred: np.ndarray,
    output_path: Path,
    model_name: str = "Model",
    n_thresholds: int = 100
) -> None:
    """Analyze model performance across different decision thresholds."""
    thresholds = np.linspace(0, 1, n_thresholds)

    precisions = []
    recalls = []
    f1_scores = []
    accuracies = []

    for thresh in thresholds:
        y_pred_binary = (y_pred >= thresh).astype(int)
        precisions.append(precision_score(y_true, y_pred_binary, zero_division=0))
        recalls.append(recall_score(y_true, y_pred_binary, zero_division=0))
        f1_scores.append(f1_score(y_true, y_pred_binary, zero_division=0))
        accuracies.append(accuracy_score(y_true, y_pred_binary))

    fig, ax = plt.subplots(figsize=(12, 7))

    ax.plot(thresholds, precisions, lw=2.5, label='Precision', color='blue', alpha=0.8)
    ax.plot(thresholds, recalls, lw=2.5, label='Recall', color='red', alpha=0.8)
    ax.plot(thresholds, f1_scores, lw=2.5, label='F1-Score', color='green', alpha=0.8)
    ax.plot(thresholds, accuracies, lw=2.5, label='Accuracy', color='purple', alpha=0.8)

    # Mark optimal F1 threshold
    optimal_idx = np.argmax(f1_scores)
    optimal_thresh = thresholds[optimal_idx]
    ax.axvline(x=optimal_thresh, color='black', linestyle='--', lw=2,
              label=f'Optimal Threshold = {optimal_thresh:.3f}')
    ax.axvline(x=0.5, color='gray', linestyle=':', lw=1.5, alpha=0.5,
              label='Default Threshold = 0.500')

    ax.set_xlabel('Decision Threshold', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title(f'{model_name} - Performance vs Threshold', fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='best', fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    log_step(f"Saved threshold analysis to {output_path}")


def create_metrics_table(
    metrics_dict: Dict[str, Dict[str, float]],
    output_path: Path,
    title: str = "Model Performance Metrics"
) -> None:
    """Create a beautiful metrics comparison table."""
    fig, ax = plt.subplots(figsize=(14, max(6, len(metrics_dict) * 0.8)))
    ax.axis('tight')
    ax.axis('off')

    # Prepare data
    metric_names = ['ROC-AUC', 'PR-AUC', 'F1-Score', 'Accuracy', 'Precision', 'Recall', 'Log Loss', 'Brier Score']
    metric_keys = ['roc_auc', 'pr_auc', 'f1', 'accuracy', 'precision', 'recall', 'log_loss', 'brier_score']

    table_data = []
    for model_name, metrics in metrics_dict.items():
        row = [model_name]
        for key in metric_keys:
            if key in metrics:
                row.append(f"{metrics[key]:.4f}")
            else:
                row.append("N/A")
        table_data.append(row)

    # Create table
    table = ax.table(cellText=table_data,
                    colLabels=['Model'] + metric_names,
                    cellLoc='center',
                    loc='center',
                    colWidths=[0.15] + [0.1] * len(metric_names))

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.5)

    # Style header
    for i in range(len(metric_names) + 1):
        cell = table[(0, i)]
        cell.set_facecolor('#4472C4')
        cell.set_text_props(weight='bold', color='white', fontsize=11)

    # Style rows with alternating colors
    for i in range(1, len(table_data) + 1):
        color = '#E7E6E6' if i % 2 == 0 else 'white'
        for j in range(len(metric_names) + 1):
            cell = table[(i, j)]
            cell.set_facecolor(color)
            if j == 0:
                cell.set_text_props(weight='bold')

    plt.title(title, fontsize=15, fontweight='bold', pad=20)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    log_step(f"Saved metrics table to {output_path}")


# ---------------------------------------------------------------------------
# EXPLAINABILITY & PERSISTENCE
# ---------------------------------------------------------------------------

def compute_shap_values(model: LGBMClassifier, X: pd.DataFrame, output_path: Path) -> None:
    if shap is None:
        warnings.warn("SHAP library not available; skipping SHAP export.")
        return

    sample = X.copy()
    if len(sample) > SHAP_MAX_SAMPLES:
        sample = sample.sample(n=SHAP_MAX_SAMPLES, random_state=RANDOM_SEED)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)
    payload = {
        "feature_names": list(sample.columns),
        "shap_values": np.asarray(shap_values).tolist(),
        "expected_value": explainer.expected_value.tolist() if isinstance(explainer.expected_value, np.ndarray) else explainer.expected_value,
    }
    output_path.write_text(json.dumps(payload, indent=2))


def save_metrics(report_path: Path, payload: Dict[str, Any]) -> None:
    report_path.write_text(json.dumps(payload, indent=2))


def save_oof_predictions(
    output_path: Path,
    identifiers: pd.Series,
    target: pd.Series,
    logistic_oof: np.ndarray,
    lgbm_oof: np.ndarray,
) -> None:
    ensemble_oof = (logistic_oof + lgbm_oof) / 2
    frame = pd.DataFrame(
        {
            "host_star_id": identifiers,
            "target": target,
            "logistic_oof": logistic_oof,
            "lgbm_oof": lgbm_oof,
            "ensemble_oof": ensemble_oof,
        }
    )
    frame.to_csv(output_path, index=False)


def generate_html_report(
    metrics_payload: Dict[str, Any],
    paths: Dict[str, Path],
    feature_cols: List[str],
    training_time: float,
    output_path: Path
) -> None:
    """Generate comprehensive HTML report with all visualizations and metrics."""

    html_template = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>NASA Exoplanet Meta-Model Training Report</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            color: #333;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.3);
            overflow: hidden;
        }}
        .header {{
            background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }}
        .header h1 {{
            font-size: 2.8em;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }}
        .header p {{
            font-size: 1.2em;
            opacity: 0.9;
        }}
        .summary {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            padding: 40px;
            background: #f8f9fa;
        }}
        .stat-card {{
            background: white;
            padding: 25px;
            border-radius: 12px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            border-left: 5px solid #667eea;
            transition: transform 0.3s ease;
        }}
        .stat-card:hover {{
            transform: translateY(-5px);
            box-shadow: 0 6px 20px rgba(0,0,0,0.15);
        }}
        .stat-card h3 {{
            color: #667eea;
            font-size: 1.1em;
            margin-bottom: 10px;
            font-weight: 600;
        }}
        .stat-card .value {{
            font-size: 2.2em;
            font-weight: bold;
            color: #2a5298;
            margin: 10px 0;
        }}
        .stat-card .label {{
            color: #666;
            font-size: 0.9em;
        }}
        .section {{
            padding: 40px;
            border-bottom: 2px solid #e9ecef;
        }}
        .section h2 {{
            color: #2a5298;
            font-size: 2em;
            margin-bottom: 25px;
            padding-bottom: 15px;
            border-bottom: 3px solid #667eea;
        }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(350px, 1fr));
            gap: 25px;
            margin: 20px 0;
        }}
        .metric-box {{
            background: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
            border: 2px solid #e9ecef;
        }}
        .metric-box h3 {{
            color: #2a5298;
            margin-bottom: 15px;
            font-size: 1.3em;
        }}
        .metric-row {{
            display: flex;
            justify-content: space-between;
            padding: 10px 0;
            border-bottom: 1px solid #dee2e6;
        }}
        .metric-row:last-child {{
            border-bottom: none;
        }}
        .metric-name {{
            font-weight: 600;
            color: #495057;
        }}
        .metric-value {{
            font-weight: bold;
            color: #667eea;
            font-size: 1.1em;
        }}
        .visualization {{
            margin: 30px 0;
            text-align: center;
        }}
        .visualization img {{
            max-width: 100%;
            height: auto;
            border-radius: 10px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            transition: transform 0.3s ease;
        }}
        .visualization img:hover {{
            transform: scale(1.02);
        }}
        .visualization h3 {{
            margin-bottom: 20px;
            color: #2a5298;
            font-size: 1.4em;
        }}
        .footer {{
            background: #2a5298;
            color: white;
            text-align: center;
            padding: 30px;
            font-size: 0.9em;
        }}
        .feature-list {{
            background: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
            margin: 20px 0;
        }}
        .feature-list ul {{
            list-style: none;
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 10px;
        }}
        .feature-list li {{
            padding: 10px 15px;
            background: white;
            border-left: 3px solid #667eea;
            border-radius: 5px;
            font-size: 0.95em;
        }}
        .badge {{
            display: inline-block;
            padding: 5px 12px;
            border-radius: 20px;
            font-size: 0.85em;
            font-weight: 600;
            margin: 5px;
        }}
        .badge-success {{
            background: #28a745;
            color: white;
        }}
        .badge-info {{
            background: #17a2b8;
            color: white;
        }}
        .badge-warning {{
            background: #ffc107;
            color: #333;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            background: white;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        }}
        th {{
            background: #2a5298;
            color: white;
            padding: 15px;
            text-align: left;
            font-weight: 600;
        }}
        td {{
            padding: 12px 15px;
            border-bottom: 1px solid #e9ecef;
        }}
        tr:hover {{
            background: #f8f9fa;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🌟 NASA Exoplanet Meta-Model Training Report 🌟</h1>
            <p>Advanced Stacking Model Performance Analysis</p>
            <p><strong>Generated:</strong> {timestamp}</p>
        </div>

        <div class="summary">
            <div class="stat-card">
                <h3>⏱️ Training Duration</h3>
                <div class="value">{training_duration}</div>
                <div class="label">Total Time</div>
            </div>
            <div class="stat-card">
                <h3>📊 Dataset Size</h3>
                <div class="value">{dataset_size:,}</div>
                <div class="label">Total Samples</div>
            </div>
            <div class="stat-card">
                <h3>🎯 Features</h3>
                <div class="value">{n_features}</div>
                <div class="label">Input Features</div>
            </div>
            <div class="stat-card">
                <h3>🔄 Cross-Validation</h3>
                <div class="value">{n_folds}</div>
                <div class="label">Number of Folds</div>
            </div>
            <div class="stat-card">
                <h3>🏆 Best Model</h3>
                <div class="value">{best_model}</div>
                <div class="label">Highest ROC-AUC</div>
            </div>
            <div class="stat-card">
                <h3>📈 Ensemble ROC-AUC</h3>
                <div class="value">{ensemble_auc:.4f}</div>
                <div class="label">Combined Performance</div>
            </div>
        </div>

        <div class="section">
            <h2>📋 Model Configuration</h2>
            <div class="metrics-grid">
                <div class="metric-box">
                    <h3>🎯 Training Parameters</h3>
                    <div class="metric-row">
                        <span class="metric-name">Random Seed:</span>
                        <span class="metric-value">{random_seed}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-name">Calibration Method:</span>
                        <span class="metric-value">{calibration_method}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-name">Cross-Validation:</span>
                        <span class="metric-value">{n_folds}-Fold Stratified</span>
                    </div>
                </div>
                <div class="metric-box">
                    <h3>🔧 Model Types</h3>
                    <span class="badge badge-success">Logistic Regression</span>
                    <span class="badge badge-success">LightGBM</span>
                    <span class="badge badge-info">Ensemble (Average)</span>
                    <span class="badge badge-warning">Calibrated Output</span>
                </div>
            </div>
            <div class="feature-list">
                <h3>🎯 Input Features ({n_features}):</h3>
                <ul>
                    {feature_list}
                </ul>
            </div>
        </div>

        <div class="section">
            <h2>📊 Model Performance Comparison</h2>
            {metrics_tables}
        </div>

        <div class="section">
            <h2>📈 ROC & PR Curves</h2>
            <div class="visualization">
                <h3>Receiver Operating Characteristic (ROC) Curves</h3>
                <img src="plots/roc_curves.png" alt="ROC Curves">
            </div>
            <div class="visualization">
                <h3>Precision-Recall Curves</h3>
                <img src="plots/pr_curves.png" alt="PR Curves">
            </div>
        </div>

        <div class="section">
            <h2>🎯 Confusion Matrices</h2>
            <div class="visualization">
                <img src="plots/confusion_matrices.png" alt="Confusion Matrices">
            </div>
        </div>

        <div class="section">
            <h2>📏 Calibration Analysis</h2>
            <div class="visualization">
                <h3>Probability Calibration Curves</h3>
                <img src="plots/calibration_curves.png" alt="Calibration Curves">
            </div>
        </div>

        <div class="section">
            <h2>🔄 Cross-Validation Analysis</h2>
            <div class="visualization">
                <h3>Metrics Across Folds</h3>
                <img src="plots/fold_comparison.png" alt="Fold Comparison">
            </div>
        </div>

        <div class="section">
            <h2>🤝 Model Agreement</h2>
            <div class="visualization">
                <img src="plots/model_agreement.png" alt="Model Agreement">
            </div>
        </div>

        <div class="section">
            <h2>🎚️ Threshold Analysis</h2>
            <div class="visualization">
                <h3>Ensemble Model Threshold Optimization</h3>
                <img src="plots/threshold_analysis.png" alt="Threshold Analysis">
            </div>
        </div>

        <div class="section">
            <h2>⭐ Feature Importance</h2>
            <div class="visualization">
                <img src="plots/feature_importance.png" alt="Feature Importance">
            </div>
        </div>

        <div class="section">
            <h2>📋 Detailed Metrics Tables</h2>
            <div class="visualization">
                <img src="tables/oof_metrics_table.png" alt="OOF Metrics">
            </div>
            <div class="visualization">
                <img src="tables/full_metrics_table.png" alt="Full Fit Metrics">
            </div>
        </div>

        <div class="footer">
            <p><strong>🚀 NASA Exoplanet Discovery Project</strong></p>
            <p>Meta-Model Stacking Pipeline | Advanced Machine Learning System</p>
            <p>Report Generated: {timestamp}</p>
        </div>
    </div>
</body>
</html>
    """

    # Extract metrics
    logistic_oof = metrics_payload['logistic_stacker']['oof_metrics']
    lgbm_oof = metrics_payload['lightgbm_stacker']['oof_metrics']
    ensemble_oof = metrics_payload['ensemble_average']['oof_metrics']

    # Determine best model
    auc_scores = {
        'Logistic': logistic_oof['roc_auc'],
        'LightGBM': lgbm_oof['roc_auc'],
        'Ensemble': ensemble_oof['roc_auc']
    }
    best_model = max(auc_scores, key=auc_scores.get)

    # Format feature list
    feature_list_html = ''.join([f'<li>{feat}</li>' for feat in feature_cols])

    # Create metrics tables HTML
    metrics_tables_html = f"""
    <div class="metrics-grid">
        <div class="metric-box">
            <h3>📊 Logistic Stacker (OOF)</h3>
            <div class="metric-row"><span class="metric-name">ROC-AUC:</span><span class="metric-value">{logistic_oof['roc_auc']:.4f}</span></div>
            <div class="metric-row"><span class="metric-name">PR-AUC:</span><span class="metric-value">{logistic_oof['pr_auc']:.4f}</span></div>
            <div class="metric-row"><span class="metric-name">F1-Score:</span><span class="metric-value">{logistic_oof['f1']:.4f}</span></div>
            <div class="metric-row"><span class="metric-name">Accuracy:</span><span class="metric-value">{logistic_oof['accuracy']:.4f}</span></div>
            <div class="metric-row"><span class="metric-name">Precision:</span><span class="metric-value">{logistic_oof['precision']:.4f}</span></div>
            <div class="metric-row"><span class="metric-name">Recall:</span><span class="metric-value">{logistic_oof['recall']:.4f}</span></div>
            <div class="metric-row"><span class="metric-name">Log Loss:</span><span class="metric-value">{logistic_oof['log_loss']:.4f}</span></div>
        </div>
        <div class="metric-box">
            <h3>🌲 LightGBM Stacker (OOF)</h3>
            <div class="metric-row"><span class="metric-name">ROC-AUC:</span><span class="metric-value">{lgbm_oof['roc_auc']:.4f}</span></div>
            <div class="metric-row"><span class="metric-name">PR-AUC:</span><span class="metric-value">{lgbm_oof['pr_auc']:.4f}</span></div>
            <div class="metric-row"><span class="metric-name">F1-Score:</span><span class="metric-value">{lgbm_oof['f1']:.4f}</span></div>
            <div class="metric-row"><span class="metric-name">Accuracy:</span><span class="metric-value">{lgbm_oof['accuracy']:.4f}</span></div>
            <div class="metric-row"><span class="metric-name">Precision:</span><span class="metric-value">{lgbm_oof['precision']:.4f}</span></div>
            <div class="metric-row"><span class="metric-name">Recall:</span><span class="metric-value">{lgbm_oof['recall']:.4f}</span></div>
            <div class="metric-row"><span class="metric-name">Log Loss:</span><span class="metric-value">{lgbm_oof['log_loss']:.4f}</span></div>
        </div>
        <div class="metric-box">
            <h3>🏆 Ensemble Average (OOF)</h3>
            <div class="metric-row"><span class="metric-name">ROC-AUC:</span><span class="metric-value">{ensemble_oof['roc_auc']:.4f}</span></div>
            <div class="metric-row"><span class="metric-name">PR-AUC:</span><span class="metric-value">{ensemble_oof['pr_auc']:.4f}</span></div>
            <div class="metric-row"><span class="metric-name">F1-Score:</span><span class="metric-value">{ensemble_oof['f1']:.4f}</span></div>
            <div class="metric-row"><span class="metric-name">Accuracy:</span><span class="metric-value">{ensemble_oof['accuracy']:.4f}</span></div>
            <div class="metric-row"><span class="metric-name">Precision:</span><span class="metric-value">{ensemble_oof['precision']:.4f}</span></div>
            <div class="metric-row"><span class="metric-name">Recall:</span><span class="metric-value">{ensemble_oof['recall']:.4f}</span></div>
            <div class="metric-row"><span class="metric-name">Log Loss:</span><span class="metric-value">{ensemble_oof['log_loss']:.4f}</span></div>
        </div>
    </div>
    """

    # Get dataset size from metadata
    dataset_size = len(feature_cols)  # This will be updated in main()

    # Fill template
    html_content = html_template.format(
        timestamp=time.strftime('%Y-%m-%d %H:%M:%S'),
        training_duration=format_duration(training_time),
        dataset_size=dataset_size,
        n_features=len(feature_cols),
        n_folds=metrics_payload['metadata']['folds'],
        best_model=best_model,
        ensemble_auc=ensemble_oof['roc_auc'],
        random_seed=metrics_payload['metadata']['random_seed'],
        calibration_method=metrics_payload['metadata']['calibration_method'],
        feature_list=feature_list_html,
        metrics_tables=metrics_tables_html
    )

    output_path.write_text(html_content)
    log_step(f"Generated comprehensive HTML report at {output_path}")


# ---------------------------------------------------------------------------
# PIPELINE ENTRYPOINT
# ---------------------------------------------------------------------------

def main() -> None:
    overall_start = time.time()
    log_step("Starting meta-model training pipeline")
    paths = ensure_paths(ARTIFACT_DIR)

    X, y, identifiers, feature_cols = load_dataset(STACKING_DATA_PATH)
    log_step(f"Dataset loaded: {len(X)} rows | {len(feature_cols)} features")
    monotone_constraints = [1 if col.endswith("_probability") else 0 for col in feature_cols]

    logistic_cv = run_cross_validation(
        name="Logistic",
        model_factory=build_logistic_pipeline,
        X=X,
        y=y,
    )

    lgbm_cv = run_cross_validation(
        name="LightGBM",
        model_factory=lambda: build_lightgbm_classifier(monotone_constraints),
        X=X,
        y=y,
    )

    ensemble_oof = (logistic_cv.oof_predictions + lgbm_cv.oof_predictions) / 2
    ensemble_metrics = evaluate_predictions(y, ensemble_oof)
    log_step(
        f"[Ensemble] OOF metrics | ROC AUC: {ensemble_metrics['roc_auc']:.4f}, "
        f"PR AUC: {ensemble_metrics['pr_auc']:.4f}, Log Loss: {ensemble_metrics['log_loss']:.4f}"
    )

    log_step("Fitting calibrated logistic stacker on full dataset")
    logistic_calibrated = fit_calibrated_model(build_logistic_pipeline, X, y)
    log_step("Fitting calibrated LightGBM stacker on full dataset")
    lgbm_calibrated = fit_calibrated_model(lambda: build_lightgbm_classifier(monotone_constraints), X, y)

    logistic_full_pred = logistic_calibrated.predict_proba(X)[:, 1]
    lgbm_full_pred = lgbm_calibrated.predict_proba(X)[:, 1]
    ensemble_full_pred = (logistic_full_pred + lgbm_full_pred) / 2

    metrics_payload: Dict[str, Any] = {
        "metadata": {
            "folds": N_FOLDS,
            "random_seed": RANDOM_SEED,
            "calibration_method": CALIBRATION_METHOD,
            "feature_order": feature_cols,
        },
        "logistic_stacker": {
            "oof_metrics": logistic_cv.aggregate_metrics,
            "fold_metrics": logistic_cv.fold_metrics,
            "full_fit_metrics": evaluate_predictions(y, logistic_full_pred),
            "fold_summary": aggregate_fold_metrics(logistic_cv.fold_metrics),
        },
        "lightgbm_stacker": {
            "oof_metrics": lgbm_cv.aggregate_metrics,
            "fold_metrics": lgbm_cv.fold_metrics,
            "full_fit_metrics": evaluate_predictions(y, lgbm_full_pred),
            "fold_summary": aggregate_fold_metrics(lgbm_cv.fold_metrics),
        },
        "ensemble_average": {
            "oof_metrics": ensemble_metrics,
            "full_fit_metrics": evaluate_predictions(y, ensemble_full_pred),
        },
    }

    metrics_path = paths["reports"] / "metrics.json"
    oof_path = paths["diagnostics"] / "oof_predictions.csv"
    logistic_model_path = paths["models"] / "logistic_calibrated.pkl"
    lgbm_model_path = paths["models"] / "lightgbm_calibrated.pkl"
    schema_path = paths["models"] / "feature_schema.json"

    save_metrics(metrics_path, metrics_payload)
    log_step(f"Saved metrics to {metrics_path}")
    save_oof_predictions(
        output_path=oof_path,
        identifiers=identifiers,
        target=y,
        logistic_oof=logistic_cv.oof_predictions,
        lgbm_oof=lgbm_cv.oof_predictions,
    )
    log_step(f"Saved out-of-fold predictions to {oof_path}")

    with open(logistic_model_path, "wb") as handle:
        pickle.dump(logistic_calibrated, handle)
    with open(lgbm_model_path, "wb") as handle:
        pickle.dump(lgbm_calibrated, handle)
    with open(schema_path, "w") as handle:
        json.dump({"features": feature_cols}, handle, indent=2)
    log_step("Persisted calibrated models and feature schema")

    summary_lines = [
        "META-MODEL TRAINING SUMMARY",
        "===========================",
        f"Dataset: {STACKING_DATA_PATH}",
        f"Output directory: {paths['root']}",
        "",
        "Logistic Stacker (OOF):",
        json.dumps(metrics_payload["logistic_stacker"]["oof_metrics"], indent=2),
        "",
        "LightGBM Stacker (OOF):",
        json.dumps(metrics_payload["lightgbm_stacker"]["oof_metrics"], indent=2),
        "",
        "Ensemble (average OOF):",
        json.dumps(metrics_payload["ensemble_average"]["oof_metrics"], indent=2),
    ]
    summary_path = paths["reports"] / "training_summary.txt"
    summary_path.write_text("\n".join(summary_lines))
    log_step(f"Wrote training summary to {summary_path}")

    # =========================================================================
    # VISUALIZATION & REPORTING SECTION
    # =========================================================================
    log_step("=" * 80)
    log_step("GENERATING COMPREHENSIVE VISUALIZATIONS & REPORTS")
    log_step("=" * 80)

    # Prepare predictions dict for visualizations
    oof_predictions = {
        "Logistic": logistic_cv.oof_predictions,
        "LightGBM": lgbm_cv.oof_predictions,
        "Ensemble": ensemble_oof
    }

    full_predictions = {
        "Logistic": logistic_full_pred,
        "LightGBM": lgbm_full_pred,
        "Ensemble": ensemble_full_pred
    }

    # 1. ROC Curves
    log_step("[1/11] Creating ROC curves...")
    plot_roc_curves(
        y_true=y,
        predictions=oof_predictions,
        output_path=paths["plots"] / "roc_curves.png",
        title="ROC Curves - Out-of-Fold Predictions"
    )

    # 2. Precision-Recall Curves
    log_step("[2/11] Creating Precision-Recall curves...")
    plot_precision_recall_curves(
        y_true=y,
        predictions=oof_predictions,
        output_path=paths["plots"] / "pr_curves.png",
        title="Precision-Recall Curves - Out-of-Fold Predictions"
    )

    # 3. Confusion Matrices
    log_step("[3/11] Creating confusion matrices...")
    plot_confusion_matrices(
        y_true=y,
        predictions=oof_predictions,
        output_path=paths["plots"] / "confusion_matrices.png",
        title="Confusion Matrices - Out-of-Fold Predictions"
    )

    # 4. Calibration Curves
    log_step("[4/11] Creating calibration curves...")
    plot_calibration_curves(
        y_true=y,
        predictions=oof_predictions,
        output_path=paths["plots"] / "calibration_curves.png",
        n_bins=10,
        title="Calibration Analysis - Out-of-Fold Predictions"
    )

    # 5. Fold Metrics Comparison
    log_step("[5/11] Creating fold metrics comparison...")
    cv_results_dict = {
        "Logistic": logistic_cv,
        "LightGBM": lgbm_cv
    }
    plot_fold_metrics_comparison(
        cv_results=cv_results_dict,
        output_path=paths["plots"] / "fold_comparison.png",
        title="Cross-Validation Performance Across Folds"
    )

    # 6. Model Agreement Analysis
    log_step("[6/11] Creating model agreement analysis...")
    plot_model_agreement(
        predictions=oof_predictions,
        y_true=y,
        output_path=paths["plots"] / "model_agreement.png",
        title="Model Agreement & Correlation Analysis"
    )

    # 7. Threshold Analysis for Ensemble
    log_step("[7/11] Creating threshold analysis...")
    plot_threshold_analysis(
        y_true=y,
        y_pred=ensemble_oof,
        output_path=paths["plots"] / "threshold_analysis.png",
        model_name="Ensemble Model",
        n_thresholds=100
    )

    # 8. Feature Importance (LightGBM)
    log_step("[8/11] Creating feature importance plot...")
    # Use the best LightGBM fold model
    best_lgbm_idx = int(np.argmin([m["log_loss"] for m in lgbm_cv.fold_metrics]))
    best_lgbm_model = lgbm_cv.models[best_lgbm_idx]
    plot_feature_importance(
        model=best_lgbm_model,
        feature_names=feature_cols,
        output_path=paths["plots"] / "feature_importance.png",
        top_n=min(20, len(feature_cols)),
        title="Feature Importance - LightGBM (Best Fold)"
    )

    # 9. OOF Metrics Table
    log_step("[9/11] Creating OOF metrics table...")
    oof_metrics_dict = {
        "Logistic Stacker": logistic_cv.aggregate_metrics,
        "LightGBM Stacker": lgbm_cv.aggregate_metrics,
        "Ensemble Average": ensemble_metrics
    }
    create_metrics_table(
        metrics_dict=oof_metrics_dict,
        output_path=paths["tables"] / "oof_metrics_table.png",
        title="Out-of-Fold Performance Metrics Comparison"
    )

    # 10. Full Fit Metrics Table
    log_step("[10/11] Creating full fit metrics table...")
    full_metrics_dict = {
        "Logistic Stacker": metrics_payload["logistic_stacker"]["full_fit_metrics"],
        "LightGBM Stacker": metrics_payload["lightgbm_stacker"]["full_fit_metrics"],
        "Ensemble Average": metrics_payload["ensemble_average"]["full_fit_metrics"]
    }
    create_metrics_table(
        metrics_dict=full_metrics_dict,
        output_path=paths["tables"] / "full_metrics_table.png",
        title="Full Dataset Performance Metrics Comparison"
    )

    # 11. Generate Comprehensive HTML Report
    log_step("[11/11] Generating comprehensive HTML report...")
    # Update dataset size in generate_html_report call
    temp_html_path = paths["visualizations"] / "training_report.html"
    generate_html_report(
        metrics_payload=metrics_payload,
        paths=paths,
        feature_cols=feature_cols,
        training_time=time.time() - overall_start,
        output_path=temp_html_path
    )

    # Update HTML with correct dataset size
    html_content = temp_html_path.read_text()
    html_content = html_content.replace(
        f'<div class="value">{len(feature_cols):,}</div>',
        f'<div class="value">{len(X):,}</div>',
        1  # Only replace first occurrence (dataset size)
    )
    temp_html_path.write_text(html_content)

    log_step("=" * 80)
    log_step("ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
    log_step("=" * 80)

    # SHAP Analysis (optional)
    if COMPUTE_SHAP:
        if shap is None:
            warnings.warn("SHAP not installed; skipping SHAP export despite COMPUTE_SHAP=True.")
        else:
            log_step("Computing SHAP values for best LightGBM fold")
            compute_shap_values(
                model=best_lgbm_model,
                X=X,
                output_path=paths["diagnostics"] / "lightgbm_shap.json",
            )
            log_step("Saved SHAP explanations")

    total_time = time.time() - overall_start
    log_step("=" * 80)
    log_step(f"🎉 TRAINING PIPELINE COMPLETE IN {format_duration(total_time).upper()} 🎉")
    log_step("=" * 80)
    log_step("")
    log_step("📂 Output Summary:")
    log_step(f"  ├─ Models: {paths['models']}")
    log_step(f"  ├─ Reports: {paths['reports']}")
    log_step(f"  ├─ Diagnostics: {paths['diagnostics']}")
    log_step(f"  └─ Visualizations: {paths['visualizations']}")
    log_step("")
    log_step(f"📊 View comprehensive report: {paths['visualizations'] / 'training_report.html'}")
    log_step(f"📈 Best Model: {max(oof_metrics_dict, key=lambda k: oof_metrics_dict[k]['roc_auc'])}")
    log_step(f"🏆 Ensemble ROC-AUC: {ensemble_metrics['roc_auc']:.4f}")
    log_step("=" * 80)


if __name__ == "__main__":  # pragma: no cover
    main()
