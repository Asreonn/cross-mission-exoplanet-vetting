#!/usr/bin/env python3.12
"""Retrain logistic and LightGBM stackers with 10-feature schema (adds agent_9).

Uses the same hyper-parameters and CV settings as the production
train_main_model.py so results are directly comparable.
"""

from __future__ import annotations

import json
import pickle
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def find_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "mainModel").is_dir() and (parent / "agents").is_dir():
            return parent
    raise RuntimeError("Repository root could not be located.")


repo = find_repo_root()
SCHEMA_PATH = repo / "mainModelTrain" / "artifacts" / "models" / "feature_schema.json"
DATA_PATH = repo / "mainModel" / "main_model_dataset_v2.csv"
ARTIFACTS_DIR = repo / "mainModelTrain" / "artifacts" / "models"

# ---------------------------------------------------------------------------
# Config — mirrors train_main_model.py
# ---------------------------------------------------------------------------
N_FOLDS = 5

LOGISTIC_PARAMS = {
    "solver": "liblinear",
    "penalty": "l2",
    "C": 0.75,
    "class_weight": "balanced",
    "max_iter": 2000,
    "random_state": RANDOM_SEED,
}

LIGHTGBM_PARAMS = {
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
    "random_state": RANDOM_SEED,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _oof_auc(
    estimator_cls,
    estimator_kwargs: dict,
    X: np.ndarray,
    y: np.ndarray,
    cv: StratifiedKFold,
) -> tuple[np.ndarray, float]:
    """Compute OOF predictions and AUC using per-fold calibrated models."""
    oof = np.zeros(len(y))
    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
        fold_base = estimator_cls(**estimator_kwargs)
        fold_model = CalibratedClassifierCV(fold_base, cv=5, method="sigmoid")
        fold_model.fit(X[train_idx], y[train_idx])
        oof[val_idx] = fold_model.predict_proba(X[val_idx])[:, 1]
        fold_auc = roc_auc_score(y[val_idx], oof[val_idx])
        print(f"  Fold {fold_idx}: AUC={fold_auc:.4f}")
    return oof, roc_auc_score(y, oof)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    # Load schema
    feature_order = json.loads(SCHEMA_PATH.read_text())["features"]
    print(f"Feature schema loaded: {len(feature_order)} features")
    for i, f in enumerate(feature_order, start=1):
        print(f"  {i:2d}. {f}")

    # Load data
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Meta-dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"\nDataset: {df.shape[0]} rows x {df.shape[1]} cols")

    missing_feat = [f for f in feature_order if f not in df.columns]
    if missing_feat:
        raise ValueError(f"Dataset missing features: {missing_feat}")

    X = df[feature_order].values.astype(float)
    y = df["target"].values.astype(int)
    print(f"Class balance  — positive: {y.mean():.3f}  negative: {(1 - y).mean():.3f}")

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    # ------------------------------------------------------------------
    # Logistic stacker
    # ------------------------------------------------------------------
    print("\n--- Logistic Regression (calibrated) ---")
    oof_log, auc_log = _oof_auc(LogisticRegression, LOGISTIC_PARAMS, X, y, cv)
    print(f"Logistic OOF AUC: {auc_log:.4f}")

    # Fit final model on full data for deployment
    logistic_final = CalibratedClassifierCV(
        LogisticRegression(**LOGISTIC_PARAMS),
        cv=cv,
        method="sigmoid",
    )
    logistic_final.fit(X, y)

    # ------------------------------------------------------------------
    # LightGBM stacker
    # ------------------------------------------------------------------
    print("\n--- LightGBM (calibrated) ---")
    oof_lgbm, auc_lgbm = _oof_auc(LGBMClassifier, LIGHTGBM_PARAMS, X, y, cv)
    print(f"LightGBM OOF AUC: {auc_lgbm:.4f}")

    lgbm_final = CalibratedClassifierCV(
        LGBMClassifier(**LIGHTGBM_PARAMS),
        cv=cv,
        method="sigmoid",
    )
    lgbm_final.fit(X, y)

    # ------------------------------------------------------------------
    # Ensemble
    # ------------------------------------------------------------------
    oof_ensemble = (oof_log + oof_lgbm) / 2
    auc_ensemble = roc_auc_score(y, oof_ensemble)
    print(f"\nEnsemble OOF AUC : {auc_ensemble:.4f}")

    # ------------------------------------------------------------------
    # Save models
    # ------------------------------------------------------------------
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    log_path = ARTIFACTS_DIR / "logistic_calibrated.pkl"
    lgbm_path = ARTIFACTS_DIR / "lightgbm_calibrated.pkl"

    with open(log_path, "wb") as f:
        pickle.dump(logistic_final, f)
    with open(lgbm_path, "wb") as f:
        pickle.dump(lgbm_final, f)

    print(f"\nModels saved:")
    print(f"  {log_path}")
    print(f"  {lgbm_path}")
    print(f"\nSummary:")
    print(f"  Logistic OOF AUC  : {auc_log:.4f}")
    print(f"  LightGBM OOF AUC  : {auc_lgbm:.4f}")
    print(f"  Ensemble OOF AUC  : {auc_ensemble:.4f}")


if __name__ == "__main__":
    main()
