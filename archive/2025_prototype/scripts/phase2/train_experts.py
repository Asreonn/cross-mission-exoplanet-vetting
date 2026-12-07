#!/usr/bin/env python3
from __future__ import annotations

"""
Phase 2: Train expert models (01–09) using TensorFlow/Keras.

- Reads data from each datasets/0N_*/data.csv
- Trains a simple Neural Network for each expert.
- Generates out-of-fold (OOF) predictions for the synthesis model.
- Saves only the trained Keras model (`model.keras`) and a scaler.
- Creates the synthesis dataset (`synthesis_data.csv`) directly.
"""

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import time
import pickle
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

DATASETS_DIR = "datasets"
N_FOLDS = 5

def _check_gpu():
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✅ TensorFlow GPU available: {gpus}")
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(f"Error setting memory growth: {e}")
    else:
        print("ℹ️ TensorFlow GPU not available, using CPU.")

def _select_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    if "disposition" not in df.columns:
        raise ValueError("Veride 'disposition' kolonu yok")
    y = df["disposition"].map({"PLANET": 1, "FALSE_POSITIVE": 0})
    X = df.select_dtypes(include=[np.number]).copy()
    X.drop(columns=[c for c in ("disposition", "dataset", "candidate_id", "row_id") if c in X.columns], inplace=True, errors="ignore")
    return X.fillna(0), y

def _build_model(n_features: int) -> tf.keras.Model:
    """Builds a simple Keras Sequential model."""
    model = tf.keras.Sequential([
        tf.keras.layers.BatchNormalization(input_shape=(n_features,)),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=[tf.keras.metrics.AUC(name='auc')]
    )
    return model

def _train_one_expert(ds_path: str) -> pd.DataFrame | None:
    """Trains one Keras expert model and returns OOF predictions."""
    data_csv = os.path.join(ds_path, "data.csv")
    if not os.path.isfile(data_csv):
        print(f"Skipping (no data.csv): {ds_path}")
        return None

    df = pd.read_csv(data_csv, low_memory=False)
    df = df[df.get("disposition").isin(["PLANET", "FALSE_POSITIVE"])].copy()
    if len(df) < 20:
        print(f"Skipping (not enough data): {ds_path}")
        return None

    X, y = _select_features(df)
    if X.shape[1] == 0:
        print(f"Skipping (no features): {ds_path}")
        return None

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(df))
    
    print(f"Starting {N_FOLDS}-fold CV training...")
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_scaled, y)):
        X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = _build_model(X.shape[1])
        early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_auc', patience=10, mode='max', restore_best_weights=True)
        model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=100, batch_size=32, callbacks=[early_stopping], verbose=1)
        
        val_preds = model.predict(X_val, verbose=0).flatten()
        oof_preds[val_idx] = val_preds

    oof_df = pd.DataFrame({'row_id': y.index, 'y_true': y, 'proba_PLANET': oof_preds})
    
    print("Training final model on all data...")
    final_model = _build_model(X.shape[1])
    final_model.fit(X_scaled, y, epochs=30, batch_size=32, verbose=1)

    for item in os.listdir(ds_path):
        if item not in ("data.csv", "README.md"):
            os.remove(os.path.join(ds_path, item))

    model_path = os.path.join(ds_path, "model.keras")
    final_model.save(model_path)
    scaler_path = os.path.join(ds_path, "scaler.json")
    scaler_params = {
        'mean': scaler.mean_.tolist(),
        'scale': scaler.scale_.tolist()
    }
    with open(scaler_path, "w") as f:
        json.dump(scaler_params, f)
    print(f"✅ Saved final model and scaler to {ds_path}")

    expert_id = os.path.basename(ds_path).split('_')[0]
    oof_df = oof_df.rename(columns={'proba_PLANET': f'expert_{expert_id}_proba'})
    
    if "candidate_id" in df.columns:
        oof_df = oof_df.merge(df[['candidate_id']].iloc[y.index], left_index=True, right_index=True)

    return oof_df.drop(columns=['row_id'])

def main() -> int:
    _check_gpu()
    
    ds_names = [name for name in sorted(os.listdir(DATASETS_DIR)) if name[:2].isdigit() and 1 <= int(name[:2]) <= 9]
    ds_paths = [os.path.join(DATASETS_DIR, n) for n in ds_names if os.path.isdir(os.path.join(DATASETS_DIR, n))]
    
    all_oof_dfs = []
    
    print(f"\n--- Starting training for {len(ds_paths)} expert models ---")
    t0 = time.time()
    for i, path in enumerate(ds_paths):
        print(f"\n[{i+1}/{len(ds_paths)}] Training Expert: {os.path.basename(path)}")
        result_df = _train_one_expert(path)
        if result_df is not None:
            all_oof_dfs.append(result_df)

    if not all_oof_dfs:
        print("No models were trained. Cannot create synthesis dataset.")
        return 1

    print("\n--- Creating synthesis dataset from OOF predictions ---")
    
    # Use candidate_id to merge if it exists everywhere, otherwise fallback to index
    first_df = all_oof_dfs[0]
    if 'candidate_id' in first_df.columns:
        synthesis_df = first_df.loc[:, ['candidate_id', 'y_true']]
        for df in all_oof_dfs:
            synthesis_df = pd.merge(synthesis_df, df.drop(columns='y_true'), on='candidate_id', how='left')
        synthesis_df.drop_duplicates(subset=['candidate_id'], inplace=True)
    else: # Fallback to index merge
        synthesis_df = pd.concat(all_oof_dfs, axis=1)
        synthesis_df = synthesis_df.loc[:,~synthesis_df.columns.duplicated()].copy()

    synthesis_df.rename(columns={'y_true': 'disposition'}, inplace=True)
    synthesis_df['disposition'] = synthesis_df['disposition'].map({1: 'PLANET', 0: 'FALSE_POSITIVE'})
    synthesis_df.fillna(0.5, inplace=True)

    synthesis_path = os.path.join(DATASETS_DIR, "synthesis_data.csv")
    synthesis_df.to_csv(synthesis_path, index=False)
    
    print(f"✅ Synthesis dataset created at {synthesis_path} with {len(synthesis_df)} records.")
    total_time = time.time() - t0
    print(f"\n--- Expert training complete in {total_time:.2f}s ---")
    
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
