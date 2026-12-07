#!/usr/bin/env python3
from __future__ import annotations

"""
Phase 3: Train the main synthesis model using TensorFlow/Keras.
"""

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SYNTHESIS_CSV = os.path.join("datasets", "synthesis_data.csv")
MODEL_OUT = os.path.join("datasets", "synthesis_model.keras")
SCALER_OUT = os.path.join("datasets", "synthesis_scaler.json")

def _build_synthesis_model(n_features: int) -> tf.keras.Model:
    """Builds a simple Keras model for synthesis."""
    model = tf.keras.Sequential([
        tf.keras.layers.BatchNormalization(input_shape=(n_features,)),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(8, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.005),
        loss='binary_crossentropy',
        metrics=[tf.keras.metrics.AUC(name='auc')]
    )
    return model

def main() -> int:
    if not os.path.isfile(SYNTHESIS_CSV):
        print(f"HATA: Sentez verisi yok: {SYNTHESIS_CSV}. Önce train_experts.py çalıştırın.")
        return 1

    df = pd.read_csv(SYNTHESIS_CSV)
    df = df.dropna(subset=['disposition'])
    
    y = df["disposition"].map({"PLANET": 1, "FALSE_POSITIVE": 0})
    X = df.drop(columns=[c for c in df.columns if c in ("disposition", "candidate_id")])
    X = X.select_dtypes(include=[np.number])

    if X.shape[1] == 0:
        print("HATA: Sentez verisinde özellik (feature) bulunamadı.")
        return 1

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    model = _build_synthesis_model(X.shape[1])
    
    print("--- Sentez modeli eğitiliyor ---")
    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=50,
        batch_size=16,
        verbose=1
    )

    test_loss, test_auc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nSentez model performansı: Test AUC={test_auc:.4f}")

    print("Tüm veriyle yeniden eğitiliyor...")
    final_model = _build_synthesis_model(X.shape[1])
    final_model.fit(X_scaled, y, epochs=40, batch_size=16, verbose=1)
    
    final_model.save(MODEL_OUT)
    print(f"✅ Sentez modeli kaydedildi: {MODEL_OUT}")

    with open(SCALER_OUT, "w") as f:
        json.dump({'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist()}, f)
    print(f"✅ Sentez ölçekleyici kaydedildi: {SCALER_OUT}")

    old_model_path = os.path.join("datasets", "main_synthesis_model.pkl")
    if os.path.exists(old_model_path):
        os.remove(old_model_path)
        print(f"🗑️  Eski model dosyası silindi: {old_model_path}")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
