#!/usr/bin/env python3
from __future__ import annotations

"""
Model Dönüştürücü: Keras (.keras) -> TensorFlow.js

`datasets` klasöründeki tüm `model.keras` dosyalarını bulur ve bunları
TensorFlow.js katman formatına dönüştürerek `web_client/tfjs_models/` içine kaydeder.
"""

import sys
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = ROOT / "datasets"
WEB_MODELS_DIR = ROOT / "web_client" / "tfjs_models"

def main() -> int:
    print("--- Keras modelleri TensorFlow.js formatına dönüştürülüyor ---")

    if WEB_MODELS_DIR.exists():
        shutil.rmtree(WEB_MODELS_DIR)
    WEB_MODELS_DIR.mkdir(parents=True)

    model_paths = list(DATASETS_DIR.glob("**/model.h5"))
    synthesis_model_path = DATASETS_DIR / "synthesis_model.h5"
    if synthesis_model_path.exists() and synthesis_model_path not in model_paths:
        model_paths.append(synthesis_model_path)

    if not model_paths:
        print("HATA: Dönüştürülecek .h5 model dosyası bulunamadı. Lütfen önce tam pipeline'ı çalıştırarak modelleri eğitin.")
        return 1

    print(f"{len(model_paths)} adet model dönüştürülmek üzere bulundu.")

    for model_path in model_paths:
        if "synthesis" in str(model_path.name):
            model_id = "synthesis_model"
        else:
            model_id = model_path.parent.name
        
        output_path = WEB_MODELS_DIR / model_id
        
        command = [
            sys.executable, # Use the same python that runs this script
            "-m",
            "tensorflowjs.converters.converter",
            "--input_format=keras",
            str(model_path),
            str(output_path)
        ]
        
        print(f"\nDönüştürülüyor: {model_path.relative_to(ROOT)} -> {output_path.relative_to(ROOT)}")
        try:
            result = subprocess.run(command, check=True, capture_output=True, text=True, encoding='utf-8')
            print(f"✅ Dönüştürme başarılı.")
        except subprocess.CalledProcessError as e:
            print("HATA: Model dönüştürme başarısız oldu.")
            print(f"Komut: {' '.join(command)}")
            print(f"Stderr: {e.stderr}")
            return 1

    print(f"\n--- Tüm modeller başarıyla TensorFlow.js formatına dönüştürüldü ---")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
