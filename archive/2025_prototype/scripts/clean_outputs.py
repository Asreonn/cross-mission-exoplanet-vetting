#!/usr/bin/env python3
from __future__ import annotations

"""
Pipeline Çıktı Temizleyici

Oluşturulan tüm model dosyalarını, veri setlerini ve ara çıktıları silerek
tam pipeline'ın temiz bir şekilde çalışmasını sağlar.
"""

import os
import shutil
import glob
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = ROOT / "datasets"
WEB_MODELS_DIR = ROOT / "web_client" / "tfjs_models"

def _remove_dir(path: Path, label: str):
    if path.exists() and path.is_dir():
        try:
            shutil.rmtree(path)
            print(f"🗑️  {label} dizini silindi: {path.relative_to(ROOT)}")
        except OSError as e:
            print(f"Hata: {path} silinirken hata oluştu: {e}")

def _remove_files(pattern: str, label: str):
    count = 0
    for f_path in glob.glob(pattern):
        try:
            os.remove(f_path)
            count += 1
        except OSError as e:
            print(f"Hata: {f_path} silinirken hata oluştu: {e}")
    if count > 0:
        print(f"🗑️  {count} adet {label} dosyası silindi.")

def main() -> int:
    print("--- Tüm pipeline çıktıları temizleniyor ---")

    # 1. Tüm uzman model klasörlerini sil
    expert_dirs_to_delete = [d for d in DATASETS_DIR.iterdir() if d.is_dir() and d.name[:2].isdigit()]
    if expert_dirs_to_delete:
        for expert_dir in expert_dirs_to_delete:
            _remove_dir(expert_dir, f"uzman ({expert_dir.name})")

    # 2. `datasets` klasöründeki ana sentez dosyalarını sil
    print("ℹ️  Ana dizindeki sentez ve ara dosyalar siliniyor...")
    _remove_files(str(DATASETS_DIR / "synthesis_*.h5"), "Sentez Modeli")
    _remove_files(str(DATASETS_DIR / "synthesis_*.json"), "Sentez Scaler")
    _remove_files(str(DATASETS_DIR / "synthesis_data.csv"), "Sentez Veri Seti")

    # 3. Dönüştürülmüş TF.js modelleri klasörünü sil
    _remove_dir(WEB_MODELS_DIR, "TF.js modelleri")

    print("\n✅ Temizlik tamamlandı. Proje, yeni bir pipeline çalıştırması için hazır.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
