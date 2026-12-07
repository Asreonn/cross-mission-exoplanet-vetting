#!/usr/bin/env python3
from __future__ import annotations

"""
Test ve Görselleştirme Betiği

Bu betik, eğitilmiş tüm uzman (01-10) ve sentez modellerini yükler.
Rastgele bir veri örneği seçer, bu örnek için tüm tahmin sürecini çalıştırır
ve sonuçları bir metin özeti ve ışık eğrisi grafiği olarak sunar.

Çalıştırma:
    python3 scripts/test_and_visualize.py [ÖRNEK_ID]

Argümanlar:
    ÖRNEK_ID (opsiyonel): Test edilecek spesifik bir aday ID'si. 
                           Belirtilmezse, rastgele bir örnek seçilir.
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # TensorFlow loglarını gizle
import sys
import json
import random
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Proje kök dizinini belirle
ROOT_DIR = Path(__file__).parent.parent
DATASETS_DIR = ROOT_DIR / "datasets"
RAW_DATA_DIR = ROOT_DIR / "raw_data"
OUTPUT_DIR = ROOT_DIR / "test_outputs"

# --- Tekrarlanabilirliği sağlamak için ---
np.random.seed(42)
random.seed(42)
tf.random.set_seed(42)

@dataclass
class ModelPaths:
    """Bir uzman modele ait dosya yollarını tutar."""
    id: str
    model: Path
    scaler: Path
    config: dict | None = None

def load_all_models() -> tuple[list[ModelPaths], ModelPaths | None, ModelPaths]:
    """Tüm uzman, CNN ve sentez modellerini ve ölçekleyicilerini yükler."""
    expert_models = []
    for i in range(1, 10):
        expert_id = f"{i:02d}"
        found_dir = None
        for item in DATASETS_DIR.iterdir():
            if item.is_dir() and item.name.startswith(expert_id):
                found_dir = item
                break
        
        if found_dir:
            model_path = found_dir / "model.keras"
            scaler_path = found_dir / "scaler.json"
            if model_path.exists() and scaler_path.exists():
                expert_models.append(ModelPaths(id=expert_id, model=model_path, scaler=scaler_path))
            else:
                print(f"Uyarı: Uzman {expert_id} için model/scaler bulunamadı: {found_dir}")
        else:
            print(f"Uyarı: Uzman {expert_id} için klasör bulunamadı.")

    # CNN Modeli (Model 10) - Opsiyonel
    cnn_model = None
    cnn_model_dir = DATASETS_DIR / "10_cnn_manifest"
    if cnn_model_dir.exists():
        try:
            cnn_model_path = next(cnn_model_dir.glob("model.*"))
            if cnn_model_path.exists():
                cnn_model = ModelPaths(id="10", model=cnn_model_path, scaler=None)
            else:
                print("Uyarı: CNN modeli (Uzman 10) dosyası var ancak okunamıyor.")
        except StopIteration:
            print("Uyarı: CNN modeli (Uzman 10) bulunamadı. Bu adım atlanacak.")
    else:
        print("Uyarı: 10_cnn_manifest klasörü bulunamadı. CNN adımı atlanacak.")


    # Sentez Modeli
    synthesis_model_path = DATASETS_DIR / "synthesis_model.keras"
    synthesis_scaler_path = DATASETS_DIR / "synthesis_scaler.json"
    if not synthesis_model_path.exists() or not synthesis_scaler_path.exists():
        raise FileNotFoundError("Sentez modeli veya ölçekleyici bulunamadı.")
    synthesis_model = ModelPaths(id="synthesis", model=synthesis_model_path, scaler=synthesis_scaler_path)
    
    return expert_models, cnn_model, synthesis_model

def get_sample_data(candidate_id: str | None = None) -> pd.Series:
    """Ham veri setlerinden bir örnek alır."""
    kepler_df = pd.read_csv(RAW_DATA_DIR / "kepler.csv", comment="#", low_memory=False)
    kepler_df.rename(columns={"kepoi_name": "candidate_id"}, inplace=True)
    
    if candidate_id:
        sample = kepler_df[kepler_df["candidate_id"] == candidate_id]
        if sample.empty:
            raise ValueError(f"ID'li aday bulunamadı: {candidate_id}")
        return sample.iloc[0]
    
    # Rastgele bir "PLANET" veya "CONFIRMED" adayı seç
    confirmed_planets = kepler_df[kepler_df["koi_disposition"].isin(["CONFIRMED", "CANDIDATE"])]
    return confirmed_planets.sample(1, random_state=42).iloc[0]

def preprocess_sample_for_expert(sample: pd.Series, expert: ModelPaths, all_configs: dict) -> np.ndarray:
    """Tek bir örneği belirli bir uzman model için hazırlar."""
    
    # 1. Modelin eğitildiği özellik listesini doğrudan data.csv dosyasından al
    expert_data_path = expert.model.parent / "data.csv"
    expert_df_header = pd.read_csv(expert_data_path, nrows=1)
    
    # Sadece sayısal ve model tarafından kullanılan sütunları al
    numeric_cols = []
    for col in expert_df_header.columns:
        if pd.api.types.is_numeric_dtype(expert_df_header[col].dtype) and col not in ["disposition", "candidate_id"]:
            numeric_cols.append(col)

    # Medyan değerleri için tam konfigürasyon anahtarını bul
    full_config_key = next((key for key in all_configs['medians'] if key.startswith(expert.id)), None)
    if not full_config_key:
        raise KeyError(f"Config for expert {expert.id} not found in scale_params.json")

    feature_values = []
    
    kepler_feature_map = {
        "signal_to_noise": "koi_model_snr", "depth_ppm": "koi_depth", "duration_hr": "koi_duration",
        "period_days": "koi_period", "impact_parameter": "koi_impact", "planet_to_star_radius_ratio": "koi_ror",
        "a_over_rstar": "koi_dor", "star_radius_solar_radii": "koi_srad", "star_temp_k": "koi_steff",
        "planet_radius_earth_radii": "koi_prad", "equilibrium_temp_k": "koi_teq", "star_logg": "koi_slogg",
        "star_mass_solar_mass": "koi_smass", "star_metallicity_dex": "koi_smet", "star_density_g_cc": "koi_srho",
        "not_transit_like_flag": "koi_fpflag_nt", "stellar_eclipse_flag": "koi_fpflag_ss",
        "centroid_offset_flag": "koi_fpflag_co", "contamination_flag": "koi_fpflag_ec",
    }

    # 2. Referans listeye göre özellikleri doğru sırada oluştur
    for feature in numeric_cols:
        value = None
        if feature.startswith("cat__"):
            _, col, cat_value = feature.split("_", 2)
            # Örnek verimiz Kepler'den geldiği için sadece onu kontrol et
            value = 1.0 if col == "dataset" and cat_value == "Kepler" else 0.0
        else:
            col_name = kepler_feature_map.get(feature, feature)
            if col_name in sample and pd.notna(sample[col_name]):
                value = sample[col_name]

        if value is None:
            if feature in all_configs['medians'].get(full_config_key, {}):
                 value = all_configs['medians'][full_config_key][feature]
            else:
                 value = 0.0
        
        feature_values.append(value)

    # 3. Ölçekleme - Sıfıra bölme hatasına karşı güvenli hale getirildi
    with open(expert.scaler) as f:
        scaler_params = json.load(f)
    
    mean = np.array(scaler_params['mean'])
    scale = np.array(scaler_params['scale'])

    # scale dizisindeki sıfırları çok küçük bir sayıyla değiştirerek sıfıra bölmeyi önle
    scale[scale == 0] = 1e-9

    scaled_features = (np.array(feature_values) - mean) / scale
    
    # Olası kalan nan/inf değerlerini temizle
    scaled_features = np.nan_to_num(scaled_features)

    return scaled_features.reshape(1, -1)

def fold_and_plot_light_curve(sample: pd.Series, output_path: Path):
    """Işık eğrisini katlar ve bir grafik olarak kaydeder."""
    # Bu fonksiyon normalde ışık eğrisi verisini (zaman, akış) okur.
    # Burada ham verideki temel parametreleri kullanarak basitleştirilmiş bir çizim yapıyoruz.
    period = sample.get("koi_period", 1)
    duration_days = sample.get("koi_duration", 1) / 24.0
    depth = sample.get("koi_depth", 1000) / 1e6 # ppm'den orana

    phase = np.linspace(-0.5, 0.5, 500)
    flux = np.ones_like(phase)

    # Basit bir kutu modeli
    transit_width = (duration_days / period) / 2
    in_transit = (phase > -transit_width) & (phase < transit_width)
    flux[in_transit] = 1 - depth
    
    # Gürültü ekle
    flux += np.random.normal(0, 0.0001, size=flux.shape)

    plt.figure(figsize=(8, 6))
    plt.plot(phase, flux, '.', color='blue', markersize=3)
    plt.title(f"Folded Light Curve for {sample['candidate_id']}\n(Simplified Model)")
    plt.xlabel("Phase")
    plt.ylabel("Normalized Flux")
    plt.grid(True, alpha=0.3)
    plt.gca().invert_yaxis()
    
    # Çıktı klasörünü oluştur
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    print(f"✅ Işık eğrisi grafiği kaydedildi: {output_path}")
    return output_path

def preprocess_image_for_cnn(image_path: Path) -> np.ndarray:
    """Kaydedilmiş görüntüyü CNN modeli için hazırlar."""
    img = tf.keras.preprocessing.image.load_img(image_path, color_mode='grayscale', target_size=(128, 128))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)  # Create a batch
    return img_array / 255.0


def main():
    """Ana test ve görselleştirme fonksiyonu."""
    print("--- Modeller ve Konfigürasyonlar Yükleniyor ---")
    try:
        expert_models, cnn_model, synthesis_model = load_all_models()
        with open(DATASETS_DIR / "scale_params.json") as f:
            all_configs = json.load(f)
    except FileNotFoundError as e:
        print(f"Hata: Gerekli bir dosya bulunamadı. Lütfen önce eğitim betiklerini çalıştırın. Detay: {e}")
        return 1

    # Örnek veriyi al
    candidate_id = sys.argv[1] if len(sys.argv) > 1 else None
    try:
        sample = get_sample_data(candidate_id)
    except (ValueError, FileNotFoundError) as e:
        print(f"Hata: Örnek veri alınamadı. Detay: {e}")
        return 1

    print(f"\n--- Test Edilen Aday: {sample['candidate_id']} ---")
    print(f"Gerçek Durum: {sample['koi_disposition']}")

    # 1. Uzman tahminlerini yap (01-09)
    expert_predictions = {}
    for expert in expert_models:
        try:
            model = tf.keras.models.load_model(expert.model)
            features = preprocess_sample_for_expert(sample, expert, all_configs)
            prediction = model.predict(features, verbose=0)[0][0]
            expert_predictions[expert.id] = prediction
        except Exception as e:
            print(f"Hata: Uzman {expert.id} tahmini başarısız oldu. Detay: {e}")
            expert_predictions[expert.id] = 0.5 # Hata durumunda nötr tahmin

    # 2. CNN tahminini yap (10)
    if cnn_model:
        try:
            print("\n--- CNN Tahmini (Uzman 10) ---")
            image_path = fold_and_plot_light_curve(sample, OUTPUT_DIR / f"{sample['candidate_id']}_light_curve.png")
            cnn_input = preprocess_image_for_cnn(image_path)
            cnn_model_loaded = tf.keras.models.load_model(cnn_model.model)
            cnn_prediction = cnn_model_loaded.predict(cnn_input, verbose=0)[0][0]
            expert_predictions["10"] = cnn_prediction
        except Exception as e:
            print(f"Hata: CNN (10) tahmini başarısız oldu. Detay: {e}")
            expert_predictions["10"] = 0.5 # Hata durumunda nötr tahmin
    else:
        # CNN modeli bulunamadıysa, nötr bir tahminle devam et
        expert_predictions["10"] = 0.5

    # 3. Sentez tahminini yap
    # Sentez modeli 9 uzman girdisi bekliyor (CNN hariç).
    # Eksik uzmanların yerine nötr tahmin (0.5) koy.
    synthesis_input_list = [expert_predictions.get(f"{i:02d}", 0.5) for i in range(1, 10)]
    
    synthesis_input = np.array(synthesis_input_list).reshape(1, -1)

    with open(synthesis_model.scaler) as f:
        scaler_params = json.load(f)
    synthesis_scaler = StandardScaler()
    synthesis_scaler.mean_ = np.array(scaler_params['mean'])
    synthesis_scaler.scale_ = np.array(scaler_params['scale'])
    
    synthesis_input_scaled = synthesis_scaler.transform(synthesis_input)
    
    synthesis_model_loaded = tf.keras.models.load_model(synthesis_model.model)
    final_prediction = synthesis_model_loaded.predict(synthesis_input_scaled, verbose=0)[0][0]

    # 4. Sonuçları göster
    print("\n--- Tahmin Sonuçları (0 = FALSE_POSITIVE, 1 = PLANET) ---")
    for i in range(1, 11):
        expert_id_str = f"{i:02d}"
        pred = expert_predictions.get(expert_id_str, "N/A")
        if isinstance(pred, float):
            print(f"Uzman {expert_id_str}: {pred:.4f}")
        else:
            print(f"Uzman {expert_id_str}: {pred}")
            
    print("-" * 20)
    print(f"Sentez Modeli Final Tahmini: {final_prediction:.4f}")
    print(f"Final Karar: {'PLANET' if final_prediction > 0.5 else 'FALSE_POSITIVE'}")
    print("-" * 20)

    return 0

if __name__ == "__main__":
    sys.exit(main())
