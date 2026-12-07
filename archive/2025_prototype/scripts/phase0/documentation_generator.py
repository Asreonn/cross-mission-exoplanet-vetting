#!/usr/bin/env python3
from __future__ import annotations

import os
from typing import Dict


DATASETS_DIR = "datasets"


TITLES: Dict[str, str] = {
    "01_signal_quality": "Signal Quality",
    "02_fraud_detector": "Fraud Detector",
    "03_symmetry_inspector": "Symmetry Inspector",
    "04_clockwork_specialist": "Clockwork Specialist",
    "05_portrait_artist": "Portrait Artist",
    "06_star_analyst": "Star Analyst",
    "07_architect": "Architect",
    "08_data_source_reliability": "Data Source Reliability",
    "09_anomaly_detector": "Anomaly Detector",
    "10_cnn_manifest": "CNN Manifest",
}


def ensure_readme(ds_path: str, ds_name: str) -> None:
    import pandas as pd

    data_csv = os.path.join(ds_path, "data.csv")
    readme = os.path.join(ds_path, "README.md")
    if not os.path.isfile(data_csv):
        return
    try:
        df = pd.read_csv(data_csv, nrows=0)
        cols = list(df.columns)
    except Exception:
        cols = []
    title = TITLES.get(ds_name, ds_name)
    if os.path.isfile(readme):
        return
    content = []
    content.append(f"# {title}")
    content.append("")
    content.append("Bu klasör, ilgili uzman model için hazırlanan veri setini içerir.")
    if cols:
        content.append("")
        content.append("Sütunlar:")
        for c in cols:
            content.append(f"- {c}")
    content.append("")
    with open(readme, "w", encoding="utf-8") as f:
        f.write("\n".join(content))


def main() -> int:
    print("[Faz 0] Dataset README üretimi başlatılıyor…")
    if not os.path.isdir(DATASETS_DIR):
        print("HATA: datasets klasörü bulunamadı.")
        return 1
    made = 0
    for name in sorted(os.listdir(DATASETS_DIR)):
        ds_path = os.path.join(DATASETS_DIR, name)
        if not os.path.isdir(ds_path):
            continue
        before = os.path.isfile(os.path.join(ds_path, "README.md"))
        ensure_readme(ds_path, name)
        after = os.path.isfile(os.path.join(ds_path, "README.md"))
        if not before and after:
            made += 1
            print(f" - {name}: README.md oluşturuldu")
    print(f"[Faz 0] Tamamlandı. Oluşturulan README sayısı: {made}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
