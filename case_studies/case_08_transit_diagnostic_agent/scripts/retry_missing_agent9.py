import pandas as pd
from pathlib import Path
import subprocess

manifest_path = "case_studies/case_08_transit_diagnostic_agent/results/agent9_manifest.csv"
out_dir = Path("raw_data/light_curves/agent9/views")
df = pd.read_csv(manifest_path)
df = df[df["has_agent9_seed"] == True]

missing = []
for _, row in df.iterrows():
    expected = out_dir / f"row_{int(row['row_index']):06d}_{row['source_mission']}_{row['host_star_id']}.npz"
    if not expected.exists():
        missing.append(row)

missing_df = pd.DataFrame(missing)
print(f"Found {len(missing_df)} missing rows.")

if len(missing_df) > 0:
    tmp_manifest = "case_studies/case_08_transit_diagnostic_agent/results/agent9_manifest_missing_retry.csv"
    missing_df.to_csv(tmp_manifest, index=False)
    
    print("Running download script on missing rows...")
    subprocess.run([
        "python3.12", "case_studies/case_08_transit_diagnostic_agent/scripts/download_agent9_light_curves.py",
        "--manifest", tmp_manifest,
        "--mission", "all",
        "--max-candidates", str(len(missing_df) + 1),
        "--start-index", "0"
    ])
