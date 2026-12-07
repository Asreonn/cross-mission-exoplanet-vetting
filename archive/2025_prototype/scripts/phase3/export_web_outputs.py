#!/usr/bin/env python3
from __future__ import annotations

"""
Build static web data for the client-only site (no API required).

Outputs under web_client/data/:
- metadata.json: per-expert feature lists (used to render form fields)
- samples.json: merged sample records for quick fill (random subset)
- synthesis_data.json: expert probabilities and simple final score per candidate

Join key preference order: candidate_id > kepid > kepoi_name (stringified).
"""

import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = ROOT / "datasets"
WEB_DATA_DIR = ROOT / "web_client" / "data"


def pick_join_id(df: pd.DataFrame) -> str:
    if 'candidate_id' in df.columns:
        return 'candidate_id'
    if 'kepid' in df.columns:
        return 'kepid'
    if 'kepoi_name' in df.columns:
        return 'kepoi_name'
    raise KeyError("No suitable ID column found (candidate_id/kepid/kepoi_name)")


def derive_expert_features() -> Dict[str, List[str]]:
    expert_features: Dict[str, List[str]] = {}
    for data_path in sorted(DATASETS_DIR.glob("0[1-9]_*/*")):
        if data_path.name != 'data.csv':
            continue
        expert_key = data_path.parent.name
        df = pd.read_csv(data_path, low_memory=False)
        X = df.select_dtypes(include=[np.number]).copy()
        for col in ("disposition", "dataset", "candidate_id", "row_id"):
            if col in X.columns:
                X.drop(columns=[col], inplace=True)
        expert_features[expert_key] = list(X.columns)
    if not expert_features:
        raise RuntimeError("No expert data.csv files found to derive features")
    return expert_features


def build_samples(n_samples: int = 25, required_features: Dict[str, List[str]] | None = None) -> List[dict]:
    base_path = DATASETS_DIR / "01_signal_quality" / "data.csv"
    if not base_path.exists():
        # Fallback to the first available expert
        all_csvs = sorted(DATASETS_DIR.glob("0[1-9]_*/*/data.csv"))
        if not all_csvs:
            raise FileNotFoundError("No data.csv found under datasets/0N_*/")
        base_path = all_csvs[0]

    base_df = pd.read_csv(base_path, low_memory=False)
    id_col = pick_join_id(base_df)
    base_df = base_df.copy()
    base_df["join_id"] = base_df[id_col].astype(str)

    # Sample candidates deterministically for reproducibility
    if len(base_df) > n_samples:
        base_df = base_df.sample(n=n_samples, random_state=42)

    # Collect all expert files
    all_data_files = list(DATASETS_DIR.glob("0[1-9]_*/*/data.csv"))

    merged: List[dict] = []
    # Build a unified required feature set across all experts
    unified_features: List[str] = []
    if required_features:
        seen = set()
        for feats in required_features.values():
            for f in feats:
                if f not in seen:
                    seen.add(f)
                    unified_features.append(f)
    for _, row in base_df.iterrows():
        join_id = row["join_id"]
        merged_row = {
            "candidate_id": str(row.get("candidate_id", join_id)),
            "ground_truth": row.get("disposition", "UNKNOWN"),
        }
        for p in all_data_files:
            try:
                df = pd.read_csv(p, low_memory=False)
                if 'candidate_id' in df.columns:
                    df["search_id"] = df['candidate_id'].astype(str)
                elif 'kepid' in df.columns:
                    df["search_id"] = df['kepid'].astype(str)
                elif 'kepoi_name' in df.columns:
                    df["search_id"] = df['kepoi_name'].astype(str)
                else:
                    continue
                m = df[df['search_id'] == join_id]
                if not m.empty:
                    merged_row.update(m.iloc[0].to_dict())
            except Exception:
                continue
        # Ensure all expected features exist; fill missing with 0.0 for demo readiness
        for feat in unified_features:
            if feat not in merged_row:
                merged_row[feat] = 0.0
        merged.append(merged_row)
    return merged


def load_synthesis() -> pd.DataFrame:
    synth_path = DATASETS_DIR / "synthesis_data.csv"
    if not synth_path.exists():
        raise FileNotFoundError("datasets/synthesis_data.csv not found")
    df = pd.read_csv(synth_path, low_memory=False)
    # Normalize ID column name
    if 'candidate_id' not in df.columns:
        id_col = pick_join_id(df)
        df = df.rename(columns={id_col: 'candidate_id'})
    # Compute a simple final score as the mean of expert proba columns
    proba_cols = [c for c in df.columns if c.startswith('expert_') and c.endswith('_proba')]
    if proba_cols:
        df['final_score'] = df[proba_cols].mean(axis=1)
    else:
        df['final_score'] = 0.5
    return df[['candidate_id', 'disposition', *[c for c in df.columns if c.startswith('expert_') and c.endswith('_proba')], 'final_score']]


def main() -> int:
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Deriving expert feature metadata...")
    metadata = {"expert_features": derive_expert_features()}
    (WEB_DATA_DIR / "metadata.json").write_text(json.dumps(metadata), encoding='utf-8')

    print("Building merged sample records...")
    samples = build_samples(n_samples=50, required_features=metadata["expert_features"])
    (WEB_DATA_DIR / "samples.json").write_text(json.dumps(samples), encoding='utf-8')

    print("Exporting synthesis probabilities...")
    synthesis_df = load_synthesis()
    (WEB_DATA_DIR / "synthesis_data.json").write_text(synthesis_df.to_json(orient='records'), encoding='utf-8')

    print("Static web data generated under web_client/data/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


