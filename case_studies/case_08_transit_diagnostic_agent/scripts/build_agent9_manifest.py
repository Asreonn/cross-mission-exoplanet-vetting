#!/usr/bin/env python3.12
"""Build the Agent 9 light-curve download/training manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def find_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "processed_data").is_dir() and (parent / "raw_data").is_dir():
            return parent
    raise RuntimeError("Repository root could not be located.")


def read_csv_fallback(path: Path, **kwargs) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8", "latin1"):
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False, **kwargs)
        except Exception as exc:  # pragma: no cover - diagnostic fallback
            last_error = exc
    raise RuntimeError(f"Could not read {path}: {last_error}")


def norm_id(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def kepler_lookup(raw_dir: Path) -> pd.DataFrame:
    path = raw_dir / "kepler.csv"
    cols = [
        "kepid",
        "kepoi_name",
        "koi_time0bk",
        "koi_time0",
        "koi_period",
        "koi_duration",
        "koi_num_transits",
        "koi_model_snr",
    ]
    raw = read_csv_fallback(path, comment="#", usecols=lambda col: col in cols)
    raw["host_star_id"] = raw["kepid"].map(norm_id)
    raw = raw.rename(
        columns={
            "kepoi_name": "candidate_name",
            "koi_time0bk": "epoch_time",
            "koi_time0": "epoch_bjd",
            "koi_period": "raw_period_days",
            "koi_duration": "raw_duration_hours",
            "koi_num_transits": "raw_num_transits",
            "koi_model_snr": "raw_snr",
        }
    )
    raw["epoch_format"] = "BKJD"
    raw["download_target"] = "KIC " + raw["host_star_id"]
    return raw.drop_duplicates(["host_star_id", "raw_period_days", "raw_duration_hours"])


def tess_lookup(raw_dir: Path) -> pd.DataFrame:
    path = raw_dir / "tess.csv"
    cols = ["tid", "toi", "pl_tranmid", "pl_orbper", "pl_trandurh", "pl_trandep"]
    raw = read_csv_fallback(path, comment="#", usecols=lambda col: col in cols)
    raw["host_star_id"] = raw["tid"].map(norm_id)
    raw = raw.rename(
        columns={
            "toi": "candidate_name",
            "pl_tranmid": "epoch_time",
            "pl_orbper": "raw_period_days",
            "pl_trandurh": "raw_duration_hours",
            "pl_trandep": "raw_depth_ppm",
        }
    )
    raw["epoch_format"] = "BJD_OR_BTJD"
    raw["download_target"] = "TIC " + raw["host_star_id"]
    return raw.drop_duplicates(["host_star_id", "raw_period_days", "raw_duration_hours"])


def k2_lookup(raw_dir: Path) -> pd.DataFrame:
    path = raw_dir / "k2pandc.csv"
    cols = [
        "epic_hostname",
        "epic_candname",
        "k2_name",
        "pl_name",
        "pl_tranmid",
        "pl_orbper",
        "pl_trandur",
        "pl_trandep",
        "k2_campaigns",
    ]
    raw = read_csv_fallback(path, usecols=lambda col: col in cols)
    raw["host_star_id"] = raw["epic_hostname"].map(norm_id).str.extract(r"(\d+)", expand=False).fillna("")
    raw = raw.rename(
        columns={
            "pl_name": "candidate_name",
            "pl_tranmid": "epoch_time",
            "pl_orbper": "raw_period_days",
            "pl_trandur": "raw_duration_hours",
            "pl_trandep": "raw_depth_ppm",
            "k2_campaigns": "campaign",
        }
    )
    raw["candidate_name"] = raw["candidate_name"].fillna(raw.get("epic_candname")).fillna(raw.get("k2_name"))
    raw["epoch_format"] = "BJD"
    raw["download_target"] = "EPIC " + raw["host_star_id"]
    return raw.drop_duplicates(["host_star_id", "raw_period_days", "raw_duration_hours", "epoch_time"])


def nearest_match(base: pd.DataFrame, lookup: pd.DataFrame, mission: str) -> pd.DataFrame:
    mission_base = base[base["source_mission"] == mission].copy()
    merged = mission_base.merge(lookup, on="host_star_id", how="left", suffixes=("", "_raw"))
    period = numeric(merged["period"])
    raw_period = numeric(merged["raw_period_days"])
    merged["period_delta"] = (period - raw_period).abs()
    merged["duration_delta"] = (numeric(merged["duration"]) - numeric(merged["raw_duration_hours"])).abs()
    period_tolerance = np.maximum(period.abs() * 0.01, 0.02)
    merged["usable_epoch_match"] = (
        numeric(merged["epoch_time"]).notna()
        & raw_period.notna()
        & (merged["period_delta"] <= period_tolerance)
    )
    merged = merged.sort_values(
        ["row_index", "usable_epoch_match", "period_delta", "duration_delta"],
        ascending=[True, False, True, True],
        na_position="last",
    )
    return merged.drop_duplicates("row_index", keep="first")


def build_manifest(repo_root: Path) -> pd.DataFrame:
    processed = pd.read_csv(
        repo_root / "processed_data" / "phase3_final.csv",
        dtype={"host_star_id": str},
        usecols=["host_star_id", "source_mission", "period", "duration", "target"],
    ).reset_index(names="row_index")
    processed["host_star_id"] = processed["host_star_id"].map(norm_id)

    raw_dir = repo_root / "raw_data"
    parts = [
        nearest_match(processed, kepler_lookup(raw_dir), "Kepler"),
        nearest_match(processed, tess_lookup(raw_dir), "TESS"),
        nearest_match(processed, k2_lookup(raw_dir), "K2"),
    ]
    manifest = pd.concat(parts, ignore_index=True)
    manifest["period_days"] = numeric(manifest["raw_period_days"]).fillna(numeric(manifest["period"]))
    manifest["duration_hours"] = numeric(manifest["raw_duration_hours"]).fillna(numeric(manifest["duration"]))
    manifest["epoch_time"] = numeric(manifest["epoch_time"])
    manifest["target"] = manifest["target"].astype(int)
    manifest["has_agent9_seed"] = (
        manifest["download_target"].notna()
        & manifest["period_days"].notna()
        & manifest["duration_hours"].notna()
        & manifest["epoch_time"].notna()
    )
    cols = [
        "row_index",
        "host_star_id",
        "source_mission",
        "candidate_name",
        "download_target",
        "period_days",
        "duration_hours",
        "epoch_time",
        "epoch_format",
        "campaign",
        "target",
        "has_agent9_seed",
        "raw_num_transits",
        "raw_snr",
        "raw_depth_ppm",
    ]
    for col in cols:
        if col not in manifest.columns:
            manifest[col] = np.nan
    return manifest[cols].sort_values("row_index")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="case_studies/case_08_transit_diagnostic_agent/results/agent9_manifest.csv")
    args = parser.parse_args()

    repo_root = find_repo_root()
    out_path = repo_root / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)

    manifest = build_manifest(repo_root)
    manifest.to_csv(out_path, index=False)
    coverage = manifest.groupby("source_mission")["has_agent9_seed"].agg(["sum", "count"])
    print(f"Saved Agent 9 manifest: {out_path}")
    print(coverage.to_string())


if __name__ == "__main__":
    main()
