#!/usr/bin/env python3.12
"""Query MAST product availability without downloading science files.

This script performs metadata queries only. It separates products that are "available
online" from those "missing locally" before large downloads.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import pandas as pd


PIPELINE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PIPELINE_DIR.parent
AVAILABILITY_PATH = REPO_ROOT / "raw_data" / "light_curves" / "external_diagnostic_availability.csv"
AGENT9_MANIFEST_PATH = (
    REPO_ROOT / "case_studies" / "case_08_transit_diagnostic_agent" / "results" / "agent9_manifest.csv"
)
OUTPUT_DIR = REPO_ROOT / "raw_data" / "light_curves"


MISSION_COLLECTIONS = {
    "Kepler": "Kepler",
    "K2": "K2",
    "TESS": "TESS",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--availability", type=Path, default=AVAILABILITY_PATH)
    parser.add_argument("--agent9-manifest", type=Path, default=AGENT9_MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--scope", choices=["missing-local", "all"], default="missing-local")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sleep", type=float, default=0.15, help="Delay between target queries.")
    parser.add_argument("--resume", action="store_true", help="Reuse existing output and skip completed rows.")
    return parser.parse_args()


def load_inputs(args: argparse.Namespace) -> pd.DataFrame:
    availability = pd.read_csv(args.availability)
    manifest_cols = ["row_index", "download_target", "campaign", "period_days", "duration_hours", "epoch_time"]
    manifest = pd.read_csv(args.agent9_manifest, usecols=lambda col: col in manifest_cols)
    df = availability.merge(manifest, on="row_index", how="left")
    if args.scope == "missing-local":
        df = df[df["needs_external_availability_query"].fillna(False).astype(bool)].copy()
    if args.limit is not None:
        df = df.head(args.limit).copy()
    return df


def mast_target_name(mission: str, host_star_id: object, fallback: object) -> str:
    host = str(host_star_id).strip()
    if host.endswith(".0"):
        host = host[:-2]
    if mission == "Kepler" and host.isdigit():
        return f"kplr{int(host):09d}"
    if mission == "K2" and host.isdigit():
        return f"ktwo{host}"
    if mission == "TESS" and host.isdigit():
        return host
    return str(fallback).strip()


def product_flags(products: pd.DataFrame) -> dict[str, Any]:
    if products.empty:
        return {
            "mast_has_products": False,
            "mast_product_count": 0,
            "mast_has_lightcurve": False,
            "mast_has_tpf": False,
            "mast_has_dv": False,
            "mast_product_kinds": "",
        }

    product_text = (
        products.get("productSubGroupDescription", pd.Series(dtype=object))
        .fillna("")
        .astype(str)
        .str.upper()
    )
    filename_text = (
        products.get("productFilename", pd.Series(dtype=object))
        .fillna("")
        .astype(str)
        .str.upper()
    )
    search_text = product_text + " " + filename_text
    descriptions = sorted(set(text for text in product_text if text))
    return {
        "mast_has_products": True,
        "mast_product_count": int(len(products)),
        "mast_has_lightcurve": bool(
            search_text.str.contains(r"\bLC\b|\bLLC\b|\bSLC\b|LIGHTCURVE|LIGHT CURVE|_LLC\.FITS|_SLC\.FITS", regex=True).any()
        ),
        "mast_has_tpf": bool(
            search_text.str.contains(r"\bTPF\b|TARGET PIXEL|LPD-TARG|SPD-TARG", regex=True).any()
        ),
        "mast_has_dv": bool(
            search_text.str.contains(r"\bDV|DVR|DVS|DVM|DVT|VALIDATION|_DVR\.|_DVS\.|_DVT\.", regex=True).any()
        ),
        "mast_product_kinds": ",".join(descriptions[:30]),
    }


def query_target(target: str, mission: str) -> dict[str, Any]:
    from astroquery.mast import Observations

    collection = MISSION_COLLECTIONS.get(mission)
    if not collection or not isinstance(target, str) or not target.strip():
        return {
            "mast_query_status": "skipped",
            "mast_query_error": "missing target or unsupported mission",
            **product_flags(pd.DataFrame()),
        }

    obs = Observations.query_criteria(
        target_name=target,
        obs_collection=collection,
    )
    if len(obs) == 0:
        return {
            "mast_query_status": "ok",
            "mast_observation_count": 0,
            **product_flags(pd.DataFrame()),
        }
    products = Observations.get_product_list(obs)
    flags = product_flags(products.to_pandas() if hasattr(products, "to_pandas") else pd.DataFrame(products))
    flags["mast_query_status"] = "ok"
    flags["mast_observation_count"] = int(len(obs))
    return flags


def availability_label(row: dict[str, Any]) -> str:
    if row.get("mast_query_status") != "ok":
        return "ambiguous"
    if row.get("mast_has_lightcurve") or row.get("mast_has_tpf") or row.get("mast_has_dv"):
        return "available"
    if row.get("mast_has_products"):
        return "ambiguous"
    return "missing"


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "mast_product_availability.csv"

    df = load_inputs(args)
    existing = pd.DataFrame()
    done_rows: set[int] = set()
    if args.resume and output_path.exists():
        existing = pd.read_csv(output_path)
        done_rows = set(pd.to_numeric(existing["row_index"], errors="coerce").dropna().astype(int))

    rows: list[dict[str, Any]] = []
    for index, item in enumerate(df.itertuples(index=False), start=1):
        if int(item.row_index) in done_rows:
            continue
        base = {
            "row_index": int(item.row_index),
            "source_mission": item.source_mission,
            "host_star_id": item.host_star_id,
            "candidate_name": item.candidate_name,
            "download_target": item.download_target,
        }
        try:
            target_name = mast_target_name(str(item.source_mission), item.host_star_id, item.download_target)
            result = query_target(target_name, str(item.source_mission))
            result["mast_query_target"] = target_name
        except Exception as exc:  # pragma: no cover - network script should continue.
            result = {
                "mast_query_status": "error",
                "mast_query_error": f"{type(exc).__name__}: {exc}",
                **product_flags(pd.DataFrame()),
            }
        result["mast_availability_label"] = availability_label(result)
        rows.append({**base, **result})
        if index % 25 == 0:
            merged = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
            merged.to_csv(output_path, index=False)
            print(f"Saved partial MAST availability: {output_path} rows={len(merged)}", flush=True)
        if args.sleep > 0:
            time.sleep(args.sleep)

    merged = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
    merged.to_csv(output_path, index=False)
    print(f"Saved MAST availability: {output_path} rows={len(merged)}")
    if not merged.empty:
        summary = (
            merged.groupby(["source_mission", "mast_availability_label"], dropna=False)
            .size()
            .reset_index(name="rows")
        )
        summary_path = args.output_dir / "mast_product_availability_summary.csv"
        summary.to_csv(summary_path, index=False)
        print(summary.to_string(index=False))
        print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
