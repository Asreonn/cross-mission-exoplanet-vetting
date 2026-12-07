#!/usr/bin/env python3.12
"""Download missing MAST products for ExoMiner-style diagnostics.

The script is resumable and writes a manifest before/while downloading. By
default it downloads light-curve products only for rows missing local raw FITS.
Use --include-tpf and --include-dv for heavier follow-up product classes.
"""

from __future__ import annotations

import argparse
import json
import re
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
OUTPUT_ROOT = REPO_ROOT / "raw_data" / "light_curves" / "mast_downloads"

MISSION_COLLECTIONS = {
    "Kepler": "Kepler",
    "K2": "K2",
    "TESS": "TESS",
}

LC_PATTERNS = [r"\bLC\b", r"\bLLC\b", r"LIGHTCURVE", r"LIGHT CURVE", r"_LLC\.FITS"]
TPF_PATTERNS = [r"\bTPF\b", r"TARGET PIXEL", r"LPD-TARG", r"SPD-TARG", r"TPF_"]
DV_PATTERNS = [r"\bDV\b", r"\bDVR\b", r"\bDVS\b", r"\bDVM\b", r"\bDVT\b", r"VALIDATION", r"_DVR\.", r"_DVS\.", r"_DVT\."]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--availability", type=Path, default=AVAILABILITY_PATH)
    parser.add_argument("--agent9-manifest", type=Path, default=AGENT9_MANIFEST_PATH)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--scope", choices=["missing-local", "all"], default="missing-local")
    parser.add_argument("--missions", default="Kepler,K2,TESS")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--include-tpf", action="store_true")
    parser.add_argument("--include-dv", action="store_true")
    parser.add_argument("--download", action="store_true", help="Actually download products. Without this, manifest only.")
    parser.add_argument("--sleep", type=float, default=0.1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-products-per-row", type=int, default=None)
    parser.add_argument(
        "--no-dedupe-hosts",
        action="store_true",
        help="Do not collapse duplicate mission/host rows. Default avoids repeated downloads for multi-candidate systems.",
    )
    return parser.parse_args()


def load_inputs(args: argparse.Namespace) -> pd.DataFrame:
    availability = pd.read_csv(args.availability)
    manifest_cols = ["row_index", "download_target", "campaign", "period_days", "duration_hours", "epoch_time"]
    manifest = pd.read_csv(args.agent9_manifest, usecols=lambda col: col in manifest_cols)
    df = availability.merge(manifest, on="row_index", how="left")
    missions = {item.strip() for item in args.missions.split(",") if item.strip()}
    df = df[df["source_mission"].isin(missions)].copy()
    if args.scope == "missing-local":
        df = df[df["needs_external_availability_query"].fillna(False).astype(bool)].copy()
    if not args.no_dedupe_hosts:
        df = df.sort_values("row_index").drop_duplicates(["source_mission", "host_star_id"], keep="first")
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


def product_subgroup(products: pd.DataFrame) -> pd.Series:
    return products.get("productSubGroupDescription", pd.Series(dtype=object)).fillna("").astype(str).str.upper()


def product_search_text(products: pd.DataFrame) -> pd.Series:
    subgroup = product_subgroup(products)
    filename = products.get("productFilename", pd.Series(dtype=object)).fillna("").astype(str).str.upper()
    return subgroup + " " + filename


def product_size_mb(products: pd.DataFrame) -> float:
    if "size" not in products.columns:
        return 0.0
    size = pd.to_numeric(products["size"], errors="coerce").fillna(0.0)
    return float(size.sum() / (1024 * 1024))


def matches_any(text: pd.Series, patterns: list[str]) -> pd.Series:
    mask = pd.Series(False, index=text.index)
    for pattern in patterns:
        mask = mask | text.str.contains(pattern, regex=True)
    return mask


def filter_products(products_table: Any, products: pd.DataFrame, include_tpf: bool, include_dv: bool) -> tuple[Any, pd.DataFrame]:
    if products.empty:
        return products_table[:0], products
    text = product_search_text(products)
    mask = matches_any(text, LC_PATTERNS)
    if include_tpf:
        mask = mask | matches_any(text, TPF_PATTERNS)
    if include_dv:
        mask = mask | matches_any(text, DV_PATTERNS)
    if "productType" in products.columns:
        product_type = products["productType"].fillna("").astype(str).str.upper()
        mask = mask & product_type.isin(["SCIENCE", "INFO", "AUXILIARY"])
    out = products[mask].copy()
    if "productFilename" in out.columns:
        out = out.drop_duplicates("productFilename")
    if "dataURI" not in out.columns:
        return products_table[:0], out
    selected_uris = list(out["dataURI"].astype(str))
    selected_uri_set = set(selected_uris)
    table_mask = [str(uri) in selected_uri_set for uri in products_table["dataURI"]]
    selected_table = products_table[table_mask]
    return selected_table, out


def query_products(target: str, mission: str) -> tuple[Any, pd.DataFrame, int]:
    from astroquery.mast import Observations

    collection = MISSION_COLLECTIONS.get(mission)
    if not collection:
        return None, pd.DataFrame(), 0
    obs = Observations.query_criteria(target_name=target, obs_collection=collection)
    if len(obs) == 0:
        return None, pd.DataFrame(), 0
    products = Observations.get_product_list(obs)
    if hasattr(products, "to_pandas"):
        return products, products.to_pandas(), int(len(obs))
    return products, pd.DataFrame(products), int(len(obs))


def safe_target_dir(target: object, row_index: int) -> str:
    text = str(target).strip() or f"row_{row_index}"
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return f"row_{row_index:05d}_{text}"


def download_products(products: Any, output_dir: Path) -> dict[str, Any]:
    from astroquery.mast import Observations

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = Observations.download_products(
        products,
        download_dir=str(output_dir),
        cache=True,
    )
    if hasattr(manifest, "to_pandas"):
        df = manifest.to_pandas()
    else:
        df = pd.DataFrame(manifest)
    return {
        "downloaded_rows": int(len(df)),
        "local_paths": ";".join(str(path) for path in df.get("Local Path", pd.Series(dtype=object)).dropna()),
        "download_statuses": ";".join(str(status) for status in df.get("Status", pd.Series(dtype=object)).dropna()),
    }


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_root / "missing_mast_download_manifest.csv"
    summary_path = args.output_root / "missing_mast_download_summary.json"

    existing = pd.DataFrame()
    done: set[int] = set()
    if args.resume and manifest_path.exists():
        existing = pd.read_csv(manifest_path)
        if args.download:
            downloaded = pd.to_numeric(
                existing["downloaded_rows"] if "downloaded_rows" in existing else pd.Series(0, index=existing.index),
                errors="coerce",
            ).fillna(0)
            selected = pd.to_numeric(
                existing["selected_product_count"] if "selected_product_count" in existing else pd.Series(0, index=existing.index),
                errors="coerce",
            ).fillna(0)
            requested = (
                existing["download_requested"] if "download_requested" in existing else pd.Series(False, index=existing.index)
            ).fillna(False).astype(bool)
            complete = existing[requested & ((downloaded > 0) | (selected == 0))]
        else:
            complete = existing[existing.get("query_status", "").astype(str).isin(["ok", "error", "skipped"])]
        done = set(pd.to_numeric(complete["row_index"], errors="coerce").dropna().astype(int))

    rows: list[dict[str, Any]] = []
    df = load_inputs(args)
    for index, item in enumerate(df.itertuples(index=False), start=1):
        if int(item.row_index) in done:
            continue
        row: dict[str, Any] = {
            "row_index": int(item.row_index),
            "source_mission": item.source_mission,
            "host_star_id": item.host_star_id,
            "candidate_name": item.candidate_name,
            "download_target": item.download_target,
            "mast_query_target": mast_target_name(str(item.source_mission), item.host_star_id, item.download_target),
            "query_status": "pending",
            "download_requested": bool(args.download),
        }
        try:
            products_table, products, obs_count = query_products(str(row["mast_query_target"]), str(item.source_mission))
            if products_table is None:
                selected_table, selected = None, products
            else:
                selected_table, selected = filter_products(products_table, products, args.include_tpf, args.include_dv)
            if args.max_products_per_row is not None:
                selected = selected.head(args.max_products_per_row).copy()
                if selected_table is not None and "dataURI" in selected.columns:
                    selected_uri_set = set(selected["dataURI"].astype(str))
                    selected_table = selected_table[[str(uri) in selected_uri_set for uri in selected_table["dataURI"]]]
            row.update(
                {
                    "query_status": "ok",
                    "observation_count": obs_count,
                    "all_product_count": int(len(products)),
                    "selected_product_count": int(len(selected)),
                    "selected_size_mb": round(product_size_mb(selected), 3),
                    "selected_product_kinds": ",".join(sorted(set(product_subgroup(selected))))[:1000],
                }
            )
            if args.download and not selected.empty and selected_table is not None:
                out_dir = args.output_root / str(item.source_mission) / safe_target_dir(item.download_target, int(item.row_index))
                row.update(download_products(selected_table, out_dir))
        except Exception as exc:  # pragma: no cover - network script should continue.
            row.update(
                {
                    "query_status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "observation_count": 0,
                    "all_product_count": 0,
                    "selected_product_count": 0,
                    "selected_size_mb": 0.0,
                }
            )
        rows.append(row)
        if index % 10 == 0:
            merged = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
            merged.to_csv(manifest_path, index=False)
            print(f"Saved partial manifest: {manifest_path} rows={len(merged)}", flush=True)
        if args.sleep > 0:
            time.sleep(args.sleep)

    merged = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
    merged.to_csv(manifest_path, index=False)
    summary = {
        "rows": int(len(merged)),
        "download": bool(args.download),
        "include_tpf": bool(args.include_tpf),
        "include_dv": bool(args.include_dv),
        "selected_product_count": int(pd.to_numeric(merged.get("selected_product_count", 0), errors="coerce").fillna(0).sum()),
        "selected_size_mb": float(pd.to_numeric(merged.get("selected_size_mb", 0), errors="coerce").fillna(0).sum()),
        "by_mission": merged.groupby("source_mission", dropna=False).size().to_dict() if not merged.empty else {},
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved manifest: {manifest_path}")
    print(f"Saved summary: {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
