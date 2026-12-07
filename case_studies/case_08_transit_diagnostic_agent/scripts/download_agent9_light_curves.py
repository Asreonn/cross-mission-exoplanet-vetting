#!/usr/bin/env python3.12
"""Download and featurize real light curves for Agent 9."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


GLOBAL_BINS = 201
LOCAL_BINS = 61


def find_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "processed_data").is_dir() and (parent / "raw_data").is_dir():
            return parent
    raise RuntimeError("Repository root could not be located.")


def require_lightkurve():
    try:
        import lightkurve as lk
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Agent 9 real light-curve download requires lightkurve/astropy/astroquery.\n"
            "Install with: python3.12 -m pip install --user lightkurve astropy astroquery"
        ) from exc
    return lk


def clean_lightkurve_cache(row: pd.Series) -> int:
    """Remove cached MAST files for one target after a corrupt FITS error."""
    host = str(row["host_star_id"]).strip().removesuffix(".0")
    mission = str(row["source_mission"])
    if mission == "Kepler":
        pattern = f"kplr{host.zfill(9)}_*"
    elif mission == "TESS":
        pattern = f"tess*{host}*"
    else:
        return 0
    root = Path.home() / ".lightkurve" / "cache" / "mastDownload" / mission
    if not root.exists():
        return 0
    removed = 0
    for path in root.glob(pattern):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
            removed += 1
        elif path.exists():
            path.unlink(missing_ok=True)
            removed += 1
    return removed


def normalize_epoch(epoch: float, mission: str, time_values: np.ndarray) -> float:
    if not np.isfinite(epoch):
        return epoch
    median_time = float(np.nanmedian(time_values))
    if epoch > 2_400_000 and median_time < 100_000:
        if mission in {"Kepler", "K2"}:
            return epoch - 2_454_833.0
        if mission == "TESS":
            return epoch - 2_457_000.0
    return epoch


def phase_fold(time_values: np.ndarray, period_days: float, epoch_time: float) -> np.ndarray:
    return ((time_values - epoch_time + 0.5 * period_days) % period_days) / period_days - 0.5


def robust_flux(time_values: np.ndarray, flux_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = np.isfinite(time_values) & np.isfinite(flux_values)
    time_values = time_values[mask]
    flux_values = flux_values[mask]
    if len(flux_values) == 0:
        return time_values, flux_values
    median = np.nanmedian(flux_values)
    if not np.isfinite(median) or median == 0:
        median = 1.0
    flux_values = flux_values / median
    lo, hi = np.nanpercentile(flux_values, [1, 99])
    return time_values, np.clip(flux_values, lo, hi)


def binned_view(phase: np.ndarray, flux: np.ndarray, low: float, high: float, bins: int) -> np.ndarray:
    edges = np.linspace(low, high, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    out = np.full(bins, np.nan, dtype="float32")
    which = np.digitize(phase, edges) - 1
    for idx in range(bins):
        values = flux[which == idx]
        if len(values):
            out[idx] = float(np.nanmedian(values))
    if np.isnan(out).all():
        return np.ones(bins, dtype="float32")
    valid = np.isfinite(out)
    out[~valid] = np.interp(centers[~valid], centers[valid], out[valid])
    return out.astype("float32")


def local_window(period_days: float, duration_hours: float) -> float:
    duration_phase = max((duration_hours / 24.0) / max(period_days, 1e-6), 0.005)
    return float(np.clip(duration_phase * 4.0, 0.035, 0.16))


def diagnostic_scalars(
    phase: np.ndarray,
    flux: np.ndarray,
    time_values: np.ndarray,
    period_days: float,
    duration_hours: float,
) -> np.ndarray:
    window = local_window(period_days, duration_hours)
    primary = flux[np.abs(phase) <= window]
    continuum = flux[(np.abs(phase) > window * 2) & (np.abs(phase) < 0.35)]
    baseline = float(np.nanmedian(continuum)) if len(continuum) else 1.0
    primary_depth = max(0.0, baseline - float(np.nanmedian(primary))) if len(primary) else 0.0

    secondary_phase = ((phase - 0.5 + 0.5) % 1.0) - 0.5
    secondary = flux[np.abs(secondary_phase) <= window]
    secondary_depth = max(0.0, baseline - float(np.nanmedian(secondary))) if len(secondary) else 0.0

    transit_number = np.floor((time_values - np.nanmin(time_values)) / max(period_days, 1e-6)).astype(int)
    odd = flux[(np.abs(phase) <= window) & (transit_number % 2 == 1)]
    even = flux[(np.abs(phase) <= window) & (transit_number % 2 == 0)]
    odd_even_delta = 0.0
    if len(odd) and len(even):
        odd_even_delta = abs(float(np.nanmedian(odd)) - float(np.nanmedian(even))) / max(primary_depth, 1e-6)

    return np.array(
        [
            odd_even_delta,
            secondary_depth / max(primary_depth, 1e-6),
            primary_depth,
            len(primary),
        ],
        dtype="float32",
    )


def create_views(time_values: np.ndarray, flux_values: np.ndarray, row: pd.Series) -> dict[str, np.ndarray]:
    time_values, flux_values = robust_flux(time_values, flux_values)
    if len(time_values) < 50:
        raise ValueError("too few finite light-curve points")

    period_days = float(row["period_days"])
    duration_hours = float(row["duration_hours"])
    epoch_time = normalize_epoch(float(row["epoch_time"]), str(row["source_mission"]), time_values)
    phase = phase_fold(time_values, period_days, epoch_time)
    window = local_window(period_days, duration_hours)
    secondary_phase = ((phase - 0.5 + 0.5) % 1.0) - 0.5

    return {
        "global_flux": binned_view(phase, flux_values, -0.5, 0.5, GLOBAL_BINS),
        "local_flux": binned_view(phase, flux_values, -window, window, LOCAL_BINS),
        "secondary_flux": binned_view(secondary_phase, flux_values, -window, window, LOCAL_BINS),
        "diagnostic_scalars": diagnostic_scalars(phase, flux_values, time_values, period_days, duration_hours),
    }


def download_one(lk: Any, row: pd.Series, author: str | None, cadence: str | None, cache: dict[str, tuple[np.ndarray, np.ndarray]]):
    if cadence is None and str(row["source_mission"]) == "Kepler":
        cadence = "long"
    cache_key = f"{row['source_mission']}::{row['download_target']}::{author or ''}::{cadence or ''}"
    if cache_key in cache:
        return cache[cache_key]
    search = lk.search_lightcurve(str(row["download_target"]), mission=str(row["source_mission"]), author=author, cadence=cadence)
    search = prefer_supported_products(search, str(row["source_mission"]), author)
    if len(search) == 0:
        raise ValueError("no lightcurve search result")
    collection = search.download_all()
    if collection is None or len(collection) == 0:
        raise ValueError("download returned no light curves")
    lc = collection.stitch().remove_nans().normalize()
    time_values = np.asarray(lc.time.value, dtype=float)
    flux_values = np.asarray(lc.flux.value, dtype=float)
    cache[cache_key] = (time_values, flux_values)
    return time_values, flux_values


def prefer_supported_products(search: Any, mission: str, author: str | None):
    """Use one supported product family instead of mixing incompatible HLSPs."""
    if author is not None or len(search) == 0 or not hasattr(search, "table"):
        return search
    table = search.table
    names = set(getattr(table, "colnames", []))
    if "provenance_name" not in names:
        return search

    if mission == "K2":
        priorities = ["K2", "EVEREST", "K2SFF"]
    elif mission == "TESS":
        priorities = ["SPOC", "TESS-SPOC", "QLP"]
    elif mission == "Kepler":
        priorities = ["Kepler"]
    else:
        return search

    provenance = [str(value).upper() for value in table["provenance_name"]]
    for item in priorities:
        mask = [value == item.upper() for value in provenance]
        if any(mask):
            return search[mask]
    supported = {item.upper() for item in priorities}
    supported_mask = [value in supported for value in provenance]
    if any(supported_mask):
        return search[supported_mask]
    return search[[False] * len(search)]


def download_one_with_retry(
    lk: Any,
    row: pd.Series,
    author: str | None,
    cadence: str | None,
    cache: dict[str, tuple[np.ndarray, np.ndarray]],
):
    last_exc: Exception | None = None
    for attempt in range(1, 4):
        try:
            return download_one(lk, row, author, cadence, cache)
        except Exception as exc:
            last_exc = exc
            removed = clean_lightkurve_cache(row)
            if removed:
                print(
                    f"CLEANED_CACHE target={row['download_target']} removed_entries={removed}",
                    flush=True,
                )
            if attempt < 3:
                wait_seconds = attempt * 5
                print(
                    f"RETRY target={row['download_target']} attempt={attempt + 1}/3 "
                    f"after={type(exc).__name__}: {exc}",
                    flush=True,
                )
                time.sleep(wait_seconds)
                continue
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("download retry loop failed unexpectedly")


def save_npz(out_dir: Path, row: pd.Series, views: dict[str, np.ndarray]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"row_{int(row['row_index']):06d}_{row['source_mission']}_{row['host_star_id']}.npz"
    np.savez_compressed(
        path,
        row_index=int(row["row_index"]),
        host_star_id=str(row["host_star_id"]),
        source_mission=str(row["source_mission"]),
        target=int(row["target"]),
        period_days=float(row["period_days"]),
        duration_hours=float(row["duration_hours"]),
        epoch_time=float(row["epoch_time"]),
        **views,
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="case_studies/case_08_transit_diagnostic_agent/results/agent9_manifest.csv")
    parser.add_argument("--output-dir", default="raw_data/light_curves/agent9/views")
    parser.add_argument("--status", default="case_studies/case_08_transit_diagnostic_agent/results/agent9_download_status.csv")
    parser.add_argument("--mission", choices=["Kepler", "K2", "TESS", "all"], default="Kepler")
    parser.add_argument("--max-candidates", type=int, default=25)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--author", default=None)
    parser.add_argument("--cadence", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    lk = require_lightkurve()
    repo_root = find_repo_root()
    manifest = pd.read_csv(repo_root / args.manifest)
    manifest = manifest[manifest["has_agent9_seed"] == True].copy()  # noqa: E712
    if args.mission != "all":
        manifest = manifest[manifest["source_mission"] == args.mission]
    manifest = manifest.sort_values(["source_mission", "row_index"]).reset_index(drop=True)
    if args.start_index > 0:
        manifest = manifest.iloc[args.start_index :]
    if args.max_candidates > 0:
        manifest = manifest.head(args.max_candidates)

    out_dir = repo_root / args.output_dir
    rows = []
    lc_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for _, row in manifest.iterrows():
        expected = out_dir / f"row_{int(row['row_index']):06d}_{row['source_mission']}_{row['host_star_id']}.npz"
        if expected.exists() and not args.overwrite:
            rows.append({"row_index": int(row["row_index"]), "status": "exists", "path": str(expected)})
            print(f"EXISTS row_index={int(row['row_index'])} target={row['download_target']}", flush=True)
            continue
        try:
            time_values, flux_values = download_one_with_retry(lk, row, args.author, args.cadence, lc_cache)
            views = create_views(time_values, flux_values, row)
            path = save_npz(out_dir, row, views)
            rows.append({"row_index": int(row["row_index"]), "status": "ok", "path": str(path)})
            print(f"OK row_index={int(row['row_index'])} target={row['download_target']}", flush=True)
        except Exception as exc:  # network/data failures should not stop batch
            rows.append({"row_index": int(row["row_index"]), "status": "error", "error": f"{type(exc).__name__}: {exc}"})
            print(f"ERROR row_index={int(row['row_index'])}: {type(exc).__name__}: {exc}", flush=True)

    status_path = repo_root / args.status
    status_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(status_path, index=False)
    summary = {
        "manifest": str(repo_root / args.manifest),
        "output_dir": str(out_dir),
        "status": str(status_path),
        "requested": len(manifest),
        "ok": sum(row.get("status") in {"ok", "exists"} for row in rows),
    }
    (status_path.with_suffix(".json")).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
