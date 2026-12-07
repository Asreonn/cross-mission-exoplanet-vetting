#!/usr/bin/env python3.12
"""Create Agent 9 CNN-ready views from downloaded K2 FITS files."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from download_agent9_light_curves import create_views, save_npz


def find_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "processed_data").is_dir() and (parent / "raw_data").is_dir():
            return parent
    raise RuntimeError("Repository root could not be located.")


def index_k2_fits(fits_dir: Path) -> dict[str, list[Path]]:
    indexed: dict[str, list[Path]] = {}
    for path in sorted(fits_dir.rglob("ktwo*-c*_llc.fits")):
        match = re.search(r"ktwo(\d+)-c\d+_llc\.fits$", path.name)
        if match:
            indexed.setdefault(match.group(1), []).append(path)
    return indexed


def read_k2_fits(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    time_parts: list[np.ndarray] = []
    flux_parts: list[np.ndarray] = []
    for path in paths:
        with fits.open(path, memmap=False) as hdul:
            data = hdul[1].data
            names = set(data.names)
            flux_col = "PDCSAP_FLUX" if "PDCSAP_FLUX" in names else "SAP_FLUX"
            quality_col = "SAP_QUALITY" if "SAP_QUALITY" in names else "QUALITY" if "QUALITY" in names else None
            time_values = np.asarray(data["TIME"], dtype=float)
            flux_values = np.asarray(data[flux_col], dtype=float)
            mask = np.isfinite(time_values) & np.isfinite(flux_values)
            if quality_col:
                quality = np.asarray(data[quality_col], dtype=int)
                mask &= quality == 0
            time_parts.append(time_values[mask])
            flux_parts.append(flux_values[mask])
    if not time_parts:
        raise ValueError("No readable K2 FITS files")
    return np.concatenate(time_parts), np.concatenate(flux_parts)


def expected_view_path(views_dir: Path, row: pd.Series) -> Path:
    return views_dir / f"row_{int(row['row_index']):06d}_{row['source_mission']}_{row['host_star_id']}.npz"


def process_target(
    epic: str,
    rows: pd.DataFrame,
    paths: list[Path],
    views_dir: Path,
    overwrite: bool,
) -> dict[str, object]:
    expected_paths = [expected_view_path(views_dir, row) for _, row in rows.iterrows()]
    if expected_paths and all(path.exists() for path in expected_paths) and not overwrite:
        return {
            "epic": epic,
            "fits_files": len(paths),
            "candidate_rows": len(rows),
            "saved_rows": len(rows),
            "skipped_existing": True,
        }

    time_values, flux_values = read_k2_fits(paths)
    saved = 0
    for _, row in rows.iterrows():
        expected = expected_view_path(views_dir, row)
        if expected.exists() and not overwrite:
            saved += 1
            continue
        views = create_views(time_values, flux_values, row)
        save_npz(views_dir, row, views)
        saved += 1
    return {
        "epic": epic,
        "fits_files": len(paths),
        "candidate_rows": len(rows),
        "saved_rows": saved,
        "skipped_existing": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="case_studies/case_08_transit_diagnostic_agent/results/agent9_manifest.csv")
    parser.add_argument("--fits-dir", default="raw_data/k2_lightcurves")
    parser.add_argument("--views-dir", default="raw_data/light_curves/agent9/views")
    parser.add_argument("--status", default="case_studies/case_08_transit_diagnostic_agent/results/agent9_k2_view_status.csv")
    parser.add_argument("--start-target", type=int, default=0)
    parser.add_argument("--max-targets", type=int, default=0, help="0 means all remaining unique K2 targets.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    repo_root = find_repo_root()
    manifest = pd.read_csv(repo_root / args.manifest, dtype={"host_star_id": str})
    manifest = manifest[(manifest["source_mission"] == "K2") & (manifest["has_agent9_seed"] == True)].copy()  # noqa: E712
    manifest = manifest.sort_values("row_index")
    grouped = list(manifest.groupby("host_star_id", sort=False))
    grouped = grouped[args.start_target :]
    if args.max_targets > 0:
        grouped = grouped[: args.max_targets]

    fits_by_epic = index_k2_fits(repo_root / args.fits_dir)
    views_dir = repo_root / args.views_dir
    status_rows = []
    for offset, (epic, rows) in enumerate(grouped, start=args.start_target):
        try:
            paths = fits_by_epic.get(str(epic), [])
            if not paths:
                raise ValueError(f"No local K2 FITS found for EPIC {epic}")
            payload = process_target(str(epic), rows, paths, views_dir, args.overwrite)
            payload.update({"target_index": offset, "status": "ok"})
            print(
                f"OK target_index={offset} EPIC={epic} rows={payload['saved_rows']} fits={payload['fits_files']}",
                flush=True,
            )
        except Exception as exc:
            payload = {"target_index": offset, "epic": epic, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
            print(f"ERROR target_index={offset} EPIC={epic}: {type(exc).__name__}: {exc}", flush=True)
        status_rows.append(payload)

    status_path = repo_root / args.status
    status_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(status_rows).to_csv(status_path, index=False)
    summary = {
        "processed_targets": len(status_rows),
        "ok_targets": sum(row["status"] == "ok" for row in status_rows),
        "error_targets": sum(row["status"] == "error" for row in status_rows),
        "views_count": len(list(views_dir.glob("*.npz"))),
        "status": str(status_path),
    }
    status_path.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
