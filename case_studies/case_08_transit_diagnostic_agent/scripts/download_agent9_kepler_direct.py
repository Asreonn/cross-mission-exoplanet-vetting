#!/usr/bin/env python3.12
"""Direct Kepler long-cadence downloader for Agent 9.

This avoids Lightkurve's MAST search/cache layer by reading the public Kepler
directory structure directly and extracting PDCSAP_FLUX from *_llc.fits files.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from download_agent9_light_curves import create_views, save_npz


BASE_URL = "https://archive.stsci.edu/pub/kepler/lightcurves"


def find_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "processed_data").is_dir() and (parent / "raw_data").is_dir():
            return parent
    raise RuntimeError("Repository root could not be located.")


def kic_id(value: object) -> str:
    text = str(value).strip().removesuffix(".0")
    return text.zfill(9)


def kepler_url(kic: str) -> str:
    return f"{BASE_URL}/{kic[:4]}/{kic}/"


def urlopen_bytes(url: str, timeout: int, retries: int) -> bytes:
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "agent9-kepler-downloader/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return response.read()
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(min(2 * attempt, 10))
    raise RuntimeError(f"Failed to fetch {url}: {last_error}")


def list_llc_files(kic: str, timeout: int, retries: int) -> list[str]:
    html = urlopen_bytes(kepler_url(kic), timeout, retries).decode("utf-8", errors="ignore")
    names = sorted(set(re.findall(r'href="([^"]+_llc\.fits)"', html)))
    return [name for name in names if name.startswith(f"kplr{kic}-")]


def download_file(url: str, out_path: Path, timeout: int, retries: int) -> None:
    if out_path.exists() and out_path.stat().st_size > 0:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    data = urlopen_bytes(url, timeout, retries)
    tmp_path.write_bytes(data)
    tmp_path.replace(out_path)


def read_kepler_fits(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    time_parts: list[np.ndarray] = []
    flux_parts: list[np.ndarray] = []
    for path in paths:
        with fits.open(path, memmap=False) as hdul:
            data = hdul[1].data
            names = set(data.names)
            flux_col = "PDCSAP_FLUX" if "PDCSAP_FLUX" in names else "SAP_FLUX"
            time_values = np.asarray(data["TIME"], dtype=float)
            flux_values = np.asarray(data[flux_col], dtype=float)
            if "QUALITY" in names:
                quality = np.asarray(data["QUALITY"], dtype=int)
                mask = quality == 0
                time_values = time_values[mask]
                flux_values = flux_values[mask]
            time_parts.append(time_values)
            flux_parts.append(flux_values)
    if not time_parts:
        raise ValueError("No readable Kepler FITS files")
    return np.concatenate(time_parts), np.concatenate(flux_parts)


def process_target(
    kic: str,
    rows: pd.DataFrame,
    fits_dir: Path,
    views_dir: Path,
    timeout: int,
    retries: int,
) -> dict[str, object]:
    expected_paths = [
        views_dir / f"row_{int(row['row_index']):06d}_{row['source_mission']}_{row['host_star_id']}.npz"
        for _, row in rows.iterrows()
    ]
    if expected_paths and all(path.exists() for path in expected_paths):
        return {"kic": kic, "fits_files": 0, "candidate_rows": len(rows), "saved_rows": len(rows), "skipped_existing": True}

    names = list_llc_files(kic, timeout, retries)
    if not names:
        raise ValueError(f"No long-cadence FITS found for KIC {kic}")

    target_dir = fits_dir / kic
    paths = []
    base_url = kepler_url(kic)
    for name in names:
        path = target_dir / name
        download_file(base_url + name, path, timeout, retries)
        paths.append(path)

    time_values, flux_values = read_kepler_fits(paths)
    saved = 0
    for _, row in rows.iterrows():
        expected = views_dir / f"row_{int(row['row_index']):06d}_{row['source_mission']}_{row['host_star_id']}.npz"
        if expected.exists():
            saved += 1
            continue
        views = create_views(time_values, flux_values, row)
        save_npz(views_dir, row, views)
        saved += 1
    return {"kic": kic, "fits_files": len(paths), "candidate_rows": len(rows), "saved_rows": saved, "skipped_existing": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="case_studies/case_08_transit_diagnostic_agent/results/agent9_manifest.csv")
    parser.add_argument("--fits-dir", default="raw_data/light_curves/agent9/fits/kepler")
    parser.add_argument("--views-dir", default="raw_data/light_curves/agent9/views")
    parser.add_argument("--status", default="case_studies/case_08_transit_diagnostic_agent/results/agent9_kepler_direct_status.csv")
    parser.add_argument("--start-target", type=int, default=0)
    parser.add_argument("--max-targets", type=int, default=25, help="0 means all remaining unique Kepler targets.")
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    repo_root = find_repo_root()
    manifest = pd.read_csv(repo_root / args.manifest, dtype={"host_star_id": str})
    manifest = manifest[(manifest["source_mission"] == "Kepler") & (manifest["has_agent9_seed"] == True)].copy()  # noqa: E712
    manifest["kic"] = manifest["host_star_id"].map(kic_id)
    grouped = list(manifest.sort_values("row_index").groupby("kic", sort=False))
    grouped = grouped[args.start_target :]
    if args.max_targets > 0:
        grouped = grouped[: args.max_targets]

    fits_dir = repo_root / args.fits_dir
    views_dir = repo_root / args.views_dir
    status_rows = []
    for offset, (kic, rows) in enumerate(grouped, start=args.start_target):
        try:
            payload = process_target(kic, rows, fits_dir, views_dir, args.timeout, args.retries)
            payload.update({"target_index": offset, "status": "ok"})
            print(
                f"OK target_index={offset} KIC={kic} rows={payload['saved_rows']} fits={payload['fits_files']}",
                flush=True,
            )
        except Exception as exc:
            payload = {"target_index": offset, "kic": kic, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
            print(f"ERROR target_index={offset} KIC={kic}: {type(exc).__name__}: {exc}", flush=True)
        status_rows.append(payload)

    status_path = repo_root / args.status
    status_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(status_rows).to_csv(status_path, index=False)
    summary = {
        "processed_targets": len(status_rows),
        "ok_targets": sum(row["status"] == "ok" for row in status_rows),
        "views_count": len(list(views_dir.glob("*.npz"))),
        "status": str(status_path),
    }
    status_path.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
