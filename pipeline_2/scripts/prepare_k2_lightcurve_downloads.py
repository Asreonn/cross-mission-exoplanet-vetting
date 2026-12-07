#!/usr/bin/env python3
"""Prepare fast MAST K2 light-curve downloads.

The script builds a de-duplicated EPIC/campaign URL manifest from the official
NASA Exoplanet Archive k2pandc table. It can either write aria2 input files or
invoke aria2c directly for high-parallelism downloads.
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
K2_CATALOG = REPO_ROOT / "raw_data" / "k2pandc.csv"
OUTPUT_DIR = REPO_ROOT / "raw_data" / "k2_lightcurves"
MAST_BASE = "https://archive.stsci.edu/pub/k2/lightcurves"
APPROX_FILE_MB = 0.42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scope",
        choices=["training", "default", "all"],
        default="all",
        help=(
            "training: labeled default rows only; default: all default_flag=1 rows; "
            "all: all unique EPIC/campaign pairs in k2pandc."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--download", action="store_true", help="Run aria2c after writing manifests.")
    parser.add_argument("--jobs", type=int, default=32, help="aria2 parallel download jobs.")
    parser.add_argument("--connections", type=int, default=8, help="aria2 connections per server/file.")
    return parser.parse_args()


def epic_id(value: object) -> str | None:
    match = re.search(r"(\d+)", str(value))
    return match.group(1) if match else None


def campaigns(value: object) -> list[int]:
    return [int(item) for item in re.findall(r"\d+", str(value))]


def mast_url(epic: str, campaign: int) -> tuple[str, str]:
    epic_int = int(epic)
    top_dir = (epic_int // 100000) * 100000
    sub_dir = ((epic_int % 100000) // 1000) * 1000
    filename = f"ktwo{epic}-c{campaign:02d}_llc.fits"
    url = f"{MAST_BASE}/c{campaign}/{top_dir}/{sub_dir}/{filename}"
    return url, filename


def filter_catalog(df: pd.DataFrame, scope: str) -> pd.DataFrame:
    if scope == "training":
        labeled = {"CONFIRMED", "FALSE POSITIVE", "REFUTED"}
        return df[df["default_flag"].eq(1) & df["disposition"].isin(labeled)].copy()
    if scope == "default":
        return df[df["default_flag"].eq(1)].copy()
    return df.copy()


def build_rows(df: pd.DataFrame) -> list[dict[str, object]]:
    seen: set[tuple[str, int]] = set()
    rows: list[dict[str, object]] = []
    for _, item in df.iterrows():
        epic = epic_id(item.get("epic_hostname"))
        if not epic:
            continue
        for campaign in campaigns(item.get("k2_campaigns")):
            key = (epic, campaign)
            if key in seen:
                continue
            seen.add(key)
            url, filename = mast_url(epic, campaign)
            rows.append(
                {
                    "epic_id": epic,
                    "campaign": campaign,
                    "filename": filename,
                    "url": url,
                    "relative_path": f"c{campaign:02d}/{filename}",
                }
            )
    return sorted(rows, key=lambda row: (int(row["campaign"]), int(row["epic_id"])))


def write_outputs(rows: list[dict[str, object]], output_dir: Path) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "k2_lightcurve_manifest.csv"
    url_path = output_dir / "k2_lightcurve_urls.txt"
    aria2_path = output_dir / "k2_lightcurve_aria2.txt"

    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epic_id", "campaign", "filename", "url", "relative_path"])
        writer.writeheader()
        writer.writerows(rows)

    with url_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(f"{row['url']}\n")

    with aria2_path.open("w", encoding="utf-8") as f:
        for row in rows:
            campaign_dir = output_dir / f"c{int(row['campaign']):02d}"
            f.write(f"{row['url']}\n")
            f.write(f"  dir={campaign_dir}\n")
            f.write(f"  out={row['filename']}\n")

    return manifest_path, url_path, aria2_path


def run_aria2(aria2_path: Path, jobs: int, connections: int) -> None:
    cmd = [
        "aria2c",
        "-i",
        str(aria2_path),
        "-j",
        str(jobs),
        "-x",
        str(connections),
        "-s",
        str(connections),
        "--continue=true",
        "--auto-file-renaming=false",
        "--allow-overwrite=false",
        "--max-tries=5",
        "--retry-wait=3",
        "--summary-interval=30",
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    df = pd.read_csv(K2_CATALOG, low_memory=False)
    rows = build_rows(filter_catalog(df, args.scope))
    manifest_path, url_path, aria2_path = write_outputs(rows, args.output_dir)
    estimated_gb = len(rows) * APPROX_FILE_MB / 1024

    print(f"scope={args.scope}")
    print(f"files={len(rows)}")
    print(f"estimated_size_gb={estimated_gb:.2f}")
    print(f"manifest={manifest_path}")
    print(f"urls={url_path}")
    print(f"aria2_input={aria2_path}")
    print(
        "download_command="
        f"aria2c -i {aria2_path} -j {args.jobs} -x {args.connections} -s {args.connections} "
        "--continue=true --auto-file-renaming=false --allow-overwrite=false"
    )

    if args.download:
        run_aria2(aria2_path, args.jobs, args.connections)


if __name__ == "__main__":
    main()
