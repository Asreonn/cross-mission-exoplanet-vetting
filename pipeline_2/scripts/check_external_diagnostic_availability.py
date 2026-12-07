#!/usr/bin/env python3.12
"""Build a no-download availability manifest for external diagnostics.

The script does not download any light curves or Gaia data. It only checks
what is already present locally and marks which rows can be extended with
centroid, crowding, coordinate, and Gaia-neighbour diagnostics.
"""

from __future__ import annotations

import argparse
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from astropy.io import fits


REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE3_PATH = REPO_ROOT / "processed_data" / "phase3_final.csv"
AGENT9_MANIFEST_PATH = (
    REPO_ROOT / "case_studies" / "case_08_transit_diagnostic_agent" / "results" / "agent9_manifest.csv"
)
K2PANDC_PATH = REPO_ROOT / "raw_data" / "k2pandc.csv"
OUTPUT_DIR = REPO_ROOT / "raw_data" / "light_curves"

CENTROID_COLUMNS = {
    "MOM_CENTR1",
    "MOM_CENTR2",
    "PSF_CENTR1",
    "PSF_CENTR2",
    "POS_CORR1",
    "POS_CORR2",
}
QUALITY_COLUMNS = {"SAP_QUALITY", "QUALITY"}
RA_KEYS = {"RA_OBJ", "TARGRA", "RA"}
DEC_KEYS = {"DEC_OBJ", "TARGDEC", "DEC"}


def norm_id(value: object) -> str:
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def digits_id(value: object) -> str:
    match = re.search(r"\d+", str(value))
    return match.group(0) if match else norm_id(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase3", type=Path, default=PHASE3_PATH)
    parser.add_argument("--agent9-manifest", type=Path, default=AGENT9_MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def agent9_view_rows(repo_root: Path) -> set[int]:
    root = repo_root / "raw_data" / "light_curves" / "agent9" / "views"
    if not root.exists():
        return set()
    rows: set[int] = set()
    for path in root.glob("row_*_*.npz"):
        match = re.match(r"row_(\d+)_", path.name)
        if match:
            rows.add(int(match.group(1)))
    return rows


@lru_cache(maxsize=None)
def fits_for_host(mission: str, host_id: str) -> tuple[Path, ...]:
    host = norm_id(host_id)
    if mission == "Kepler":
        roots = [
            REPO_ROOT / "raw_data" / "light_curves" / "agent9" / "fits" / "kepler" / host.zfill(9),
            REPO_ROOT / "raw_data" / "kepler_lightcurves",
            REPO_ROOT / "raw_data" / "light_curves" / "mast_downloads" / "Kepler",
            REPO_ROOT / "raw_data" / "light_curves" / "mast_lc_missing_downloads" / "Kepler",
        ]
        patterns = [f"*{host.zfill(9)}*llc.fits*", f"*{host}*lc.fits*"]
        return tuple(sorted({path for root in roots if root.exists() for pattern in patterns for path in root.rglob(pattern)}))
    if mission == "K2":
        roots = [
            REPO_ROOT / "raw_data" / "k2_lightcurves",
            REPO_ROOT / "raw_data" / "light_curves" / "mast_downloads" / "K2",
            REPO_ROOT / "raw_data" / "light_curves" / "mast_lc_missing_downloads" / "K2",
        ]
        patterns = [f"ktwo{host}-c*_llc.fits*", f"*{host}*lc.fits*"]
        return tuple(sorted({path for root in roots if root.exists() for pattern in patterns for path in root.rglob(pattern)}))
    if mission == "TESS":
        roots = [
            REPO_ROOT / "raw_data" / "light_curves" / "agent9" / "fits" / "tess",
            REPO_ROOT / "raw_data" / "tess_lightcurves",
            REPO_ROOT / "raw_data" / "light_curves" / "mast_downloads" / "TESS",
            REPO_ROOT / "raw_data" / "light_curves" / "mast_lc_missing_downloads" / "TESS",
        ]
        matches: list[Path] = []
        patterns = [
            f"*{host}*.fits",
            f"*tic{host}*.fits",
            f"*tic{int(host):016d}*.fits" if host.isdigit() else f"*{host}*.fits",
        ]
        for root in roots:
            if root.exists():
                for pattern in patterns:
                    matches.extend(root.rglob(pattern))
        return tuple(sorted(set(matches)))
    return ()


def header_has_any(headers: list[fits.Header], keys: set[str]) -> bool:
    return any(any(key in header for key in keys) for header in headers)


@lru_cache(maxsize=None)
def inspect_fits(path: str) -> dict[str, Any]:
    info = {
        "fits_readable": False,
        "ra_dec_in_fits": False,
        "centroid_timeseries_in_fits": False,
        "quality_column_in_fits": False,
        "crowdsap_in_fits": False,
        "flfrcsap_in_fits": False,
    }
    try:
        with fits.open(path, memmap=False) as hdul:
            headers = [hdu.header for hdu in hdul]
            columns: set[str] = set()
            for hdu in hdul:
                if getattr(hdu, "columns", None) is not None and hdu.columns.names:
                    columns.update(str(name).upper() for name in hdu.columns.names)
            info.update(
                {
                    "fits_readable": True,
                    "ra_dec_in_fits": header_has_any(headers, RA_KEYS) and header_has_any(headers, DEC_KEYS),
                    "centroid_timeseries_in_fits": bool(columns & CENTROID_COLUMNS),
                    "quality_column_in_fits": bool(columns & QUALITY_COLUMNS),
                    "crowdsap_in_fits": header_has_any(headers, {"CROWDSAP"}),
                    "flfrcsap_in_fits": header_has_any(headers, {"FLFRCSAP"}),
                }
            )
    except Exception as exc:  # pragma: no cover - diagnostic script should continue.
        info["fits_error"] = f"{type(exc).__name__}: {exc}"
    return info


def load_k2_catalog_flags() -> dict[str, dict[str, bool]]:
    if not K2PANDC_PATH.exists():
        return {}
    cols = ["epic_hostname", "ra", "dec", "gaia_dr2_id", "gaia_dr3_id"]
    df = pd.read_csv(K2PANDC_PATH, usecols=lambda col: col in cols, low_memory=False)
    df["host_star_id"] = df["epic_hostname"].map(digits_id)
    grouped = df.groupby("host_star_id", dropna=True)
    flags: dict[str, dict[str, bool]] = {}
    for host, group in grouped:
        flags[host] = {
            "raw_catalog_ra_dec_available": bool(group["ra"].notna().any() and group["dec"].notna().any()),
            "raw_catalog_gaia_id_available": bool(
                group.get("gaia_dr2_id", pd.Series(dtype=object)).notna().any()
                or group.get("gaia_dr3_id", pd.Series(dtype=object)).notna().any()
            ),
        }
    return flags


def bool_sum(df: pd.DataFrame, column: str) -> int:
    return int(df[column].fillna(False).astype(bool).sum())


def write_report(path: Path, summary: pd.DataFrame, totals: dict[str, object]) -> None:
    def markdown_table(df: pd.DataFrame) -> list[str]:
        headers = [str(col) for col in df.columns]
        rows = [[str(value) for value in row] for row in df.astype(object).to_numpy().tolist()]
        widths = [
            max(len(headers[index]), *(len(row[index]) for row in rows)) if rows else len(headers[index])
            for index in range(len(headers))
        ]

        def fmt(values: list[str]) -> str:
            return "| " + " | ".join(values[index].ljust(widths[index]) for index in range(len(values))) + " |"

        return [
            fmt(headers),
            "| " + " | ".join("-" * width for width in widths) + " |",
            *(fmt(row) for row in rows),
        ]

    lines = [
        "# External Diagnostic Availability Report",
        "",
        "No downloads were performed. This report checks local files and catalog fields only.",
        "",
        "## Totals",
    ]
    for key, value in totals.items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## By Mission", *markdown_table(summary), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    phase = pd.read_csv(args.phase3, dtype={"host_star_id": str}).reset_index(names="row_index")
    phase["host_star_id"] = phase["host_star_id"].map(norm_id)
    if args.agent9_manifest.exists():
        manifest = pd.read_csv(args.agent9_manifest)
        keep = ["row_index", "candidate_name", "download_target", "period_days", "duration_hours", "epoch_time"]
        phase = phase.merge(manifest[[c for c in keep if c in manifest.columns]], on="row_index", how="left")

    view_rows = agent9_view_rows(REPO_ROOT)
    k2_flags = load_k2_catalog_flags()

    rows: list[dict[str, object]] = []
    for item in phase.itertuples(index=False):
        fits_paths = fits_for_host(str(item.source_mission), str(item.host_star_id))
        fits_info = inspect_fits(str(fits_paths[0])) if fits_paths else {}
        raw_flags = k2_flags.get(str(item.host_star_id), {})
        row = {
            "row_index": item.row_index,
            "source_mission": item.source_mission,
            "host_star_id": item.host_star_id,
            "candidate_name": getattr(item, "candidate_name", ""),
            "target": item.target,
            "has_agent9_view": item.row_index in view_rows,
            "has_local_raw_lightcurve_fits": bool(fits_paths),
            "local_raw_fits_count": len(fits_paths),
            "representative_fits": str(fits_paths[0].relative_to(REPO_ROOT)) if fits_paths else "",
            "local_ra_dec_in_fits": bool(fits_info.get("ra_dec_in_fits", False)),
            "local_centroid_timeseries_in_fits": bool(fits_info.get("centroid_timeseries_in_fits", False)),
            "local_quality_column_in_fits": bool(fits_info.get("quality_column_in_fits", False)),
            "local_crowdsap_in_fits": bool(fits_info.get("crowdsap_in_fits", False)),
            "local_flfrcsap_in_fits": bool(fits_info.get("flfrcsap_in_fits", False)),
            "raw_catalog_ra_dec_available": bool(raw_flags.get("raw_catalog_ra_dec_available", False)),
            "raw_catalog_gaia_id_available": bool(raw_flags.get("raw_catalog_gaia_id_available", False)),
        }
        row["gaia_neighbor_check_possible_without_download"] = bool(
            row["local_ra_dec_in_fits"] or row["raw_catalog_ra_dec_available"]
        )
        row["centroid_agent_possible_without_download"] = bool(row["local_centroid_timeseries_in_fits"])
        row["crowding_feature_possible_without_download"] = bool(
            row["local_crowdsap_in_fits"] or row["local_flfrcsap_in_fits"]
        )
        row["needs_external_availability_query"] = not bool(
            row["has_local_raw_lightcurve_fits"]
            and row["local_ra_dec_in_fits"]
            and row["local_centroid_timeseries_in_fits"]
        )
        rows.append(row)

    availability = pd.DataFrame(rows)
    bool_columns = [
        "has_agent9_view",
        "has_local_raw_lightcurve_fits",
        "local_ra_dec_in_fits",
        "local_centroid_timeseries_in_fits",
        "local_quality_column_in_fits",
        "local_crowdsap_in_fits",
        "local_flfrcsap_in_fits",
        "raw_catalog_ra_dec_available",
        "raw_catalog_gaia_id_available",
        "gaia_neighbor_check_possible_without_download",
        "centroid_agent_possible_without_download",
        "crowding_feature_possible_without_download",
        "needs_external_availability_query",
    ]
    summary_rows = []
    for mission, group in availability.groupby("source_mission", dropna=False):
        total = len(group)
        summary_rows.append(
            {
                "source_mission": mission,
                "rows_total": total,
                **{
                    column: bool_sum(group, column)
                    for column in bool_columns
                    if column != "needs_external_availability_query"
                },
                "needs_external_availability_query": bool_sum(group, "needs_external_availability_query"),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values("source_mission")
    for column in bool_columns:
        count_column = column
        if count_column in summary.columns:
            summary[f"{column}_pct"] = (summary[count_column] / summary["rows_total"] * 100).round(3)

    availability_path = args.output_dir / "external_diagnostic_availability.csv"
    summary_path = args.output_dir / "external_diagnostic_availability_summary.csv"
    report_path = args.output_dir / "external_diagnostic_availability_report.md"
    availability.to_csv(availability_path, index=False)
    summary.to_csv(summary_path, index=False)

    totals = {
        "phase3_rows": len(availability),
        "rows_with_agent9_view": bool_sum(availability, "has_agent9_view"),
        "rows_with_local_raw_fits": bool_sum(availability, "has_local_raw_lightcurve_fits"),
        "rows_with_centroid_in_local_fits": bool_sum(availability, "local_centroid_timeseries_in_fits"),
        "rows_with_gaia_check_possible_without_download": bool_sum(
            availability, "gaia_neighbor_check_possible_without_download"
        ),
        "rows_needing_external_availability_query": bool_sum(availability, "needs_external_availability_query"),
    }
    write_report(report_path, summary, totals)

    print(summary.to_string(index=False))
    print(f"availability={availability_path}")
    print(f"summary={summary_path}")
    print(f"report={report_path}")


if __name__ == "__main__":
    main()
