#!/usr/bin/env python3.12
"""Report raw light-curve and Agent 9 view coverage for phase3_final rows."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE3_PATH = REPO_ROOT / "processed_data" / "phase3_final.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "raw_data" / "light_curves"


def norm_id(value: object) -> str:
    text = str(value).strip()
    return text[:-2] if text.endswith(".0") else text


def k2_raw_hosts(repo_root: Path) -> set[str]:
    hosts: set[str] = set()
    roots = [
        repo_root / "raw_data" / "k2_lightcurves",
        repo_root / "raw_data" / "light_curves" / "mast_downloads" / "K2",
        repo_root / "raw_data" / "light_curves" / "mast_lc_missing_downloads" / "K2",
    ]
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("ktwo*-c*_llc.fits*"):
            match = re.search(r"ktwo0*(\d+)-c\d+_llc\.fits", path.name)
            if match:
                hosts.add(str(int(match.group(1))))
    return hosts


def kepler_raw_hosts(repo_root: Path) -> set[str]:
    hosts = set()
    folder_root = repo_root / "raw_data" / "light_curves" / "agent9" / "fits" / "kepler"
    if folder_root.exists():
        for path in folder_root.glob("*"):
            if path.is_dir() and any(path.glob("*_llc.fits*")):
                hosts.add(path.name.lstrip("0") or "0")
    roots = [
        repo_root / "raw_data" / "kepler_lightcurves",
        repo_root / "raw_data" / "light_curves" / "mast_downloads" / "Kepler",
        repo_root / "raw_data" / "light_curves" / "mast_lc_missing_downloads" / "Kepler",
    ]
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("kplr*_llc.fits*"):
            match = re.search(r"kplr0*(\d+)-", path.name)
            if match:
                hosts.add(str(int(match.group(1))))
    return hosts


def tess_raw_hosts(repo_root: Path) -> set[str]:
    hosts = set()
    roots = [
        repo_root / "raw_data" / "light_curves" / "agent9" / "fits" / "tess",
        repo_root / "raw_data" / "tess_lightcurves",
        repo_root / "raw_data" / "light_curves" / "mast_downloads" / "TESS",
        repo_root / "raw_data" / "light_curves" / "mast_lc_missing_downloads" / "TESS",
    ]
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*.fits*"):
            match = re.search(r"-0*(\d{6,16})-", path.name.lower())
            if match:
                hosts.add(str(int(match.group(1))))
    return hosts


def agent9_view_rows(repo_root: Path) -> set[int]:
    root = repo_root / "raw_data" / "light_curves" / "agent9" / "views"
    rows: set[int] = set()
    if not root.exists():
        return rows
    for path in root.glob("row_*_*.npz"):
        match = re.match(r"row_(\d+)_", path.name)
        if match:
            rows.add(int(match.group(1)))
    return rows


def write_markdown(path: Path, summary: pd.DataFrame, extra: dict[str, object]) -> None:
    headers = list(summary.columns)
    rows = [[str(row[col]) for col in headers] for _, row in summary.iterrows()]
    widths = [max(len(str(col)), *(len(row[i]) for row in rows)) for i, col in enumerate(headers)]

    def fmt(values: list[str]) -> str:
        return "| " + " | ".join(str(value).ljust(widths[i]) for i, value in enumerate(values)) + " |"

    lines = [
        "# Light Curve Readiness Report",
        "",
        "## Summary",
    ]
    for key, value in extra.items():
        lines.append(f"- {key}: {value}")
    lines.extend(
        [
            "",
            "## Coverage By Mission",
            fmt(headers),
            "| " + " | ".join("-" * width for width in widths) + " |",
        ]
    )
    lines.extend(fmt(row) for row in rows)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase3", type=Path, default=PHASE3_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    repo_root = REPO_ROOT
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    phase = pd.read_csv(args.phase3, dtype={"host_star_id": str}).reset_index(names="row_index")
    phase["host_star_id"] = phase["host_star_id"].map(norm_id)
    raw_hosts = {
        "Kepler": kepler_raw_hosts(repo_root),
        "K2": k2_raw_hosts(repo_root),
        "TESS": tess_raw_hosts(repo_root),
    }
    view_rows = agent9_view_rows(repo_root)

    enriched = phase.copy()
    enriched["has_raw_lightcurve"] = [
        row.host_star_id in raw_hosts.get(row.source_mission, set()) for row in enriched.itertuples(index=False)
    ]
    enriched["has_agent9_view"] = enriched["row_index"].isin(view_rows)

    rows = []
    for mission, group in enriched.groupby("source_mission", dropna=False):
        total = len(group)
        raw_ready = int(group["has_raw_lightcurve"].sum())
        view_ready = int(group["has_agent9_view"].sum())
        unique_hosts = group["host_star_id"].nunique(dropna=True)
        raw_hosts_ready = group.loc[group["has_raw_lightcurve"], "host_star_id"].nunique(dropna=True)
        rows.append(
            {
                "source_mission": mission,
                "rows_total": total,
                "rows_with_raw_lightcurve": raw_ready,
                "raw_coverage_pct": round(100 * raw_ready / total, 3) if total else 0,
                "rows_with_agent9_view": view_ready,
                "view_coverage_pct": round(100 * view_ready / total, 3) if total else 0,
                "unique_hosts_total": unique_hosts,
                "unique_hosts_with_raw_lightcurve": raw_hosts_ready,
            }
        )

    summary = pd.DataFrame(rows).sort_values("source_mission")
    summary.to_csv(output_dir / "lightcurve_coverage_by_mission.csv", index=False)
    enriched[~enriched["has_raw_lightcurve"]].to_csv(output_dir / "phase3_rows_missing_raw_lightcurve.csv", index=False)
    enriched[~enriched["has_agent9_view"]].to_csv(output_dir / "phase3_rows_missing_agent9_view.csv", index=False)

    extra = {
        "phase3_rows": len(enriched),
        "raw_kepler_hosts": len(raw_hosts["Kepler"]),
        "raw_k2_hosts": len(raw_hosts["K2"]),
        "raw_tess_hosts": len(raw_hosts["TESS"]),
        "agent9_view_rows": len(view_rows),
    }
    write_markdown(output_dir / "lightcurve_readiness_report.md", summary, extra)

    print(summary.to_string(index=False))
    for key, value in extra.items():
        print(f"{key}: {value}")
    print(f"report: {output_dir / 'lightcurve_readiness_report.md'}")


if __name__ == "__main__":
    main()
