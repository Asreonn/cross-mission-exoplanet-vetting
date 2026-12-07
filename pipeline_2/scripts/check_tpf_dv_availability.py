#!/usr/bin/env python3.12
"""Check local Target Pixel File and Data Validation availability without downloading."""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE3_PATH = REPO_ROOT / "processed_data" / "phase3_final.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "raw_data" / "light_curves"
ROOTS = [
    REPO_ROOT / "raw_data" / "light_curves",
    REPO_ROOT / "raw_data" / "kepler_lightcurves",
    REPO_ROOT / "raw_data" / "k2_lightcurves",
    REPO_ROOT / "raw_data" / "tess_lightcurves",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase3", type=Path, default=PHASE3_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def norm_id(value: object) -> str:
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if text.isdigit():
        return str(int(text))
    return text


def likely_tpf(name: str) -> bool:
    lowered = name.lower()
    return any(token in lowered for token in ("targetpixel", "target_pixel", "tpf", "_tp.", "-tp."))


def likely_dv(name: str) -> bool:
    lowered = name.lower()
    return any(token in lowered for token in ("dvt", "dvr", "_dv", "-dv", ".dv."))


def mission_from_path(path: Path) -> str:
    text = "/".join(part.lower() for part in path.parts)
    name = path.name.lower()
    if "tess" in text or name.startswith("tess"):
        return "TESS"
    if "k2" in text or name.startswith("ktwo"):
        return "K2"
    if "kepler" in text or name.startswith("kplr"):
        return "Kepler"
    return "unknown"


def host_keys_from_path(path: Path, mission: str) -> set[str]:
    name = path.name.lower()
    keys: set[str] = set()
    if mission == "Kepler":
        match = re.search(r"kplr0*(\d+)", name)
        if match:
            keys.add(str(int(match.group(1))))
    elif mission == "K2":
        match = re.search(r"ktwo0*(\d+)", name)
        if match:
            keys.add(str(int(match.group(1))))
    elif mission == "TESS":
        matches = re.findall(r"tic0*(\d+)|-0*(\d{6,16})-", name)
        for left, right in matches:
            value = left or right
            if value:
                keys.add(str(int(value)))
    if not keys:
        for value in re.findall(r"\d{6,16}", name):
            keys.add(str(int(value)))
    return keys


def build_index() -> dict[tuple[str, str], dict[str, object]]:
    index: DefaultDict[tuple[str, str], dict[str, object]] = defaultdict(
        lambda: {"tpf_count": 0, "dv_count": 0, "sample_tpf": "", "sample_dv": ""}
    )
    for root in ROOTS:
        if not root.exists():
            continue
        for path in root.rglob("*.fits*"):
            name = path.name
            is_tpf = likely_tpf(name)
            is_dv = likely_dv(name)
            if not is_tpf and not is_dv:
                continue
            mission = mission_from_path(path)
            if mission == "unknown":
                continue
            for host in host_keys_from_path(path, mission):
                key = (mission, host)
                if is_tpf:
                    index[key]["tpf_count"] = int(index[key]["tpf_count"]) + 1
                    if not index[key]["sample_tpf"]:
                        index[key]["sample_tpf"] = str(path.relative_to(REPO_ROOT))
                if is_dv:
                    index[key]["dv_count"] = int(index[key]["dv_count"]) + 1
                    if not index[key]["sample_dv"]:
                        index[key]["sample_dv"] = str(path.relative_to(REPO_ROOT))
    return dict(index)


def pct(count: int, total: int) -> float:
    return round(100.0 * count / total, 3) if total else 0.0


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    headers = [str(col) for col in df.columns]
    rows = [[str(value) for value in row] for row in df.astype(object).to_numpy().tolist()]
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows)) if rows else len(headers[i])
        for i in range(len(headers))
    ]

    def fmt(values: list[str]) -> str:
        return "| " + " | ".join(values[i].ljust(widths[i]) for i in range(len(values))) + " |"

    return "\n".join(
        [
            fmt(headers),
            "| " + " | ".join("-" * width for width in widths) + " |",
            *(fmt(row) for row in rows),
        ]
    )


def write_report(path: Path, summary: pd.DataFrame, total_files: dict[str, int]) -> None:
    lines = [
        "# TPF/DV Availability Report",
        "",
        "No network access or download was performed. This only scans local FITS products.",
        "",
        "## Local Product Counts",
        "",
        f"- rows with local TPF: {total_files['rows_with_tpf']}",
        f"- rows with local DV: {total_files['rows_with_dv']}",
        f"- rows with both TPF and DV: {total_files['rows_with_both']}",
        "",
        "## By Mission",
        "",
        markdown_table(summary),
        "",
        "## Interpretation",
        "",
        "A true ExoMiner-style centroid/difference-image branch needs TPF or DV products. "
        "When these counts are near zero, Agent10 can only use light-curve-header and centroid-time-series proxies.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    index = build_index()
    phase = pd.read_csv(args.phase3, dtype={"host_star_id": str}).reset_index(names="row_index")
    rows = []
    for row in phase.itertuples(index=False):
        host = norm_id(row.host_star_id)
        mission = str(row.source_mission)
        payload = index.get((mission, host), {})
        tpf_count = int(payload.get("tpf_count", 0))
        dv_count = int(payload.get("dv_count", 0))
        rows.append(
            {
                "row_index": int(row.row_index),
                "source_mission": mission,
                "host_star_id": host,
                "target": int(row.target),
                "has_local_tpf": tpf_count > 0,
                "has_local_dv": dv_count > 0,
                "local_tpf_count": tpf_count,
                "local_dv_count": dv_count,
                "sample_tpf": str(payload.get("sample_tpf", "")),
                "sample_dv": str(payload.get("sample_dv", "")),
            }
        )
    detail = pd.DataFrame(rows)
    summary_rows = []
    for mission, group in detail.groupby("source_mission", dropna=False):
        total = len(group)
        tpf_rows = int(group["has_local_tpf"].sum())
        dv_rows = int(group["has_local_dv"].sum())
        both_rows = int((group["has_local_tpf"] & group["has_local_dv"]).sum())
        summary_rows.append(
            {
                "source_mission": mission,
                "rows_total": total,
                "rows_with_tpf": tpf_rows,
                "rows_with_tpf_pct": pct(tpf_rows, total),
                "rows_with_dv": dv_rows,
                "rows_with_dv_pct": pct(dv_rows, total),
                "rows_with_both": both_rows,
                "rows_with_both_pct": pct(both_rows, total),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values("source_mission")
    detail_path = args.output_dir / "tpf_dv_availability.csv"
    summary_path = args.output_dir / "tpf_dv_availability_summary.csv"
    report_path = args.output_dir / "tpf_dv_availability_report.md"
    detail.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)
    totals = {
        "rows_with_tpf": int(detail["has_local_tpf"].sum()),
        "rows_with_dv": int(detail["has_local_dv"].sum()),
        "rows_with_both": int((detail["has_local_tpf"] & detail["has_local_dv"]).sum()),
    }
    write_report(report_path, summary, totals)
    print(summary.to_string(index=False))
    print(f"detail={detail_path}")
    print(f"summary={summary_path}")
    print(f"report={report_path}")


if __name__ == "__main__":
    main()
