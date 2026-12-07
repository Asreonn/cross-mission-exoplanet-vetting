#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python3.12}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  PYTHON_BIN="python3"
fi

MAIN_SERVICE="${MAIN_SERVICE:-agent9-lightcurves.service}"
BOOST_SERVICE="${BOOST_SERVICE:-agent9-kepler-boost-a.service}"
RESUME_SERVICE="${RESUME_SERVICE:-agent9-tess-resume.service}"
READINESS_SCRIPT="${ROOT_DIR}/pipeline_2/scripts/check_lightcurve_readiness.py"
TMP_READINESS="$(mktemp)"
trap 'rm -f "${TMP_READINESS}"' EXIT

start_stamp="$(systemctl --user show -p ActiveEnterTimestamp --value "${MAIN_SERVICE}" 2>/dev/null || true)"
start_epoch=""
if [[ -n "${start_stamp}" && "${start_stamp}" != "n/a" ]]; then
  start_epoch="$(date -d "${start_stamp}" +%s 2>/dev/null || true)"
fi
if [[ -z "${start_epoch}" ]]; then
  main_log="${ROOT_DIR}/case_studies/case_08_transit_diagnostic_agent/results/run_agent9_all_lightcurves.systemd.log"
  if [[ -f "${main_log}" ]]; then
    start_epoch="$(stat -c %W "${main_log}" 2>/dev/null || true)"
    if [[ -z "${start_epoch}" || "${start_epoch}" -le 0 ]]; then
      start_epoch="$(stat -c %Y "${main_log}" 2>/dev/null || true)"
    fi
  fi
fi

"${PYTHON_BIN}" "${READINESS_SCRIPT}" > "${TMP_READINESS}"

"${PYTHON_BIN}" - "${ROOT_DIR}" "${start_epoch}" "${MAIN_SERVICE}" "${BOOST_SERVICE}" "${RESUME_SERVICE}" <<'PY'
from __future__ import annotations

import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd


root = Path(sys.argv[1])
start_epoch = float(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else None
main_service = sys.argv[3] if len(sys.argv) > 3 else "agent9-lightcurves.service"
boost_service = sys.argv[4] if len(sys.argv) > 4 else "agent9-kepler-boost-a.service"
resume_service = sys.argv[5] if len(sys.argv) > 5 else "agent9-tess-resume.service"

coverage_path = root / "raw_data" / "light_curves" / "lightcurve_coverage_by_mission.csv"
agent9_dir = root / "raw_data" / "light_curves" / "agent9"
k2_dir = root / "raw_data" / "k2_lightcurves"
cache_dir = Path.home() / ".lightkurve"


def gb(value: float) -> float:
    return value / 1_000_000_000


def fmt_gb(value: float) -> str:
    return f"{gb(value):.2f} GB"


def fmt_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "unknown"
    seconds = int(seconds)
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    parts = []
    if days:
        parts.append(f"{days}d")
    if hours or days:
        parts.append(f"{hours}h")
    if minutes or hours or days:
        parts.append(f"{minutes}m")
    parts.append(f"{secs}s")
    return " ".join(parts)


def dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        out = subprocess.check_output(["du", "-sb", str(path)], text=True, stderr=subprocess.DEVNULL)
        return int(out.split()[0])
    except Exception:
        total = 0
        for item in path.rglob("*"):
            try:
                if item.is_file():
                    total += item.stat().st_size
            except OSError:
                pass
        return total


def recent_bytes(paths: list[Path], minutes: int) -> int:
    cutoff = time.time() - minutes * 60
    total = 0
    for base in paths:
        if not base.exists():
            continue
        for item in base.rglob("*"):
            try:
                if item.is_file() and item.stat().st_mtime >= cutoff:
                    total += item.stat().st_size
            except OSError:
                pass
    return total


def service_state(service: str) -> str:
    try:
        out = subprocess.check_output(
            ["systemctl", "--user", "is-active", service],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out and out != "unknown":
            return out
    except Exception:
        pass

    fallback_patterns = {
        main_service: "run_agent9_all_lightcurves.sh",
        boost_service: "run_agent9_kepler_boost_lane.sh",
        resume_service: "run_agent9_tess_resume.sh",
    }
    pattern = fallback_patterns.get(service)
    if pattern:
        try:
            subprocess.check_call(["pgrep", "-f", pattern], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return "running(ps)"
        except Exception:
            return "not-found(ps)"
    return "unknown"


summary = pd.read_csv(coverage_path)
total_rows = int(summary["rows_total"].sum())
done_rows = int(summary["rows_with_agent9_view"].sum())
remaining_rows = max(total_rows - done_rows, 0)
completion = (100 * done_rows / total_rows) if total_rows else 0

now = datetime.now()
elapsed = None
row_rate = None
eta_by_rows = None
finish_by_rows = None
if start_epoch:
    elapsed = max((now - datetime.fromtimestamp(start_epoch)).total_seconds(), 0)
    if elapsed > 0 and done_rows > 0:
        row_rate = done_rows / (elapsed / 3600)
        eta_by_rows = remaining_rows / row_rate * 3600 if row_rate > 0 else None
        finish_by_rows = now + timedelta(seconds=eta_by_rows) if eta_by_rows is not None else None

agent9_size = dir_size(agent9_dir)
k2_size = dir_size(k2_dir)
cache_size = dir_size(cache_dir)
produced_size = agent9_size + k2_size
ratio = done_rows / total_rows if total_rows else 0
estimated_total_size = produced_size / ratio if ratio > 0 else 0
estimated_remaining_size = max(estimated_total_size - produced_size, 0)

recent_product_30 = recent_bytes([agent9_dir, k2_dir], 30)
recent_product_60 = recent_bytes([agent9_dir, k2_dir], 60)
recent_cache_30 = recent_bytes([cache_dir], 30)
recent_cache_60 = recent_bytes([cache_dir], 60)
recent_30 = recent_product_30 + recent_cache_30
recent_60 = recent_product_60 + recent_cache_60
rate_30 = recent_30 / 30 if recent_30 else 0
rate_60 = recent_60 / 60 if recent_60 else 0
eta_by_bytes_30 = (estimated_remaining_size / rate_30) * 60 if rate_30 > 0 else None
eta_by_bytes_60 = (estimated_remaining_size / rate_60) * 60 if rate_60 > 0 else None

disk = shutil.disk_usage(root)

print("Agent 9 light-curve progress")
print("=" * 34)
print(f"main_service:  {main_service} ({service_state(main_service)})")
print(f"boost_service: {boost_service} ({service_state(boost_service)})")
print(f"resume_service:{resume_service} ({service_state(resume_service)})")
print(f"now:           {now.strftime('%Y-%m-%d %H:%M:%S')}")
if start_epoch:
    print(f"started_at:    {datetime.fromtimestamp(start_epoch).strftime('%Y-%m-%d %H:%M:%S')}")
print(f"elapsed:       {fmt_duration(elapsed)}")
print()

print("Row coverage")
print("-" * 34)
for row in summary.sort_values("source_mission").itertuples(index=False):
    print(
        f"{row.source_mission:7s} "
        f"views {int(row.rows_with_agent9_view):5d}/{int(row.rows_total):5d} "
        f"({float(row.view_coverage_pct):6.2f}%) | "
        f"raw {int(row.rows_with_raw_lightcurve):5d}/{int(row.rows_total):5d} "
        f"({float(row.raw_coverage_pct):6.2f}%)"
    )
print(f"TOTAL   views {done_rows:5d}/{total_rows:5d} ({completion:6.2f}%)")
print(f"remaining_rows: {remaining_rows}")
if row_rate is not None:
    print(f"avg_row_rate_since_start: {row_rate:.1f} rows/hour")
    print(f"eta_by_rows: {fmt_duration(eta_by_rows)}")
    if finish_by_rows is not None:
        print(f"estimated_finish_by_rows: {finish_by_rows.strftime('%Y-%m-%d %H:%M:%S')}")
print()

print("Disk and GB estimate")
print("-" * 34)
print(f"agent9_data_done:     {fmt_gb(agent9_size)}")
print(f"k2_raw_data_done:     {fmt_gb(k2_size)}")
print(f"produced_total_done:  {fmt_gb(produced_size)}")
print(f"lightkurve_cache:     {fmt_gb(cache_size)}")
print(f"estimated_total_data: {fmt_gb(estimated_total_size)}")
print(f"estimated_remaining:  {fmt_gb(estimated_remaining_size)}")
print(f"disk_free:            {fmt_gb(disk.free)}")
print()

print("Recent write speed")
print("-" * 34)
print(f"last_30m: {fmt_gb(recent_30)} written, {gb(rate_30) * 60:.2f} GB/hour")
print(f"          products={fmt_gb(recent_product_30)}, cache={fmt_gb(recent_cache_30)}")
print(f"last_60m: {fmt_gb(recent_60)} written, {gb(rate_60) * 60:.2f} GB/hour")
print(f"          products={fmt_gb(recent_product_60)}, cache={fmt_gb(recent_cache_60)}")
print(f"eta_by_last_30m_speed: {fmt_duration(eta_by_bytes_30)}")
print(f"eta_by_last_60m_speed: {fmt_duration(eta_by_bytes_60)}")
print()

print("Notes")
print("-" * 34)
print("GB remaining is estimated from current produced size / completed row ratio.")
if int(summary.loc[summary["source_mission"].eq("TESS"), "rows_with_agent9_view"].sum()) == 0:
    print("TESS has no completed rows yet, so total GB and ETA can change after TESS starts.")
else:
    print("TESS is active; ETA is now more reliable by rows than by GB because TESS uses Lightkurve cache.")
print(f"coverage_report: {root / 'raw_data' / 'light_curves' / 'lightcurve_readiness_report.md'}")
PY
