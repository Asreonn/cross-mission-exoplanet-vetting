#!/usr/bin/env python3.12
"""Validate or rebuild the four stages of the catalog dataset.

    raw_data/{kepler,k2pandc,tess}.csv
      └─ data_prep/phase1_merge_standardize.py  → processed_data/phase1_merged.csv
      └─ data_prep/phase2_enrich.py             → processed_data/phase2_enriched.csv
      └─ data_prep/phase0_outlier_cleaning.py   → processed_data/phase2_cleaned.csv
      └─ data_prep/phase3_impute.py             → processed_data/phase3_final.csv

`--check` inspects the checked-in snapshots without writing to them.
`--build --yes` overwrites the processed tables. Use a separate checkout to
compare a rebuild with the snapshots used by the archived evaluations.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
MERGE_DIR = REPO_ROOT / "data_prep"
PROCESSED = REPO_ROOT / "processed_data"
RAW = REPO_ROOT / "raw_data"

# (script, output); order matters.
STAGES: list[tuple[str, Path]] = [
    ("phase1_merge_standardize.py", PROCESSED / "phase1_merged.csv"),
    ("phase2_enrich.py", PROCESSED / "phase2_enriched.csv"),
    ("phase0_outlier_cleaning.py", PROCESSED / "phase2_cleaned.csv"),
    ("phase3_impute.py", PROCESSED / "phase3_final.csv"),
]

# k2.csv used to be listed here as a fourth raw input. It was never K2 data --
# an unrelated PDF with a .csv extension -- so requiring it made the lineage
# check fail on a file the pipeline neither reads nor needs.
RAW_INPUTS = ["kepler.csv", "k2pandc.csv", "tess.csv"]

# Row index that clean_phase3.py treated as a special case: EPIC 207517400 has no
# downloadable light curve, so it is added by hand to the `has_agent9_seed == False`
# rows of the agent-9 manifest.
MISSING_LIGHTCURVE_ROW_INDEX = 8063
MISSING_LIGHTCURVE_EPIC = "207517400"
AGENT9_MANIFEST = (
    REPO_ROOT
    / "case_studies"
    / "case_08_transit_diagnostic_agent"
    / "results"
    / "agent9_manifest.csv"
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(path: Path) -> dict[str, object]:
    if not path.exists():
        return {"exists": False}
    df = pd.read_csv(path, low_memory=False)
    return {
        "exists": True,
        "rows": len(df),
        "cols": len(df.columns),
        "nan": int(df.isna().sum().sum()),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    }


def check() -> int:
    """Check the on-disk chain without writing anything. Exit code 1 on any deviation."""
    problems: list[str] = []

    print("=" * 78)
    print("DATA LINEAGE CHECK  (--check: no file is written)")
    print("=" * 78)

    print("\n[raw inputs]")
    for name in RAW_INPUTS:
        p = RAW / name
        print(f"  {'OK     ' if p.exists() else 'MISSING'} raw_data/{name}")
        if not p.exists():
            problems.append(f"missing raw input: {name}")

    print("\n[stage outputs]")
    info: dict[str, dict[str, object]] = {}
    for script, out in STAGES:
        d = describe(out)
        info[out.name] = d
        if not d["exists"]:
            print(f"  MISSING {out.name:22s} (written by data_prep/{script})")
            problems.append(f"missing output: {out.name}")
            continue
        print(
            f"  OK      {out.name:22s} rows={d['rows']:6,} cols={d['cols']:3} NaN={d['nan']:8,} sha={d['sha256'][:12]}…"
        )

    cleaned = info.get("phase2_cleaned.csv", {})
    final = info.get("phase3_final.csv", {})

    print("\n[lineage consistency]")

    # 1) phase3 identical to phase2_cleaned would mean imputation was not applied
    if cleaned.get("exists") and final.get("exists"):
        if cleaned["sha256"] == final["sha256"]:
            print("  FAILED  phase3_final.csv is byte-identical to phase2_cleaned.csv")
            print("          it is not the output of phase3_impute.py; imputation was not applied.")
            problems.append("phase3_final == phase2_cleaned (no imputation)")
        else:
            print("  OK      phase3_final.csv differs from phase2_cleaned.csv")

    # 2) phase3_impute.py 0 NaN garanti eder — disk bunu tutuyor mu?
    if final.get("exists"):
        if final["nan"] != 0:
            print(
                f"  FAILED  phase3_final.csv has {final['nan']:,} NaN; phase3_impute.py leaves none"
            )
            print("          so this file was not written by phase3_impute.py.")
            problems.append(f"phase3_final NaN={final['nan']} (beklenen 0)")
        else:
            print("  OK      phase3_final.csv has no NaN (imputation applied)")

    # 3) Stale logs from earlier data generations; logs marked INVALID in their header are accepted.
    print("\n[stale logs]")
    for log in sorted(MERGE_DIR.glob("*_output.log")):
        text = log.read_text(encoding="utf-8", errors="ignore")
        if "INVALID" in text:
            print(f"  OK      {log.name}: stale, marked INVALID")
        elif "/home/asoron/" in text:
            print(
                f"  FAILED  {log.name}: from an earlier data generation (2025-10, 21,270 rows)"
            )
            problems.append(f"stale log: {log.name} (not marked INVALID)")

    print("\n" + "=" * 78)
    if problems:
        print(f"RESULT: {len(problems)} deviation(s) found\n")
        for p in problems:
            print(f"  - {p}")
        print("\nTo rebuild:  python3.12 build_dataset.py --build --yes")
        print(
            "WARNING: --build overwrites the canonical data and invalidates all existing results."
        )
        return 1
    print("RESULT: lineage consistent")
    return 0


def build(yes: bool) -> int:
    """Run the chain from the raw inputs. Overwrites the canonical processed data."""
    if not yes:
        print("WARNING: --build overwrites the canonical processed_data/*.csv files and")
        print("         invalidates every trained model, metric and figure.")
        print("         Add --yes to confirm.")
        return 2

    for script, out in STAGES:
        path = MERGE_DIR / script
        print(f"\n{'=' * 78}\n>>> {script}  →  {out.name}\n{'=' * 78}")
        proc = subprocess.run([sys.executable, str(path)], cwd=REPO_ROOT)
        if proc.returncode != 0:
            print(
                f"\nFAILED: {script} (exit {proc.returncode}); chain stopped."
            )
            return proc.returncode

    print("\n" + "=" * 78)
    print("Chain complete. Verification:")
    return check()


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Check or rebuild the raw_data -> phase1 -> phase2 -> phase3 data chain.",
        epilog="Default --check writes nothing and reports deviations only.",
    )
    g = ap.add_mutually_exclusive_group()
    g.add_argument(
        "--check", action="store_true", help="(default) check the chain without writing"
    )
    g.add_argument(
        "--build",
        action="store_true",
        help="run the chain; overwrites the canonical data",
    )
    ap.add_argument("--yes", action="store_true", help="confirm --build")
    args = ap.parse_args()

    if args.build:
        return build(args.yes)
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
