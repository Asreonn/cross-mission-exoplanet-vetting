#!/usr/bin/env python3.12
"""How much data each evidence class costs per object.

Section 4.5 argues that light-curve and pixel evidence should be applied as a targeted cascade
rather than blanket-applied, and the argument rests on an input-volume ratio. That ratio was
previously quoted without a source file. This script measures it from what is actually on disk
so the number in the paper can be checked.

It is a statement about **input volume only** -- not about download time, storage cost, or
compute. Those are larger still for light curves, but they are not what this measures.

    python scripts/measure_input_volume.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_registry import CANONICAL_RUN

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "runs" / CANONICAL_RUN / "results" / "input_volume.csv"

CATALOG_FILES = ("kepler.csv", "k2.csv", "tess.csv")
LIGHT_CURVE_ROOTS = ("raw_data/light_curves", "raw_data/k2_lightcurves")
PRODUCT_SUFFIXES = {".fits", ".fit", ".gz"}


def main() -> int:
    rows = []

    catalog_bytes = 0
    catalog_rows = 0
    for name in CATALOG_FILES:
        path = REPO / "raw_data" / name
        if not path.exists():
            print(f"  missing {name}, skipped")
            continue
        # header line does not describe an object
        n = sum(1 for _ in path.open(errors="ignore")) - 1
        catalog_bytes += path.stat().st_size
        catalog_rows += n
        rows.append({
            "evidence_class": "catalog",
            "source": name,
            "n_units": n,
            "unit": "object",
            "total_bytes": path.stat().st_size,
            "bytes_per_unit": path.stat().st_size / max(n, 1),
        })

    product_bytes = 0
    product_files = 0
    targets: set[str] = set()
    for root_name in LIGHT_CURVE_ROOTS:
        root = REPO / root_name
        if not root.exists():
            continue
        subtotal, subfiles = 0, 0
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in PRODUCT_SUFFIXES:
                subtotal += path.stat().st_size
                subfiles += 1
                targets.add(str(path.parent))
        product_bytes += subtotal
        product_files += subfiles
        rows.append({
            "evidence_class": "light_curve_pixel",
            "source": root_name,
            "n_units": subfiles,
            "unit": "product file",
            "total_bytes": subtotal,
            "bytes_per_unit": subtotal / max(subfiles, 1),
        })

    per_object = catalog_bytes / max(catalog_rows, 1)
    per_target = product_bytes / max(len(targets), 1)
    rows.append({
        "evidence_class": "catalog", "source": "ALL", "n_units": catalog_rows,
        "unit": "object", "total_bytes": catalog_bytes, "bytes_per_unit": per_object,
    })
    rows.append({
        "evidence_class": "light_curve_pixel", "source": "ALL", "n_units": len(targets),
        "unit": "target", "total_bytes": product_bytes, "bytes_per_unit": per_target,
    })
    rows.append({
        "evidence_class": "ratio", "source": "light_curve_pixel / catalog",
        "n_units": 0, "unit": "x", "total_bytes": 0,
        "bytes_per_unit": per_target / max(per_object, 1e-9),
    })

    table = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)

    print(f"catalog            {catalog_rows:>7,} objects  "
          f"{catalog_bytes/1e6:>7.2f} MB total  {per_object/1024:>6.2f} KB per object")
    print(f"light curve/pixel  {len(targets):>7,} targets  "
          f"{product_bytes/1e9:>7.2f} GB total  {per_target/1e6:>6.2f} MB per target")
    print(f"ratio              {per_target/max(per_object, 1e-9):,.0f}x by input volume")
    print(f"\n{OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
