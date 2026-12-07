"""Single-feature ablation of the 5 depth-theme candidates."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "harness"))
sys.path.insert(0, str(REPO / "experiments"))
from harness import Harness, lgbm_factory  # noqa: E402
from w4_features import THEMES, build_extra  # noqa: E402

SEEDS = (42, 1337, 2023)
PROGRESS = REPO / "experiments" / "reports" / "_w4_progress.json"
ID_COLS = ("row_index", "host_star_id", "source_mission", "target")


def main():
    meta = pd.read_csv(REPO / "runs" / "2026-09-17_catalog_v2" / "results" / "meta_dataset_oof.csv")
    base = [c for c in meta.columns if c not in ID_COLS]
    ex = build_extra(meta)
    prev = json.loads(PROGRESS.read_text())
    done = {r["variant"] for r in prev["results"]}
    records = []
    for c in THEMES["depth"]:
        name = f"ablate+{c}"
        if name in done:
            print("skip", name)
            continue
        h = Harness(extra_frame=ex, features=base + [c])
        records.append(h.run(name, lgbm_factory(), seeds=SEEDS, note="base110 + one depth feature"))
    prev["results"].extend(records)
    PROGRESS.write_text(json.dumps(prev, indent=2, default=float))
    print("wrote", len(records), "ablation records")


if __name__ == "__main__":
    main()
