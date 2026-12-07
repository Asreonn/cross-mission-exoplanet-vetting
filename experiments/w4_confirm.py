"""Confirmation of W4 finalists on seeds not used during selection."""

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

CONFIRM_SEEDS = (7, 101, 2024)
PROGRESS = REPO / "experiments" / "reports" / "_w4_progress.json"
IMP_PATH = REPO / "experiments" / "reports" / "_w4_importance.json"
ID_COLS = ("row_index", "host_star_id", "source_mission", "target")


def main():
    meta = pd.read_csv(REPO / "runs" / "2026-09-17_catalog_v2" / "results" / "meta_dataset_oof.csv")
    base = [c for c in meta.columns if c not in ID_COLS]
    ex = build_extra(meta)
    depth = THEMES["depth"]
    imp = pd.read_json(IMP_PATH)
    ranked = imp.sort_values("perm_roc_drop", ascending=False)["feature"].tolist()

    configs = {
        "baseline_110": base,
        "batch_depth": base + depth,
        "prune_bottom_40_from_115": ranked[: len(ranked) - 40],
        "depth_features_positive_perm": [c for c in base + depth
                                         if c not in depth
                                         or imp.set_index("feature")["perm_roc_drop"].get(c, 0.0) > 0],
    }

    prev = json.loads(PROGRESS.read_text())
    done = {r["variant"] for r in prev["results"]}
    records = []
    for name, feat in configs.items():
        cname = f"CONFIRM_{name}"
        if cname in done:
            print("skip", cname)
            continue
        h = Harness(extra_frame=ex, features=feat)
        records.append(h.run(cname, lgbm_factory(), seeds=CONFIRM_SEEDS,
                             note="confirmation seeds 7/101/2024, not used for selection"))
    prev["results"].extend(records)
    PROGRESS.write_text(json.dumps(prev, indent=2, default=float))
    print("wrote confirmation records")


if __name__ == "__main__":
    main()
