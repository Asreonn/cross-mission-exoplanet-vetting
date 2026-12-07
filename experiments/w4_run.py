"""W4 feature-engineering harness runs.

Usage:
    python experiments/w4_run.py [stage ...]

Stages: baseline period depth duration snr stellar geometry missing combined allcand
Results accumulate into experiments/reports/_w4_progress.json after every run so an
interruption only costs one run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "harness"))
sys.path.insert(0, str(REPO / "experiments"))
from harness import Harness, baseline, lgbm_factory  # noqa: E402
from w4_features import THEMES, build_extra, ALL_NEW  # noqa: E402

SEEDS = (42, 1337, 2023)
PROGRESS = REPO / "experiments" / "reports" / "_w4_progress.json"
ID_COLS = ("row_index", "host_star_id", "source_mission", "target")


def load():
    meta = pd.read_csv(REPO / "runs" / "2026-09-17_catalog_v2" / "results" / "meta_dataset_oof.csv")
    base = [c for c in meta.columns if c not in ID_COLS]
    ex = build_extra(meta)
    return meta, base, ex


def save_progress(records, feat_sets):
    PROGRESS.write_text(json.dumps({
        "seeds": list(SEEDS),
        "n_rows": 10976,
        "feature_sets": feat_sets,
        "results": records,
    }, indent=2, default=float))


def main(stages: list[str]) -> None:
    meta, base, ex = load()
    records, feat_sets = [], {}
    if PROGRESS.exists():
        prev = json.loads(PROGRESS.read_text())
        records = prev.get("results", [])
        feat_sets = prev.get("feature_sets", {})
        done = {r["variant"] for r in records}
        print("resuming; already done:", sorted(done))
    else:
        done = set()

    def run_stage(name, feat_list, factory=None):
        if name in done:
            print(f"skip {name} (done)")
            return
        factory = factory or lgbm_factory()
        h = Harness(extra_frame=ex, features=feat_list)
        rec = h.run(name, factory, seeds=SEEDS)
        records.append(rec)
        feat_sets[name] = list(feat_list)
        save_progress(records, feat_sets)

    if "baseline" in stages or "all" in stages:
        run_stage("baseline_110", base)
    for theme in ("period", "depth", "duration", "snr", "stellar", "geometry", "missing"):
        if theme in stages or "all" in stages:
            run_stage(f"batch_{theme}", base + THEMES[theme])
    if "combined" in stages or "all" in stages:
        good = ["period", "depth", "duration", "snr", "stellar", "geometry", "missing"]
        run_stage("combined_all_batches", base + [c for t in good for c in THEMES[t]])
    if "allcand" in stages or "all" in stages:
        run_stage("base_plus_all_38", base + ALL_NEW)

    print("\nprogress saved to", PROGRESS)
    for r in records:
        p = next(x for x in r["metrics_mean_vector"] if x["scope"] == "ALL")
        print(f"{r['variant']:28s} feat={r['n_features']:3d} ROC={p['roc_auc']:.4f} "
              f"PR={p['pr_auc']:.4f} R@P99={p['recall_at_p990']:.4f}")


if __name__ == "__main__":
    stages = sys.argv[1:] or ["all"]
    main(stages)
