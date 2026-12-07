#!/usr/bin/env python3.12
"""Copy the live pipeline output into its archived run directory, after a sanity gate.

`pipeline_2/results/` is a working directory: every run overwrites it. `runs/<name>/` is the
permanent record the manuscript quotes. This script moves output from the first to the second,
but only after checking that the run is not a regression -- a retrain that quietly halves the
operating-point recall should not silently become the number in the paper.

    python scripts/promote_run.py            # check and copy
    python scripts/promote_run.py --check    # check only, copy nothing
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_registry import CANONICAL_RUN, canonical_run_dir

REPO = Path(__file__).resolve().parent.parent
LIVE_RESULTS = REPO / "pipeline_2" / "results"
LIVE_MODELS = REPO / "pipeline_2" / "models"
LIVE_AGENTS = REPO / "pipeline_2" / "agents"

# A retrain that lands under these is a regression, not a result.
#
# These were first set against the 2026-08-17 run (ROC-AUC 0.9911, R@P0.99 0.7191) and had to be
# re-anchored, because that run's operating-point recall turned out to rest on a label-adjacent
# channel: agent 8 was trained on the Kepler Robovetter flags, and the meta-model read its
# probability. Measured on that run's own meta dataset under one set of folds:
#
#   as published                              ROC-AUC 0.9913   R@P0.99 0.7422  (Kepler 0.9392)
#   minus the engineered flag columns          0.9914           0.7535         (Kepler 0.9323)
#   minus agent 8's flag-trained probability   0.9797           0.4649         (Kepler 0.5106)
#
# The flag-free flat baseline scores 0.9765 / 0.4016 on the same folds. So the realistic reference
# for a leak-free catalog-only system is ROC-AUC ~0.978 and R@P0.99 ~0.46, not 0.991 / 0.72.
# The gates sit just below that pair: they still catch a real breakage, and they no longer
# demand a number that only a leak can produce.
MIN_POOLED_ROC_AUC = 0.975
MIN_POOLED_RECALL_AT_P99 = 0.45


def gate() -> tuple[bool, list[str]]:
    notes: list[str] = []
    ok = True

    nested = LIVE_RESULTS / "nested_cv_bootstrap.csv"
    if not nested.exists():
        return False, [f"missing {nested.relative_to(REPO)} -- run nested_cv_bootstrap.py first"]

    table = pd.read_csv(nested)
    pooled = table[table["scope"] == "ALL"]
    if pooled.empty:
        return False, ["nested_cv_bootstrap.csv has no pooled (ALL) row"]
    row = pooled.iloc[0]

    auc = float(row["roc_auc"])
    r99 = float(row["recall_at_p99"])
    notes.append(f"pooled nested ROC-AUC  {auc:.5f}  (gate >= {MIN_POOLED_ROC_AUC})")
    notes.append(f"pooled nested R@P0.99  {r99:.4f}   (gate >= {MIN_POOLED_RECALL_AT_P99})")
    if auc < MIN_POOLED_ROC_AUC:
        ok = False
        notes.append("  REGRESSION: pooled ROC-AUC below gate")
    if r99 < MIN_POOLED_RECALL_AT_P99:
        ok = False
        notes.append("  REGRESSION: pooled R@P0.99 below gate")

    schema = LIVE_RESULTS / "meta_dataset_schema.json"
    if schema.exists():
        payload = json.loads(schema.read_text())
        excluded = payload.get("label_adjacent_excluded", [])
        present = {
            column
            for key in ("engineered_feature_columns", "system_context_columns",
                        "domain_evidence_columns", "raw_catalog_columns")
            for column in payload.get(key, [])
        }
        leaked = sorted(set(excluded) & present)
        if leaked:
            ok = False
            notes.append(f"  LEAK: label-adjacent columns in the meta input: {leaked}")
        else:
            notes.append(f"label adjacency    clean ({len(excluded)} columns excluded)")

    for mission in ("Kepler", "K2", "TESS"):
        block = table[table["scope"] == mission]
        if not block.empty:
            notes.append(
                f"  {mission:7s} AUC {float(block.iloc[0]['roc_auc']):.4f}  "
                f"R@P0.99 {float(block.iloc[0]['recall_at_p99']):.4f}  "
                f"n={int(block.iloc[0]['n']):,}"
            )
    return ok, notes


def copy_tree(source: Path, target: Path, patterns: tuple[str, ...]) -> int:
    target.mkdir(parents=True, exist_ok=True)
    copied = 0
    for pattern in patterns:
        for path in sorted(source.glob(pattern)):
            if path.is_file():
                shutil.copy2(path, target / path.name)
                copied += 1
    return copied


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="run the gate, copy nothing")
    args = parser.parse_args()

    passed, notes = gate()
    print(f"sanity gate for {CANONICAL_RUN}")
    for note in notes:
        print(f"  {note}")

    if not passed:
        print("\nGATE FAILED -- nothing promoted. Investigate before quoting these numbers.")
        return 1
    print("\ngate passed")

    if args.check:
        print("(--check: no files copied)")
        return 0

    run = canonical_run_dir()
    n = copy_tree(LIVE_RESULTS, run / "results", ("*.csv", "*.json", "*.md"))
    print(f"  results -> {n} files")
    n = copy_tree(LIVE_MODELS, run / "models", ("*.pkl", "*.json"))
    print(f"  models  -> {n} files")

    # Agent fold models are ~20 GB and are reproducible from the config; only the predictions
    # and per-agent metrics are archived.
    agents = 0
    for directory in sorted(LIVE_AGENTS.glob("*/results")):
        name = directory.parent.name
        agents += copy_tree(directory, run / "agents" / name,
                            ("oof_predictions.csv", "full_model_predictions.csv", "metrics.json"))
    summary = LIVE_AGENTS / "agent_oof_summary.csv"
    if summary.exists():
        shutil.copy2(summary, run / "agents" / summary.name)
        agents += 1
    print(f"  agents  -> {agents} files")

    reports = REPO / "pipeline_2" / "reports" / "pipeline_2_meta_summary.md"
    if reports.exists():
        shutil.copy2(reports, run / "pipeline_2_meta_summary.md")
        print("  report  -> pipeline_2_meta_summary.md")

    print(f"\npromoted to {run.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
