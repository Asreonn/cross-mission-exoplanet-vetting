"""Recompute per-agent OOF ROC-AUC for a pipeline run, straight from its predictions.

The manuscripts quote the individual agents' out-of-fold AUCs, including A9 and
A10, which exist only in the archived Full-A10 run. Those two numbers had no
summary file anywhere -- they were carried in prose alone, which is how one of
them came to be written as 0.6529 when the data says 0.6528. Writing them to a
summary makes them checkable by `check_manuscript_numbers.py` like every other
figure in the paper.

Run:
    python3 scripts/build_agent_oof_summary.py                 # both runs
    python3 scripts/build_agent_oof_summary.py --run <name>    # one run
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from sklearn.metrics import roc_auc_score

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_registry import ARCHIVED_RUNS, CANONICAL_RUN

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS = (CANONICAL_RUN, *ARCHIVED_RUNS)


def build(run: str) -> Path | None:
    results = REPO_ROOT / "runs" / run / "results"
    oof, schema_path = results / "meta_dataset_oof.csv", results / "meta_dataset_schema.json"
    if not (oof.exists() and schema_path.exists()):
        print(f"skip {run}: no OOF dataset")
        return None

    columns = json.loads(schema_path.read_text(encoding="utf-8"))["oof_prediction_columns"]
    with oof.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    labels = [int(float(row["target"])) for row in rows]

    out = results / "agent_oof_summary.csv"
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["agent", "n", "positives", "oof_roc_auc"])
        for column in columns:
            scores = [float(row[column]) for row in rows]
            writer.writerow([
                column.removesuffix("_oof_probability"),
                len(labels),
                sum(labels),
                f"{roc_auc_score(labels, scores):.6f}",
            ])
    print(f"wrote {out.relative_to(REPO_ROOT)}  ({len(columns)} agents, n={len(labels)})")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", choices=RUNS, help="build one run instead of all")
    args = ap.parse_args()
    for run in ([args.run] if args.run else RUNS):
        build(run)


if __name__ == "__main__":
    main()
