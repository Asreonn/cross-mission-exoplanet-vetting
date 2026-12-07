#!/usr/bin/env python3.12
"""Per-mission out-of-fold ROC-AUC for each agent, canonical run and its predecessor.

`build_agent_oof_summary.py` gives one pooled number per agent. That hides the fact that an
agent can be strong pooled and useless on a single mission -- which is exactly what happened
to the flag-reading version of agent 8, whose TESS ROC-AUC was 0.5817 because the Robovetter
flags do not exist for TESS. Section 3.3 quotes that comparison, so it needs a source file.

Both runs are read: the canonical one and the superseded 2026-08-17 configuration, so that the
before/after for agent 8 is a lookup rather than a recomputation.

    python scripts/build_agent_mission_summary.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_registry import ARCHIVED_RUNS, CANONICAL_RUN

REPO = Path(__file__).resolve().parent.parent
SUFFIX = "_oof_probability"
MISSIONS = ["Kepler", "K2", "TESS"]


def rows_for(run: str) -> list[dict]:
    path = REPO / "runs" / run / "results" / "meta_dataset_oof.csv"
    if not path.exists():
        print(f"  skip {run}: no meta dataset")
        return []
    frame = pd.read_csv(path)
    if "source_mission" not in frame.columns:
        print(f"  skip {run}: no mission column")
        return []

    out = []
    for column in [c for c in frame.columns if c.endswith(SUFFIX)]:
        agent = column[: -len(SUFFIX)]
        for scope in ["ALL", *MISSIONS]:
            block = frame if scope == "ALL" else frame[frame["source_mission"] == scope]
            if block["target"].nunique() < 2:
                continue
            out.append({
                "run": run,
                "agent": agent,
                "scope": scope,
                "n": int(len(block)),
                "positives": int(block["target"].sum()),
                "oof_roc_auc": float(roc_auc_score(block["target"], block[column])),
            })
    return out


def main() -> int:
    rows: list[dict] = []
    for run in (CANONICAL_RUN, *ARCHIVED_RUNS):
        rows.extend(rows_for(run))
    if not rows:
        print("no runs readable")
        return 1

    table = pd.DataFrame(rows)
    out = REPO / "runs" / CANONICAL_RUN / "results" / "agent_mission_summary.csv"
    table.to_csv(out, index=False)

    canonical = table[table["run"] == CANONICAL_RUN]
    wide = canonical.pivot(index="agent", columns="scope", values="oof_roc_auc")
    print(wide[["ALL", *MISSIONS]].round(4).to_string())

    # the before/after that section 3.3 quotes
    print("\nagent 8, canonical vs superseded:")
    for run in (CANONICAL_RUN, *ARCHIVED_RUNS):
        block = table[(table["run"] == run) & (table["agent"] == "agent_8_false_positive")]
        if block.empty:
            continue
        by = block.set_index("scope")["oof_roc_auc"]
        print(f"  {run:24s} " + "  ".join(
            f"{k}={by[k]:.4f}" for k in ["ALL", *MISSIONS] if k in by))

    print(f"\n{out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
