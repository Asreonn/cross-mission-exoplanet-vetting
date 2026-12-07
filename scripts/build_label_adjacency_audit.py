#!/usr/bin/env python3.12
"""What the Robovetter disposition flags were worth to each architecture.

Two of the raw catalog columns -- `fp_flag_co` (centroid offset) and `fp_flag_ss` (stellar
eclipse) -- are outputs of the Kepler Robovetter, the same machinery that assigned the
dispositions this study uses as ground truth (Mullally et al. 2016). They are populated for
Kepler alone: every K2 and TESS row carries no value at all. A model that reads them is partly
reconstructing the label-generating process rather than the astrophysics.

Neither the agent layer nor the meta-model nor the baseline reads them any more; see
`EXCLUDED_LABEL_ADJACENT_FEATURES` in `pipeline_2/scripts/config.py`. This script measures
what removing them cost, and it has to measure it on *both* architectures under one set of
folds, because that is the whole point: the flags were worth very little to a model that also
has eight physical agents, and almost everything to a single flat model that does not.

The 2x2 it writes is the evidence behind section 4.2:

                      without flags        with flags
    flat baseline     <collapses>          <looks competitive>
    agent stack       <barely moves>       <barely moves>

    python scripts/build_label_adjacency_audit.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_registry import CANONICAL_RUN

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pipeline_2" / "scripts"))
from config import EXCLUDED_LABEL_ADJACENT_FEATURES, PROCESSED_DATA_PATH  # noqa: E402

RUN = REPO / "runs" / CANONICAL_RUN / "results"
META_OOF = RUN / "meta_dataset_oof.csv"
SCHEMA = RUN / "meta_dataset_schema.json"
OUT_COVER = RUN / "label_adjacent_flag_coverage.csv"
OUT_ABLATE = RUN / "label_adjacent_flag_ablation.csv"

META_COLS = {"row_index", "target", "host_star_id", "source_mission"}
RAW_FLAGS = ["fp_flag_co", "fp_flag_ss", "fp_flag_co_available", "fp_flag_ss_available"]
SEED = 42
FOLDS = 5
MISSIONS = ["ALL", "Kepler", "K2", "TESS"]


def recall_at_p99(y: np.ndarray, score: np.ndarray) -> float:
    precision, recall, _ = precision_recall_curve(y, score)
    eligible = precision[:-1] >= 0.99
    return float(np.max(recall[:-1] * eligible)) if eligible.any() else 0.0


def scored(frame: pd.DataFrame, columns: list[str], y: np.ndarray,
           groups: np.ndarray) -> np.ndarray:
    model = LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                           random_state=SEED, n_jobs=1, verbose=-1)
    return cross_val_predict(model, frame[columns], y, cv=GroupKFold(n_splits=FOLDS),
                             groups=groups, method="predict_proba", n_jobs=1)[:, 1]


def main() -> int:
    raw = pd.read_csv(PROCESSED_DATA_PATH, low_memory=False).reset_index(names="row_index")

    # --- 1. coverage: who carries these flags at all, and how aligned are they with the label
    coverage = []
    for column in ("fp_flag_co", "fp_flag_ss"):
        for mission in MISSIONS[1:]:
            subset = raw[raw["source_mission"] == mission]
            present = subset[column].notna()
            raised = subset[column].fillna(0) > 0
            coverage.append({
                "flag": column,
                "mission": mission,
                "n": len(subset),
                "n_present": int(present.sum()),
                "n_raised": int(raised.sum()),
                "planet_rate_when_raised": (
                    float(subset.loc[raised, "target"].mean()) if raised.any() else float("nan")
                ),
                "mission_planet_rate": float(subset["target"].mean()),
            })
    pd.DataFrame(coverage).to_csv(OUT_COVER, index=False)
    print(f"coverage -> {OUT_COVER.relative_to(REPO)}")

    # --- 2. the 2x2 ------------------------------------------------------------------------
    if not META_OOF.exists():
        print(f"\nSKIPPED the architecture arms: {META_OOF.relative_to(REPO)} does not exist "
              "yet. Run the pipeline first.")
        return 1

    meta = pd.read_csv(META_OOF)
    stack_features = [c for c in meta.columns if c not in META_COLS]
    leaked = set(EXCLUDED_LABEL_ADJACENT_FEATURES) & set(stack_features)
    if leaked:
        raise SystemExit(f"the shipped meta input still carries label-adjacent columns: {leaked}")
    print(f"shipped meta input: {len(stack_features)} features, none label-adjacent")

    # The stack's "with flags" arm is the shipped input plus the four raw flag columns, so the
    # only difference between the two stack arms is the flags themselves -- same agents, same
    # folds, same everything else.
    joined = meta.merge(raw[["row_index", *RAW_FLAGS]], on="row_index", validate="one_to_one")
    for column in RAW_FLAGS:
        joined[column] = pd.to_numeric(joined[column], errors="coerce").fillna(-1.0)

    flat_features = [c for c in raw.columns
                     if c not in META_COLS and c not in EXCLUDED_LABEL_ADJACENT_FEATURES]
    flat_joined = raw.copy()
    for column in RAW_FLAGS:
        flat_joined[column] = pd.to_numeric(flat_joined[column], errors="coerce").fillna(-1.0)

    arms = {
        ("flat_baseline", "without_flags"): (flat_joined, flat_features),
        ("flat_baseline", "with_flags"): (flat_joined, [*flat_features, *RAW_FLAGS]),
        ("agent_stack", "without_flags"): (joined, stack_features),
        ("agent_stack", "with_flags"): (joined, [*stack_features, *RAW_FLAGS]),
    }

    rows = []
    for scope in MISSIONS:
        for (architecture, arm), (frame, columns) in arms.items():
            mask = (slice(None) if scope == "ALL"
                    else (frame["source_mission"] == scope).to_numpy())
            subset = frame if scope == "ALL" else frame[mask]
            y = subset["target"].to_numpy()
            groups = subset["host_star_id"].astype(str).to_numpy()
            score = scored(subset, columns, y, groups)
            rows.append({
                "scope": scope,
                "architecture": architecture,
                "arm": arm,
                "n": int(len(y)),
                "n_features": len(columns),
                "roc_auc": float(roc_auc_score(y, score)),
                "recall_at_p99": recall_at_p99(y, score),
            })
            print(f"  {scope:7s} {architecture:14s} {arm:14s} "
                  f"ROC-AUC {rows[-1]['roc_auc']:.4f}  "
                  f"R@P0.99 {rows[-1]['recall_at_p99']:.4f}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUT_ABLATE, index=False)

    print("\nwhat the flags were worth (R@P0.99, with minus without):")
    for scope in MISSIONS:
        block = table[table["scope"] == scope]
        for architecture in ("flat_baseline", "agent_stack"):
            pair = block[block["architecture"] == architecture].set_index("arm")
            delta = pair.loc["with_flags", "recall_at_p99"] - pair.loc["without_flags", "recall_at_p99"]
            print(f"  {scope:7s} {architecture:14s} {delta:+.4f}")

    print(f"\n{OUT_ABLATE.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
