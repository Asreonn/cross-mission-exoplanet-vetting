#!/usr/bin/env python3.12
"""Leave-one-agent-out, under the protocol the paper actually reports.

`case_studies/case_07/scripts/run_agent_ablation.py` also does a leave-one-agent-out, but it
reads the legacy top-level `agents/` tree and a single held-out split with a logistic
meta-model. Those are a different agent implementation and a different protocol, so its
numbers cannot be quoted about the current system.

This measures the same question on the canonical run: drop one agent's probability and its
derived evidence columns from the meta input, refit the reported meta-model under the same
host-grouped folds, and record what the removal cost. Everything else is held fixed.

    python scripts/build_agent_leave_one_out.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_registry import CANONICAL_RUN

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pipeline_2" / "scripts"))
from config import AGENT_CONFIGS, META_MODEL_CONFIGS, N_FOLDS, RANDOM_STATE  # noqa: E402

RUN = REPO / "runs" / CANONICAL_RUN / "results"
META_OOF = RUN / "meta_dataset_oof.csv"
OUT = RUN / "agent_leave_one_out.csv"
ID_COLS = {"row_index", "host_star_id", "source_mission", "target"}


def recall_at_p99(y: np.ndarray, score: np.ndarray) -> float:
    precision, recall, _ = precision_recall_curve(y, score)
    eligible = precision[:-1] >= 0.99
    return float(recall[:-1][eligible].max()) if eligible.any() else 0.0


def oof(frame: pd.DataFrame, columns: list[str], y: np.ndarray,
        groups: pd.Series) -> np.ndarray:
    from lightgbm import LGBMClassifier
    scores = np.zeros(len(frame), dtype=float)
    for train_idx, test_idx in GroupKFold(N_FOLDS).split(frame[columns], y, groups):
        model = LGBMClassifier(**META_MODEL_CONFIGS["lightgbm_meta"],
                               class_weight="balanced", random_state=RANDOM_STATE,
                               n_jobs=2, verbose=-1)
        model.fit(frame[columns].iloc[train_idx], y[train_idx])
        scores[test_idx] = model.predict_proba(frame[columns].iloc[test_idx])[:, 1]
    return scores


def best_f1(y: np.ndarray, score: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(f1_score(y, (score >= thresholds[int(np.nanargmax(f1))]).astype(int)))


def main() -> int:
    if not META_OOF.exists():
        print(f"missing {META_OOF.relative_to(REPO)}")
        return 1
    frame = pd.read_csv(META_OOF)
    y = frame["target"].to_numpy()
    groups = frame["host_star_id"].astype(str)
    all_features = [c for c in frame.columns if c not in ID_COLS]

    rows = []
    started = time.time()
    reference = oof(frame, all_features, y, groups)
    ref_auc = float(roc_auc_score(y, reference))
    rows.append({"removed_agent": "none (full stack)", "n_features": len(all_features),
                 "roc_auc": ref_auc, "delta_roc_auc": 0.0,
                 "avg_precision": float(average_precision_score(y, reference)),
                 "f1": best_f1(y, reference), "recall_at_p99": recall_at_p99(y, reference)})
    print(f"full stack: {len(all_features)} features, ROC-AUC {ref_auc:.4f}", flush=True)

    for agent in [a for a in AGENT_CONFIGS if f"{a}_oof_probability" in frame.columns]:
        # drop the agent's probability and every column derived from it
        kept = [c for c in all_features if agent not in c]
        scores = oof(frame, kept, y, groups)
        auc = float(roc_auc_score(y, scores))
        rows.append({"removed_agent": agent, "n_features": len(kept), "roc_auc": auc,
                     "delta_roc_auc": ref_auc - auc,
                     "avg_precision": float(average_precision_score(y, scores)),
                     "f1": best_f1(y, scores), "recall_at_p99": recall_at_p99(y, scores)})
        print(f"  without {agent:34s} {len(kept):3d} feat  ROC-AUC {auc:.4f}  "
              f"delta {ref_auc - auc:+.4f}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUT, index=False)
    print(f"\n({time.time() - started:.0f} s)")
    print("\nranked by cost of removal:")
    ranked = table[table["removed_agent"] != "none (full stack)"].sort_values(
        "delta_roc_auc", ascending=False)
    print(ranked[["removed_agent", "roc_auc", "delta_roc_auc", "recall_at_p99"]]
          .round(4).to_string(index=False))
    print(f"\n{OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
