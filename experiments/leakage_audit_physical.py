#!/usr/bin/env python3.12
"""Leakage sensitivity analysis (Table 9) on the physical-host outer folds.

Four arms, one shared fold set (the five GroupKFold(5) outer folds on
``physical_host_group_id`` used by ``experiments/physical_host_full.py``):

    flat LightGBM   40 raw catalog columns          (flags excluded)
    flat LightGBM   40 + 4 raw Robovetter flag cols (flags included; invalid contrast)
    agent stack     nested 110-column matrix        (flags excluded)
    agent stack     nested 110 + 4 flag columns     (flags included; invalid contrast)

The agent-stack arms read the nested agent features of seed 42 from the physical-host
run cache, so no agent ever sees an outer-test host. Every arm is trained on the pooled
outer-train rows and scored once on the outer-test rows; mission rows are evaluated on the
pooled out-of-fold vector. The LightGBM settings follow scripts/build_label_adjacency_audit.py
(400 trees, learning rate 0.05, 31 leaves, seed 42).

    python experiments/leakage_audit_physical.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "experiments" / "harness"))
sys.path.insert(0, str(REPO / "pipeline_2" / "scripts"))

import physical_host_full as phf  # noqa: E402
from harness import recall_at_precision  # noqa: E402
from config import EXCLUDED_LABEL_ADJACENT_FEATURES  # noqa: E402

RAW_FLAGS = ["fp_flag_co", "fp_flag_ss", "fp_flag_co_available", "fp_flag_ss_available"]
META_COLS = {"row_index", "target", "host_star_id", "source_mission", phf.GROUP_COL}
SEED = 42
OUT_CSV = phf.OUT_DIR / "leakage_audit.csv"


def model() -> LGBMClassifier:
    return LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                          random_state=SEED, n_jobs=4, verbose=-1)


def main() -> int:
    data = phf.load_data()
    meta, raw, y, folds = data["meta"], data["raw"], data["y"], data["folds"]
    columns = pd.read_csv(phf.PROCESSED_DATA_PATH, nrows=1).columns
    flat_features = [c for c in columns
                     if c not in META_COLS and c not in EXCLUDED_LABEL_ADJACENT_FEATURES
                     and c != "row_index"]
    processed = raw  # labeled transit candidates, host features from the full catalog
    flags = processed[RAW_FLAGS].apply(pd.to_numeric, errors="coerce").fillna(-1.0)
    # the same fixed -1 sentinel as the agent-stack arms
    flat = phf.as_model_frame(processed[flat_features])

    arms = {("flat_lightgbm", "excluded"): None, ("flat_lightgbm", "included"): None,
            ("agent_stack", "excluded"): None, ("agent_stack", "included"): None}
    scores = {k: np.full(len(meta), np.nan) for k in arms}
    n_features = {}

    for fold, (tr, te) in enumerate(folds):
        # flat arms
        for arm in ("excluded", "included"):
            X = flat if arm == "excluded" else pd.concat([flat, flags], axis=1)
            n_features[("flat_lightgbm", arm)] = X.shape[1]
            m = model()
            m.fit(X.iloc[tr], y[tr])
            scores[("flat_lightgbm", arm)][te] = m.predict_proba(X.iloc[te])[:, 1]
        # agent-stack arms from the nested seed-42 agent features
        train_probs, test_probs = phf.load_or_fit_agents(
            data, y, tr, te, SEED, fold, "real", "ensemble", phf.CACHE_DIR)
        mats = phf.fold_matrices(data, tr, te, train_probs, test_probs)
        Xtr = phf.as_model_frame(mats["X110_tr"])
        Xte = phf.as_model_frame(mats["X110_te"])
        for arm in ("excluded", "included"):
            if arm == "included":
                Xtr_ = pd.concat([Xtr, flags.iloc[tr].reset_index(drop=True)], axis=1)
                Xte_ = pd.concat([Xte, flags.iloc[te].reset_index(drop=True)], axis=1)
            else:
                Xtr_, Xte_ = Xtr, Xte
            n_features[("agent_stack", arm)] = Xtr_.shape[1]
            m = model()
            m.fit(Xtr_, y[tr])
            scores[("agent_stack", arm)][te] = m.predict_proba(Xte_)[:, 1]

    rows = []
    for (arch, arm), vec in scores.items():
        if np.isnan(vec).any():
            raise AssertionError(f"incomplete OOF for {arch}/{arm}")
        row = {"architecture": arch, "flags": arm, "n_features": n_features[(arch, arm)],
               "pooled_roc_auc": float(roc_auc_score(y, vec)),
               "pooled_recall_at_p990": recall_at_precision(y, vec, 0.99)}
        for mission in phf.MISSIONS:
            mask = (meta["source_mission"] == mission).to_numpy()
            row[f"{mission}_roc_auc"] = float(roc_auc_score(y[mask], vec[mask]))
            row[f"{mission}_recall_at_p990"] = recall_at_precision(y[mask], vec[mask], 0.99)
        rows.append(row)
    table = pd.DataFrame(rows)
    phf.OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_CSV, index=False)
    print(table.to_string(index=False))
    coverage = []
    for column in ("fp_flag_co", "fp_flag_ss"):
        for mission in phf.MISSIONS:
            sub = processed[processed["source_mission"] == mission]
            raised = pd.to_numeric(sub[column], errors="coerce").fillna(0) > 0
            coverage.append({"flag": column, "mission": mission,
                             "n_present": int(sub[column].notna().sum()),
                             "n_raised": int(raised.sum()),
                             "planet_rate_when_raised": float(sub.loc[raised, "target"].mean())
                             if raised.any() else None})
    (phf.OUT_DIR / "leakage_flag_coverage.json").write_text(
        json.dumps(coverage, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_CSV.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
