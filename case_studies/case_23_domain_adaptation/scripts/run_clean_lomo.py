"""Leave-one-mission-out transfer, with the agent layer retrained per split.

Why this exists
---------------
The original leave-one-mission-out run (`run_domain_adaptation.py`) fitted a
single ExtraTrees over the finished meta dataset. That dataset's agent columns
were produced once, by agents trained on all three missions at once. So when
TESS was "held out", every TESS row still arrived carrying probabilities from
agents that had learned from TESS -- the held-out mission leaked into the
features of its own test set through the agent layer, and the transfer number
was optimistic by an unknown amount.

This script closes that path. For each held-out mission the eight agents are
refitted from raw catalog features on the two remaining missions only; the
meta-model is then trained on those two missions and evaluated on the third.
Nothing fitted anywhere in the chain has seen a row of the held-out mission.

What is reused, and why it is safe
----------------------------------
Engineered, system-context and domain-evidence features are taken from the
existing meta dataset. They are deterministic row-wise or within-system
transforms of catalog columns -- no target, no cross-row fitting -- so
recomputing them per split would return the same values. The agent-derived
evidence columns are *not* reused: they are functions of the agent
probabilities, so they are recomputed here from the refitted agents using the
same formulas as `pipeline_2/scripts/feature_engineering.py`.

    python case_studies/case_23_domain_adaptation/scripts/run_clean_lomo.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold

REPO = Path(__file__).resolve().parents[3]
TUNING = REPO / "case_studies" / "case_10_selected_agent_hyperparameter_tuning"
sys.path.insert(0, str(TUNING / "scripts"))

from tune_selected_agents import (  # noqa: E402
    append_density_feature,
    build_pipeline,
)

sys.path.insert(0, str(REPO / "scripts"))
from run_registry import CANONICAL_RUN  # noqa: E402

PHASE3 = REPO / "processed_data" / "phase2_enriched.csv"
META = REPO / "runs" / CANONICAL_RUN / "results" / "meta_dataset_oof.csv"
SCHEMA = REPO / "runs" / CANONICAL_RUN / "results" / "meta_dataset_schema.json"
BEST = TUNING / "results" / "best_agent_params.json"
RESULTS = REPO / "case_studies" / "case_23_domain_adaptation" / "results"
OUT = RESULTS / "clean_lomo_results.csv"

SEED = 42
INNER_FOLDS = 5

#: The meta configuration the paper reports, from §3.3.
META_PARAMS = {"n_estimators": 1500, "subsample": 0.8, "random_state": SEED}


def recall_at_p99(y: np.ndarray, s: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    p, r, _ = precision_recall_curve(y, s)
    ok = p[:-1] >= 0.99
    return float(np.max(r[:-1] * ok)) if ok.any() else 0.0


def agent_probabilities(
    agents: dict, train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Out-of-fold probabilities for the training missions, plain ones for the test mission.

    The meta-model must be trained on out-of-fold agent output or it learns to
    trust in-fold memorisation; the held-out mission needs no such care, since
    no agent saw any of it.
    """
    train_out = pd.DataFrame(index=train.index)
    test_out = pd.DataFrame(index=test.index)
    folds = list(
        GroupKFold(n_splits=INNER_FOLDS).split(
            np.zeros(len(train)), train["target"], train["host_star_id"]
        )
    )

    for name, spec in agents.items():
        features = [f for f in spec["features"] if f in train.columns]
        if not features:
            continue
        column = f"{name}_oof_probability"
        Xtr, ytr = train[features], train["target"]
        oof = np.full(len(train), np.nan)
        for fit_idx, predict_idx in folds:
            model = build_pipeline(spec["model"], spec["params"], Xtr.iloc[fit_idx], SEED)
            model.fit(Xtr.iloc[fit_idx], ytr.iloc[fit_idx])
            oof[predict_idx] = model.predict_proba(Xtr.iloc[predict_idx])[:, 1]
        train_out[column] = oof

        model = build_pipeline(spec["model"], spec["params"], Xtr, SEED)
        model.fit(Xtr, ytr)
        test_out[column] = model.predict_proba(test[features])[:, 1]
        print(f"      {name:32s} ok", flush=True)

    return train_out, test_out


def evidence_columns(frame: pd.DataFrame, probs: pd.DataFrame) -> pd.DataFrame:
    """The eight agent-derived features, by the formulas feature_engineering.py uses."""
    out = pd.DataFrame(index=frame.index)

    def column(name: str, default: float = 0.0) -> pd.Series:
        if name in frame.columns:
            return frame[name].astype(float).fillna(default)
        return pd.Series(default, index=frame.index, dtype=float)

    p6 = probs["agent_6_multi_system_oof_probability"].astype(float)
    out["agent_6_multi_system_oof_centered_evidence"] = p6 - 0.5
    out["agent_6_multi_system_oof_uncertainty"] = 1.0 - (p6 - 0.5).abs() * 2.0
    gate = pd.concat(
        [
            column("agent_6_multi_system_count_evidence"),
            column("agent_6_multi_system_ttv_evidence"),
            column("sys_is_multi"),
        ],
        axis=1,
    ).max(axis=1)
    out["agent_6_multi_system_oof_gated_evidence"] = p6 * gate
    out["agent_6_multi_system_singleton_oof_veto_risk"] = (1.0 - p6) * column(
        "agent_6_multi_system_singleton_risk"
    )

    p8 = probs["agent_8_false_positive_oof_probability"].astype(float)
    out["agent_8_false_positive_oof_risk"] = 1.0 - p8
    out["agent_8_false_positive_oof_confidence"] = (p8 - 0.5).abs() * 2.0
    out["agent_8_false_positive_oof_gated_evidence"] = p8 * column(
        "planet_density_plausible", 0.5
    )
    out["agent_8_false_positive_oof_veto_risk"] = (1.0 - p8) * column(
        "impact_grazing_risk"
    )
    return out


def main() -> int:
    from lightgbm import LGBMClassifier

    raw = append_density_feature(pd.read_csv(PHASE3))
    meta = pd.read_csv(META)
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    agents = json.loads(BEST.read_text(encoding="utf-8"))["agents"]

    reused = (
        schema.get("raw_catalog_columns", [])
        + schema["engineered_feature_columns"]
        + schema["system_context_columns"]
        + schema["domain_evidence_columns"]
    )
    probability_columns = schema["oof_prediction_columns"]
    evidence = schema["oof_prediction_evidence_columns"]
    print(f"reused (label-free) {len(reused)}  refitted {len(probability_columns)} "
          f"agent + {len(evidence)} derived = {len(reused) + len(probability_columns) + len(evidence)} features")

    raw = raw.reset_index(drop=True)
    meta = meta.reset_index(drop=True)
    assert (raw["target"].values == meta["target"].values).all(), "row order differs"
    # Kept apart on purpose: the agents read raw catalog columns, the meta-model
    # reads the engineered ones, and a few names live in both tables. Merging
    # them into one frame duplicates those columns.
    keys = ["host_star_id", "source_mission", "target"]
    agent_frame = raw
    meta_frame = pd.concat([raw[keys], meta[reused]], axis=1)

    rows = []
    for mission in ["Kepler", "K2", "TESS"]:
        started = time.time()
        print(f"\n[{mission} tutuldu]", flush=True)
        held = (raw["source_mission"] == mission).to_numpy()
        train, test = agent_frame[~held].copy(), agent_frame[held].copy()
        meta_train, meta_test = meta_frame[~held].copy(), meta_frame[held].copy()

        train_probs, test_probs = agent_probabilities(agents, train, test)
        train_ev = evidence_columns(meta_train, train_probs)
        test_ev = evidence_columns(meta_test, test_probs)

        # The control arm reuses the shipped agent columns, which were produced by
        # agents fitted on all three missions. Everything else -- feature list, meta
        # model, hyper-parameters -- is identical, so the gap between the two arms
        # is the leakage and nothing else.
        shared_columns = probability_columns + evidence
        arms = {
            "refit_per_split": (
                pd.concat([meta_train[reused], train_probs, train_ev], axis=1),
                pd.concat([meta_test[reused], test_probs, test_ev], axis=1),
            ),
            "shared_agent_layer": (
                pd.concat([meta_train[reused], meta.loc[~held, shared_columns]], axis=1),
                pd.concat([meta_test[reused], meta.loc[held, shared_columns]], axis=1),
            ),
        }

        y = test["target"].to_numpy()
        for protocol, (Xtr, Xte) in arms.items():
            assert not Xtr.columns.duplicated().any(), "duplicate feature name"
            assert list(Xtr.columns) == list(Xte.columns), "train/test schema differs"
            model = LGBMClassifier(**META_PARAMS, verbose=-1)
            model.fit(Xtr, train["target"])
            scores = model.predict_proba(Xte)[:, 1]
            rows.append(
                {
                    "held_mission": mission,
                    "protocol": protocol,
                    "n_train": len(train),
                    "n_test": len(test),
                    "n_features": Xtr.shape[1],
                    "roc_auc": roc_auc_score(y, scores),
                    "avg_precision": average_precision_score(y, scores),
                    "recall_at_p99": recall_at_p99(y, scores),
                }
            )
            print(f"   {protocol:20s} ROC-AUC {rows[-1]['roc_auc']:.4f}"
                  f"   R@P0.99 {rows[-1]['recall_at_p99']:.4f}", flush=True)
        print(f"   ({round(time.time() - started, 1)} s)", flush=True)

    table = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    print(f"\n{OUT.relative_to(REPO)}")
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
