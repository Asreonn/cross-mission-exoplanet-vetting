#!/usr/bin/env python3
"""W3 -- mission-specific learning on the fixed folds.

A. pooled (incumbent)
B. pooled + mission one-hot and mission x feature interactions
C. fully separate per-mission models under the same global folds
D. pooled OOF score + a few local features -> per-mission calibrating classifier

All heavy fits happen once per (seed, variant); every variant is then evaluated from the
stored strict-OOF vectors through the harness record builder, so extra variants (hybrids)
are free. Writes experiments/reports/w3_mission_specific.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "harness"))
from harness import (  # noqa: E402
    Harness,
    MISSIONS,
    lgbm_factory,
)

SEEDS = (42, 1337, 2023)

INTERACTION_FEATURES = ("period", "depth", "snr", "duration", "star_radius")
LOCAL_FEATURES = (
    "log_period", "log_depth", "log_snr", "transit_duty_cycle",
    "star_radius", "planet_radius", "equilibrium_temp", "impact_parameter",
)


def build_mission_frame(frame: pd.DataFrame) -> pd.DataFrame:
    mission = frame["source_mission"].to_numpy()
    extra = pd.DataFrame({"row_index": frame["row_index"].to_numpy()})
    extra["mission_k2"] = (mission == "K2").astype(float)
    extra["mission_tess"] = (mission == "TESS").astype(float)
    for feat in INTERACTION_FEATURES:
        base = pd.to_numeric(frame[feat], errors="coerce").to_numpy(dtype=float)
        extra[f"{feat}_x_k2"] = base * (mission == "K2")
        extra[f"{feat}_x_tess"] = base * (mission == "TESS")
    return extra


def separate_mission_oof(h: Harness, factory, seed: int) -> np.ndarray:
    """C: one model per mission, trained only on that mission's rows of the train folds."""
    mission = h.frame["source_mission"].to_numpy()
    y = h.y
    scores = np.full(len(y), np.nan)
    for train_idx, test_idx in h.folds:
        for mis in MISSIONS:
            tr = train_idx[mission[train_idx] == mis]
            te = test_idx[mission[test_idx] == mis]
            if len(tr) == 0 or len(te) == 0:
                continue
            if len(np.unique(y[tr])) < 2:
                scores[te] = float(y[tr].mean())
                continue
            model = factory(seed)
            model.fit(h.X.iloc[tr], y[tr])
            scores[te] = model.predict_proba(h.X.iloc[te])[:, 1]
    if np.isnan(scores).any():
        raise AssertionError("separate per-mission model left rows unscored")
    return scores


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def stacked_oof(h: Harness, trunk_score: np.ndarray, calib_factory, seed: int) -> np.ndarray:
    """D: pooled OOF score + local features -> per-mission calibrating classifier.

    Fold k's calibrator is fit on rows from the other folds (per mission) and predicts
    fold k, so no scored row is seen by its calibrator.
    """
    mission = h.frame["source_mission"].to_numpy()
    y = h.y
    local = (h.frame[list(LOCAL_FEATURES)]
             .apply(pd.to_numeric, errors="coerce")
             .replace([np.inf, -np.inf], np.nan).fillna(-1.0).to_numpy(dtype=float))
    Xc = np.column_stack([_logit(trunk_score), local])
    scores = np.full(len(y), np.nan)
    for train_idx, test_idx in h.folds:
        for mis in MISSIONS:
            tr = train_idx[mission[train_idx] == mis]
            te = test_idx[mission[test_idx] == mis]
            if len(tr) == 0 or len(te) == 0:
                continue
            if len(np.unique(y[tr])) < 2:
                scores[te] = trunk_score[te]
                continue
            cal = calib_factory(seed)
            cal.fit(Xc[tr], y[tr])
            scores[te] = cal.predict_proba(Xc[te])[:, 1]
    if np.isnan(scores).any():
        raise AssertionError("stacked calibrator left rows unscored")
    return scores


def logistic_calibrator(seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    return Pipeline([
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
    ])


def small_lgbm_calibrator(seed: int):
    return lgbm_factory(num_leaves=7, n_estimators=300, learning_rate=0.05,
                        min_child_samples=20, subsample=1.0, colsample_bytree=1.0)(seed)


def oof_from(vectors: dict[int, np.ndarray]):
    def _oof(factory, seed, sample_weight=None):
        return vectors[seed]
    return _oof


def main() -> None:
    h = Harness()
    mission_frame = build_mission_frame(h.frame)
    hB = Harness(extra_frame=mission_frame)

    # fold parity between the canonical harness and the mission-encoded one
    for (a, b) in zip(h.folds, hB.folds):
        if not (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])):
            raise AssertionError("mission-encoded harness changed the folds")
    print(f"canonical features={len(h.feature_names)}  "
          f"mission-encoded features={len(hB.feature_names)}", flush=True)

    mission = h.frame["source_mission"].to_numpy()
    vecs: dict[str, dict[int, np.ndarray]] = {k: {} for k in
                                              ("A", "B", "C", "Dlog", "Dlgbm")}
    for seed in SEEDS:
        print(f"--- fitting seed {seed}", flush=True)
        p = h.oof(lgbm_factory(), seed)
        vecs["A"][seed] = p
        vecs["B"][seed] = hB.oof(lgbm_factory(), seed)
        vecs["C"][seed] = separate_mission_oof(h, lgbm_factory(), seed)
        vecs["Dlog"][seed] = stacked_oof(h, p, logistic_calibrator, seed)
        vecs["Dlgbm"][seed] = stacked_oof(h, p, small_lgbm_calibrator, seed)
        print(f"seed {seed} done", flush=True)

    # hybrids: pooled everywhere except one mission, which uses another architecture
    def hybrid(src: dict[int, np.ndarray], m: str) -> dict[int, np.ndarray]:
        return {s: np.where(mission == m, src[s], vecs["A"][s]) for s in SEEDS}

    registered = {
        "A_pooled": vecs["A"],
        "C_separate": vecs["C"],
        "D_logistic_calibrator": vecs["Dlog"],
        "D_lgbm_calibrator": vecs["Dlgbm"],
        "hybrid_C_TESS": hybrid(vecs["C"], "TESS"),
        "hybrid_C_Kepler": hybrid(vecs["C"], "Kepler"),
        "hybrid_Dlog_TESS": hybrid(vecs["Dlog"], "TESS"),
        "hybrid_Dlog_Kepler": hybrid(vecs["Dlog"], "Kepler"),
    }

    for name, v in registered.items():
        h.oof = oof_from(v)
        h.run(name, lgbm_factory(), seeds=SEEDS,
              note="strict-OOF vector, evaluated via harness record builder")

    # B lives on the mission-encoded feature matrix; fold-identical, so splice its record in
    hB.oof = oof_from(vecs["B"])
    hB.run("B_pooled_mission_encoding", lgbm_factory(), seeds=SEEDS,
           note="canonical 110 + mission one-hot + mission x (period,depth,snr,duration,star_radius)")
    h.results.extend(hB.results)

    out = h.save(REPO / "experiments" / "reports" / "w3_mission_specific.json")
    print(out)


if __name__ == "__main__":
    main()
