#!/usr/bin/env python3
"""W1 extension: upweight hard false negatives (and one combined variant).

Same fold-local inner-OOF protocol as weighted.py. Reuses the cached inner OOF.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "harness"))
sys.path.insert(0, str(REPO / "experiments" / "w1"))
from harness import Harness, lgbm_factory, threshold_at_precision  # noqa: E402
from weighted import SEEDS, build_inner_oof, make_record  # noqa: E402

OUT = REPO / "experiments" / "w1"
REPORTS = REPO / "experiments" / "reports"


def mask_for(inner_scores: np.ndarray, y_tr: np.ndarray, definition: str) -> np.ndarray:
    neg, pos = y_tr == 0, y_tr == 1
    if definition == "fn_p99":
        thr = threshold_at_precision(y_tr, inner_scores, 0.99)
        return pos & (inner_scores <= thr)
    if definition == "fn_bot5":
        cut = float(np.quantile(inner_scores[pos], 0.05))
        return pos & (inner_scores <= cut)
    if definition == "neg_top5":
        cut = float(np.quantile(inner_scores[neg], 0.95))
        return neg & (inner_scores >= cut)
    if definition == "combo":
        return mask_for(inner_scores, y_tr, "neg_top5") | mask_for(inner_scores, y_tr, "fn_p99")
    raise ValueError(definition)


def foldwise(h: Harness, inner: list[np.ndarray], seed: int, spec: dict) -> np.ndarray:
    X, y = h.X, h.y
    scores = np.full(len(X), np.nan)
    for (tr, te), inner_full in zip(h.folds, inner):
        w = np.ones(len(tr))
        s_tr = inner_full[tr]
        for definition, mult in spec.items():
            w[mask_for(s_tr, y[tr], definition)] = mult
        model = lgbm_factory()(seed)
        model.fit(X.iloc[tr], y[tr], sample_weight=w)
        scores[te] = model.predict_proba(X.iloc[te])[:, 1]
    return scores


def main() -> None:
    h = Harness()
    existing = json.loads((REPORTS / "w1_hard_negatives.json").read_text())
    h.results = existing["results"]

    inner = build_inner_oof(h)

    specs = {
        "hardfn_p99_x3": {"fn_p99": 3.0},
        "hardfn_bot5_x3": {"fn_bot5": 3.0},
        "hardfn_p99_x5": {"fn_p99": 5.0},
        "combo_negtop5x3_fnp99x3": {"neg_top5": 3.0, "fn_p99": 3.0},
    }
    for name, spec in specs.items():
        vectors = []
        for seed in SEEDS:
            s = foldwise(h, inner[seed], seed, spec)
            vectors.append(s)
            np.save(OUT / f"{name}_seed{seed}.npy", s)
        rec = make_record(h, name, vectors, SEEDS,
                          note=f"fold-local inner-OOF hard-example upweight {spec}")
        h.results.append(rec)
        h._print(rec)

    h.save(REPORTS / "w1_hard_negatives.json")
    print(h.table().to_string(index=False))


if __name__ == "__main__":
    main()
