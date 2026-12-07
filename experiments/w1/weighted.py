#!/usr/bin/env python3
"""W1 step 4-5: hard-negative upweighting with fold-local inner-OOF weights.

Leak-free protocol: for each outer GroupKFold(5) training partition, hard-negative
weights are derived from an *inner* GroupKFold OOF computed inside that training
partition only. A row's weight therefore never depends on a model that saw it, and
never depends on the outer test rows' labels. Evaluation uses the shared harness
`evaluate`; only the fit loop is local because the harness's `sample_weight` is global.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "harness"))
from harness import Harness, evaluate, lgbm_factory, threshold_at_precision  # noqa: E402

OUT = REPO / "experiments" / "w1"
OUT.mkdir(parents=True, exist_ok=True)
REPORTS = REPO / "experiments" / "reports"
SEEDS = (42, 1337, 2023)
INNER_K = 3
CACHE = OUT / "inner_oof.npz"


def build_inner_oof(h: Harness) -> dict:
    """inner_oof[seed] is a list over outer folds; each entry is an array of length n
    with the inner-OOF score for rows in that fold's training partition (nan elsewhere)."""
    X, y = h.X, h.y
    groups = h.groups.to_numpy()
    cache_key = f"k{INNER_K}"
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        if cache_key in z.files:
            packed = z[cache_key].item()
            print(f"loaded inner-OOF cache {CACHE}")
            return {seed: [np.asarray(a) for a in packed[seed]] for seed in SEEDS}

    result: dict[int, list[np.ndarray]] = {}
    n = len(X)
    for seed in SEEDS:
        per_fold = []
        for fi, (tr, te) in enumerate(h.folds):
            inner = np.full(n, np.nan)
            inner_folds = GroupKFold(INNER_K).split(X.iloc[tr], y[tr], groups=groups[tr])
            for itr, iva in inner_folds:
                gtr, gva = tr[itr], tr[iva]
                model = lgbm_factory()(seed)
                model.fit(X.iloc[gtr], y[gtr])
                inner[gva] = model.predict_proba(X.iloc[gva])[:, 1]
            per_fold.append(inner)
            print(f"inner OOF seed={seed} outer_fold={fi} done", flush=True)
        result[seed] = per_fold
    np.savez_compressed(CACHE, **{cache_key: {s: result[s] for s in SEEDS}})
    print(f"wrote {CACHE}")
    return result


def hard_mask(inner_scores: np.ndarray, y_tr: np.ndarray, definition: str) -> np.ndarray:
    neg = y_tr == 0
    if definition == "top5":
        cut = float(np.quantile(inner_scores[neg], 0.95))
        return neg & (inner_scores >= cut)
    if definition == "p99":
        thr = threshold_at_precision(y_tr, inner_scores, 0.99)
        if np.isnan(thr):
            return np.zeros_like(neg)
        return neg & (inner_scores >= thr)
    raise ValueError(definition)


def foldwise_oof(h: Harness, inner: list[np.ndarray], seed: int,
                definition: str, mult: float) -> tuple[np.ndarray, np.ndarray]:
    X, y = h.X, h.y
    scores = np.full(len(X), np.nan)
    weights = np.ones(len(X))
    for (tr, te), inner_full in zip(h.folds, inner):
        w = np.ones(len(tr))
        hard = hard_mask(inner_full[tr], y[tr], definition)
        w[hard] = mult
        weights[tr] = w
        model = lgbm_factory()(seed)
        model.fit(X.iloc[tr], y[tr], sample_weight=w)
        scores[te] = model.predict_proba(X.iloc[te])[:, 1]
    assert not np.isnan(scores).any()
    return scores, weights


def make_record(h: Harness, name: str, vectors: list[np.ndarray], seeds, note: str) -> dict:
    per_seed = [evaluate(h.frame, v, with_ci=False) for v in vectors]
    mean_vector = np.mean(vectors, axis=0)
    record = {
        "variant": name, "note": note, "n_features": len(h.feature_names),
        "seeds": list(seeds),
        "metrics_mean_vector": evaluate(h.frame, mean_vector, with_ci=True),
        "per_seed": per_seed, "seed_spread": {},
    }
    for scope in ("ALL", "Kepler", "K2", "TESS"):
        for metric in ("roc_auc", "pr_auc", "recall_at_p990"):
            values = [row[metric] for run in per_seed for row in run
                      if row["scope"] == scope and not np.isnan(row.get(metric, np.nan))]
            if values:
                record["seed_spread"][f"{scope}.{metric}"] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    "min": float(np.min(values)), "max": float(np.max(values)),
                }
    return record


def main() -> None:
    h = Harness()
    inner = build_inner_oof(h)

    # baseline, same folds/seeds
    base = h.run("canonical_lightgbm_meta_110", lgbm_factory(), seeds=SEEDS,
                 note="canonical meta config, 110 features, GroupKFold(5)")

    variants = []
    for definition in ("top5", "p99"):
        for mult in (2.0, 3.0, 5.0, 10.0):
            name = f"hardneg_{definition}_x{int(mult)}"
            vectors = []
            for seed in SEEDS:
                s, _ = foldwise_oof(h, inner[seed], seed, definition, mult)
                vectors.append(s)
                np.save(OUT / f"{name}_seed{seed}.npy", s)
            rec = make_record(h, name, vectors, SEEDS,
                              note=f"upweight hard negatives ({definition}) by x{mult}; "
                                   "weights from inner-OOF within each outer training partition")
            h.results.append(rec)
            h._print(rec)
            variants.append(rec)

    h.save(REPORTS / "w1_hard_negatives.json")
    print("\n" + h.table().to_string(index=False))


if __name__ == "__main__":
    main()
