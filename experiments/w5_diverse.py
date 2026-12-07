#!/usr/bin/env python3
"""W5 -- diverse tabular ensemble on identical folds/features.

Fits four catalog-only tabular learners (LightGBM, XGBoost, CatBoost, ExtraTrees)
with light tuning, collects strict-OOF vectors, measures error complementarity at
the P>=0.99 operating point, then blends. Stacked logistic is fitted out-of-fold on
the same folds via Harness(extra_frame=..., features=...).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "harness"))
from harness import (  # noqa: E402
    Harness, baseline, evaluate, lgbm_factory, catboost_factory,
    xgboost_factory, extratrees_factory, threshold_at_precision,
    MISSIONS,
)

SEEDS = (42, 1337, 2023)
REPORT = REPO / "experiments" / "reports" / "w5_diverse_ensemble.json"


def record_from_vectors(h: Harness, name: str, vectors, seeds, note: str,
                        n_features: int | None = None) -> dict:
    """Same record shape as Harness.run, but from precomputed per-seed vectors."""
    per_seed = [evaluate(h.frame, v, with_ci=False) for v in vectors]
    mean_vector = np.mean(vectors, axis=0)
    record = {
        "variant": name,
        "note": note,
        "n_features": n_features if n_features is not None else len(h.feature_names),
        "seeds": list(seeds),
        "metrics_mean_vector": evaluate(h.frame, mean_vector, with_ci=True),
        "per_seed": per_seed,
        "seed_spread": {},
    }
    for scope in ("ALL", *MISSIONS):
        for metric in ("roc_auc", "pr_auc", "recall_at_p990"):
            values = [row[metric] for run in per_seed for row in run
                      if row["scope"] == scope and not np.isnan(row.get(metric, np.nan))]
            if values:
                record["seed_spread"][f"{scope}.{metric}"] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    "min": float(np.min(values)), "max": float(np.max(values)),
                }
    h.results.append(record)
    Harness._print(record)
    return record


def run_collect(h: Harness, name: str, factory, note: str = ""):
    vectors = []
    t0 = time.time()
    for seed in SEEDS:
        vectors.append(h.oof(factory, seed))
    rec = record_from_vectors(h, name, vectors, SEEDS, note)
    print(f"    [{name}] fitted 3 seeds in {time.time() - t0:.0f}s", flush=True)
    return rec, vectors


def main() -> None:
    h = Harness()
    chosen = {
        "lgbm_leaves31": lgbm_factory(num_leaves=31),
        "xgb_default": xgboost_factory(),
        "cat_default": catboost_factory(),
        "et_leaf1": extratrees_factory(min_samples_leaf=1, n_estimators=1200),
    }

    print("== baseline ==", flush=True)
    base = baseline(h, seeds=SEEDS)

    print("== single learners (3 seeds) ==", flush=True)
    learner_vectors: dict[str, list[np.ndarray]] = {}
    for name, factory in chosen.items():
        _, vecs = run_collect(h, name, factory, note=f"single learner, seeds={SEEDS}")
        learner_vectors[name] = vecs

    names = list(chosen)
    stacked = np.vstack([learner_vectors[n] for n in names])  # (n_models, n_seeds, n_rows)
    np.savez(REPO / "experiments" / "w5_oof_vectors.npz",
             names=np.array(names), seeds=np.array(SEEDS), vectors=stacked)

    # ---------------- error complementarity ----------------
    comp: dict[str, dict] = {"spearman_mean": {}, "fn_jaccard_mean": {},
                             "fn_count_mean": {}, "per_seed": {}}
    for s_i, seed in enumerate(SEEDS):
        score = {n: learner_vectors[n][s_i] for n in names}
        y = h.y
        fns = {}
        for n in names:
            thr = threshold_at_precision(y, score[n], 0.99)
            fns[n] = (y == 1) & (score[n] < thr)
        spearman, jac = {}, {}
        for i, a in enumerate(names):
            for b in names[i:]:
                if a == b:
                    continue
                spearman[f"{a}|{b}"] = float(pd.Series(score[a]).corr(
                    pd.Series(score[b]), method="spearman"))
                inter = int((fns[a] & fns[b]).sum())
                union = int((fns[a] | fns[b]).sum())
                jac[f"{a}|{b}"] = float(inter / union) if union else float("nan")
        comp["per_seed"][str(seed)] = {
            "spearman": spearman, "fn_jaccard": jac,
            "fn_count": {n: int(fns[n].sum()) for n in names},
        }
    for key in ("spearman", "fn_jaccard"):
        pairs = comp["per_seed"][str(SEEDS[0])][key].keys()
        comp[f"{key}_mean"] = {p: float(np.mean([comp["per_seed"][str(s)][key][p]
                                                  for s in SEEDS])) for p in pairs}
    comp["fn_count_mean"] = {n: float(np.mean([comp["per_seed"][str(s)]["fn_count"][n]
                                               for s in SEEDS])) for n in names}

    # ---------------- blends ----------------
    def blend_vectors(weight_fn=None, rank=False):
        out = []
        for s_i in range(len(SEEDS)):
            mat = np.vstack([learner_vectors[n][s_i] for n in names])
            if rank:
                mat = np.vstack([pd.Series(row).rank().to_numpy() for row in mat])
            if weight_fn is None:
                out.append(mat.mean(axis=0))
            else:
                w = np.asarray([weight_fn(n) for n in names], dtype=float)
                w = w / w.sum()
                out.append((mat * w[:, None]).sum(axis=0))
        return out

    from sklearn.metrics import average_precision_score
    pr_auc_mean = {n: float(np.mean([average_precision_score(h.y, learner_vectors[n][s_i])
                                     for s_i in range(len(SEEDS))])) for n in names}

    blend_defs = {
        "blend_mean": lambda: blend_vectors(),
        "blend_rank_mean": lambda: blend_vectors(rank=True),
        "blend_prauc_weighted": lambda: blend_vectors(weight_fn=lambda n: pr_auc_mean[n]),
    }
    for name, fn in blend_defs.items():
        vecs = fn()
        note = ("unweighted mean of 4 learner OOF scores" if name == "blend_mean"
                else "mean of per-model ranks" if name == "blend_rank_mean"
                else f"weights=prauc {pr_auc_mean}")
        record_from_vectors(h, name, vecs, SEEDS, note, n_features=len(names))

    # stacked logistic, out-of-fold on the same folds
    from sklearn.linear_model import LogisticRegression

    def logreg_factory():
        def build(seed):
            return LogisticRegression(C=1.0, max_iter=5000)
        return build

    stack_vecs = []
    for s_i, seed in enumerate(SEEDS):
        extra = pd.DataFrame({"row_index": h.frame["row_index"].to_numpy()})
        for n in names:
            extra[f"oof_{n}"] = learner_vectors[n][s_i]
        cols = [f"oof_{n}" for n in names]
        hs = Harness(extra_frame=extra, features=cols)
        stack_vecs.append(hs.oof(logreg_factory(), seed))
    record_from_vectors(h, "blend_logreg_stack", stack_vecs, SEEDS,
                        "LogisticRegression on 4 learner OOF scores, fitted fold-wise OOF",
                        n_features=len(names))

    # ---------------- persist ----------------
    path = h.save(str(REPORT))
    data = json.loads(path.read_text())
    data["learner_oof_vectors_file"] = "experiments/w5_oof_vectors.npz"
    data["pr_auc_mean"] = pr_auc_mean
    data["complementarity"] = comp
    data["baseline_mean_R_at_p990"] = base["seed_spread"]["ALL.recall_at_p990"]
    data["tuning_seed42"] = json.loads((REPO / "experiments" / "w5_tuning.json").read_text())
    path.write_text(json.dumps(data, indent=2, default=float))

    print("\n== pooled table ==")
    print(h.table().to_string(index=False))


if __name__ == "__main__":
    main()