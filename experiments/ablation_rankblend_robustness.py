#!/usr/bin/env python3.12
"""Apples-to-apples rank-blend ablations + mission-proxy robustness.

Locked recipe (same as Catalog-v3 headline):
  Branch A = mean(lgbm31, xgb, cat, et)
  Branch B = LightGBM on features+depth with hard-FN x5 (inner GKFold 3)
  score    = 0.5*rank(A)+0.5*rank(B)
  8 seeds, GroupKFold(5) on host_star_id

Variants
--------
- full_110: canonical 110 (reuse w9 cache vectors when present)
- no_agent_94: drop 16 agent probability/evidence columns
- no_masks: drop 10 *_available masks from the 110
- common_feats: drop masks and columns with <10% non-sentinel coverage on any mission

Does not overwrite headline artifacts. Writes under
experiments/reports/ablation_rankblend_robustness.*
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "harness"))
sys.path.insert(0, str(REPO / "experiments"))
from harness import (  # noqa: E402
    ID_COLS,
    MISSIONS,
    Harness,
    catboost_factory,
    evaluate,
    extratrees_factory,
    lgbm_factory,
    threshold_at_precision,
    xgboost_factory,
)
from w4_features import THEMES, build_extra  # noqa: E402

SEEDS = [7, 42, 101, 314, 555, 1337, 2023, 2024]
W9_CACHE = REPO / "experiments" / "w9_cache" / "oof.npz"
OUT_JSON = REPO / "experiments" / "reports" / "ablation_rankblend_robustness.json"
OUT_MD = REPO / "experiments" / "reports" / "ablation_rankblend_robustness.md"
CACHE = REPO / "experiments" / "reports" / "_ablation_rb_cache.npz"


def percentile_rank(scores: np.ndarray) -> np.ndarray:
    return pd.Series(scores).rank(method="average", pct=True).to_numpy(dtype=float)


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    d = b - a
    n = len(d)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else float("nan")
    t = mean / se if se and not np.isnan(se) else float("nan")
    return {
        "mean": mean,
        "std": sd,
        "se": se,
        "two_se": 2 * se if not np.isnan(se) else float("nan"),
        "t": t,
        "passes_2se": bool(mean > 2 * se) if se and not np.isnan(se) else False,
    }


def feature_sets(meta: pd.DataFrame) -> dict[str, list[str]]:
    feats = [c for c in meta.columns if c not in ID_COLS]
    agent = [
        c
        for c in feats
        if c.startswith("agent_")
        and (
            "oof_probability" in c
            or "oof_centered" in c
            or "oof_uncertainty" in c
            or "oof_gated" in c
            or "oof_veto" in c
            or "oof_risk" in c
            or "oof_confidence" in c
        )
    ]
    masks = [c for c in feats if c.endswith("_available")]
    no_agent = [c for c in feats if c not in agent]
    no_masks = [c for c in feats if c not in masks]

    # Common: non-mask columns with >=10% finite, non-sentinel coverage on every mission.
    # Sentinel for catalog numerics in this table is often -1.
    common = []
    for c in no_masks:
        if c in agent:
            # keep agent columns out of "common" mission-proxy test; that test is about
            # catalog missingness, so start from no_agent then drop sparse fields
            continue
        ok = True
        s = pd.to_numeric(meta[c], errors="coerce")
        for mission in MISSIONS:
            sub = s[meta["source_mission"] == mission]
            good = sub.notna() & (sub != -1)
            # binary avail-like already dropped; allow zeros
            if float(good.mean()) < 0.10:
                ok = False
                break
        if ok:
            common.append(c)

    return {
        "full_110": feats,
        "no_agent_94": no_agent,
        "no_masks": no_masks,
        "common_feats": common,
    }


def compute_inner(h: Harness, seed: int) -> np.ndarray:
    X, y = h.X, h.y
    groups = h.groups.to_numpy()
    n = len(X)
    per_fold = []
    for tr, _te in h.folds:
        inner = np.full(n, np.nan)
        for itr, iva in GroupKFold(3).split(X.iloc[tr], y[tr], groups=groups[tr]):
            gtr, gva = tr[itr], tr[iva]
            model = lgbm_factory()(seed)
            model.fit(X.iloc[gtr], y[gtr])
            inner[gva] = model.predict_proba(X.iloc[gva])[:, 1]
        per_fold.append(inner)
    return np.vstack(per_fold)


def weighted_oof(h: Harness, factory, inner: np.ndarray, seed: int) -> np.ndarray:
    X, y = h.X, h.y
    scores = np.full(len(X), np.nan)
    for fi, (tr, te) in enumerate(h.folds):
        s_tr = inner[fi][tr]
        w = np.ones(len(tr))
        thr = threshold_at_precision(y[tr], s_tr, 0.99)
        if not np.isnan(thr):
            w[(y[tr] == 1) & (s_tr <= thr)] = 5.0
        model = factory(seed)
        model.fit(X.iloc[tr], y[tr], sample_weight=w)
        scores[te] = model.predict_proba(X.iloc[te])[:, 1]
    return scores


def rank_blend_seed(h110: Harness, h_depth: Harness, seed: int, inner: np.ndarray) -> np.ndarray:
    members = [
        h110.oof(lgbm_factory(num_leaves=31), seed),
        h110.oof(xgboost_factory(), seed),
        h110.oof(catboost_factory(), seed),
        h110.oof(extratrees_factory(min_samples_leaf=1, n_estimators=1200), seed),
    ]
    branch_a = np.mean(members, axis=0)
    branch_b = weighted_oof(h_depth, lgbm_factory(), inner, seed)
    return 0.5 * (percentile_rank(branch_a) + percentile_rank(branch_b))


def load_full_from_w9() -> dict[int, np.ndarray]:
    z = np.load(W9_CACHE, allow_pickle=False)
    out = {}
    for seed in SEEDS:
        c4 = np.mean(
            [
                z[f"C4_lgbm31::{seed}"],
                z[f"C4_xgb::{seed}"],
                z[f"C4_cat::{seed}"],
                z[f"C4_et::{seed}"],
            ],
            axis=0,
        )
        c3c1 = z[f"C3C1::{seed}"]
        out[seed] = 0.5 * (percentile_rank(c4) + percentile_rank(c3c1))
    return out


def summarize(name: str, vecs: dict[int, np.ndarray], frame: pd.DataFrame) -> dict:
    seeds = sorted(vecs)
    per = {s: {r["scope"]: r for r in evaluate(frame, vecs[s], with_ci=False)} for s in seeds}
    mean_vec = np.mean([vecs[s] for s in seeds], axis=0)
    mean_metrics = {r["scope"]: r for r in evaluate(frame, mean_vec, with_ci=True)}
    seed_summary = {}
    for scope in ("ALL", *MISSIONS):
        seed_summary[scope] = {}
        for metric in ("roc_auc", "pr_auc", "recall_at_p980", "recall_at_p990"):
            vals = [per[s][scope][metric] for s in seeds]
            arr = np.asarray(vals, float)
            seed_summary[scope][metric] = {
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=1)),
                "values": [float(x) for x in vals],
            }
    return {
        "variant": name,
        "seeds": seeds,
        "n_features": None,
        "mean_vector_metrics": mean_metrics,
        "seed_summary": seed_summary,
        "mean_vector": mean_vec,
        "per_seed": vecs,
    }


def main() -> int:
    meta = pd.read_csv(REPO / "runs" / "2026-09-17_catalog_v2" / "results" / "meta_dataset_oof.csv")
    sets = feature_sets(meta)
    print({k: len(v) for k, v in sets.items()}, flush=True)

    extra = build_extra(meta)
    cache: dict[str, np.ndarray] = {}
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=False)
        cache = {k: z[k] for k in z.files}

    results = {}

    # full from w9
    full_vecs = load_full_from_w9()
    results["full_110"] = summarize("full_110", full_vecs, meta)
    results["full_110"]["n_features"] = len(sets["full_110"])
    print("full_110 loaded from w9 cache", flush=True)

    for name in ("no_agent_94", "no_masks", "common_feats"):
        feats = sets[name]
        print(f"\n=== {name} ({len(feats)} feats) ===", flush=True)
        h110 = Harness(features=feats)
        # depth extras only where underlying columns exist
        depth_cols = [c for c in THEMES["depth"] if True]
        h115 = Harness(
            features=feats + depth_cols,
            extra_frame=extra,
        )
        vecs = {}
        for seed in SEEDS:
            key = f"{name}::{seed}"
            if key in cache:
                vecs[seed] = cache[key]
                print(f"  cache {key}", flush=True)
                continue
            t0 = time.time()
            inner_key = f"inner::{name}::{seed}"
            if inner_key in cache:
                # stored as flat (5*n,) — reshape
                flat = cache[inner_key]
                inner = flat.reshape(5, -1)
            else:
                inner = compute_inner(h110, seed)
                cache[inner_key] = inner.reshape(-1)
            vec = rank_blend_seed(h110, h115, seed, inner)
            cache[key] = vec
            vecs[seed] = vec
            np.savez_compressed(CACHE, **cache)
            print(f"  {key} in {time.time()-t0:.0f}s", flush=True)
        results[name] = summarize(name, vecs, meta)
        results[name]["n_features"] = len(feats)

    # paired vs full
    full_seed = results["full_110"]["seed_summary"]
    comparisons = {}
    for name in ("no_agent_94", "no_masks", "common_feats"):
        comparisons[name] = {}
        for scope in ("ALL", *MISSIONS):
            comparisons[name][scope] = {}
            for metric in ("roc_auc", "pr_auc", "recall_at_p980", "recall_at_p990"):
                a = np.array(full_seed[scope][metric]["values"])
                b = np.array(results[name]["seed_summary"][scope][metric]["values"])
                comparisons[name][scope][metric] = paired(a, b)

    payload = {
        "recipe": "rankmean(C4, C3C1) 8 seeds GroupKFold(5)",
        "feature_counts": {k: len(v) for k, v in sets.items()},
        "common_feats_list": sets["common_feats"],
        "summaries": {
            k: {
                "variant": v["variant"],
                "n_features": v["n_features"],
                "mean_vector_metrics": v["mean_vector_metrics"],
                "seed_summary": v["seed_summary"],
            }
            for k, v in results.items()
        },
        "paired_vs_full_110": comparisons,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")

    lines = ["# Rank-blend robustness ablations", ""]
    for name, v in payload["summaries"].items():
        mv = v["mean_vector_metrics"]["ALL"]
        lines.append(
            f"## {name} (n_features={v['n_features']})\n"
            f"ROC={mv['roc_auc']:.4f}  AP={mv['pr_auc']:.4f}  "
            f"R98={mv['recall_at_p980']:.4f}  R99={mv['recall_at_p990']:.4f}  "
            f"TP/FP={mv['p99_tp']}/{mv['p99_fp']}\n"
        )
    lines.append("## Paired Δ vs full_110 (ALL, 8-seed)")
    for name, block in comparisons.items():
        lines.append(f"### {name}")
        for metric, st in block["ALL"].items():
            lines.append(
                f"- {metric}: {st['mean']:+.4f}  2SE={st['two_se']:.4f}  "
                f"t={st['t']:.2f}  pass={st['passes_2se']}"
            )
        lines.append("")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
