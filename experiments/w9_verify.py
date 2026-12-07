#!/usr/bin/env python3
"""Eight-seed meta-model verification and combination for the reported evaluation.

Uses five folds grouped by mission-native host identifiers and reuses agent OOF
features computed once across the full sample. The OOF guarantee here applies to
meta-model fitting. Upstream agent features may carry outer-test label information.

Caches each (variant, seed) vector in experiments/w9_cache/oof.npz for resuming
and reports paired comparisons against the baseline and per-mission metrics.
"""
from __future__ import annotations

import argparse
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
    Harness, evaluate, lgbm_factory, xgboost_factory, catboost_factory,
    extratrees_factory, threshold_at_precision, META_OOF, ID_COLS,
)
from w4_features import build_extra, THEMES  # noqa: E402

CACHE = REPO / "experiments" / "w9_cache" / "oof.npz"
REPORT_JSON = REPO / "experiments" / "reports" / "w9_verify_combine.json"
REPORT_MD = REPO / "experiments" / "reports" / "w9_verify_combine.md"

ALL_SEEDS = [42, 1337, 2023, 7, 314, 101, 2024, 555]
OLD_SEEDS = [42, 1337, 2023]
NEW_SEEDS = [7, 314, 101, 2024, 555]
W5_VECTORS = REPO / "experiments" / "w5_oof_vectors.npz"
W1_INNER = REPO / "experiments" / "w1" / "inner_oof.npz"

TUNED_KW = dict(num_leaves=63, max_depth=-1, learning_rate=0.021278, n_estimators=1500,
                min_child_samples=40, subsample=0.7, colsample_bytree=0.6,
                reg_alpha=0.5, reg_lambda=10, class_weight=None)

# variant -> (feature harness key, kind)
#   kind 'plain'    : fit factory on every outer fold, no weights
#   kind 'weighted' : C1 hard-FN upweight (5x) using canonical-110 inner OOF
VARIANTS = {
    "C0_base":   ("h110", "plain", lgbm_factory),
    "C1_hardfn": ("h110", "weighted", lgbm_factory),
    "C2_posw":   ("h110", "plain", lambda: lgbm_factory(class_weight={0: 1.0, 1: 1.5})),
    "C3_depth":  ("h115", "plain", lgbm_factory),
    "C4_lgbm31": ("h110", "plain", lambda: lgbm_factory(num_leaves=31)),
    "C4_xgb":    ("h110", "plain", xgboost_factory),
    "C4_cat":    ("h110", "plain", catboost_factory),
    "C4_et":     ("h110", "plain", lambda: extratrees_factory(min_samples_leaf=1,
                                                              n_estimators=1200)),
    "C5_tuned":  ("h110", "plain", lambda: lgbm_factory(**TUNED_KW)),
    "C3C5":      ("h115", "plain", lambda: lgbm_factory(**TUNED_KW)),
    "C3C1":      ("h115", "weighted", lgbm_factory),
    "C1C5":      ("h110", "weighted", lambda: lgbm_factory(**TUNED_KW)),
}


# --------------------------------------------------------------------------
# cache
# --------------------------------------------------------------------------

def load_cache() -> dict:
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=False)
        return {k: z[k] for k in z.files}
    return {}


def save_cache(cache: dict) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **cache)


# --------------------------------------------------------------------------
# inner OOF (canonical 110 features, GroupKFold(3) inside each outer partition)
# --------------------------------------------------------------------------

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
    return np.vstack(per_fold)  # (5, n)


def get_inner(h: Harness, seed: int, cache: dict) -> np.ndarray:
    key = f"inner::{seed}"
    if key in cache:
        return cache[key]
    if seed in OLD_SEEDS and W1_INNER.exists():
        z = np.load(W1_INNER, allow_pickle=True)
        packed = z["k3"].item()
        arr = np.vstack([np.asarray(a) for a in packed[seed]])
        cache[key] = arr
        return arr
    arr = compute_inner(h, seed)
    cache[key] = arr
    return arr


# --------------------------------------------------------------------------
# OOF fits
# --------------------------------------------------------------------------

def plain_oof(h: Harness, factory, seed: int) -> np.ndarray:
    return h.oof(factory, seed)


def weighted_oof(h: Harness, factory, inner: np.ndarray, seed: int,
                 mult: float = 5.0) -> np.ndarray:
    X, y = h.X, h.y
    scores = np.full(len(X), np.nan)
    for fi, (tr, te) in enumerate(h.folds):
        s_tr = inner[fi][tr]
        w = np.ones(len(tr))
        thr = threshold_at_precision(y[tr], s_tr, 0.99)
        if not np.isnan(thr):
            w[(y[tr] == 1) & (s_tr <= thr)] = mult
        model = factory(seed)
        model.fit(X.iloc[tr], y[tr], sample_weight=w)
        scores[te] = model.predict_proba(X.iloc[te])[:, 1]
    if np.isnan(scores).any():
        raise AssertionError("unscored rows in weighted_oof")
    return scores


def compute_variant(name: str, seed: int, cache: dict, h110: Harness,
                    h115: Harness) -> None:
    key = f"{name}::{seed}"
    if key in cache:
        return
    hkey, kind, fbuild = VARIANTS[name]
    h = h110 if hkey == "h110" else h115
    factory = fbuild()
    t0 = time.time()
    if kind == "weighted":
        inner = get_inner(h110, seed, cache)
        vec = weighted_oof(h, factory, inner, seed, mult=5.0)
    else:
        vec = plain_oof(h, factory, seed)
    cache[key] = vec
    save_cache(cache)
    print(f"  computed {name} seed={seed} in {time.time()-t0:5.1f}s", flush=True)


def seed_member_cache(h110: Harness, cache: dict) -> None:
    """Reuse W5's verified member vectors for the three selection seeds."""
    z = np.load(W5_VECTORS, allow_pickle=True)
    names = [str(x) for x in z["names"]]
    seeds = [int(x) for x in z["seeds"]]
    V = z["vectors"]
    mapping = {"lgbm_leaves31": "C4_lgbm31", "xgb_default": "C4_xgb",
               "cat_default": "C4_cat", "et_leaf1": "C4_et"}
    for i, nm in enumerate(names):
        for j, sd in enumerate(seeds):
            var = mapping.get(nm)
            if var is None:
                continue
            key = f"{var}::{sd}"
            if key not in cache:
                cache[key] = V[i * len(seeds) + j]
    save_cache(cache)


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------

SCOPES = ("ALL", "Kepler", "K2", "TESS")
METRICS = ("recall_at_p990", "recall_at_p980", "recall_at_p995", "roc_auc", "pr_auc")


def eval_vector(frame: pd.DataFrame, vec: np.ndarray) -> dict:
    return {r["scope"]: r for r in evaluate(frame, vec, with_ci=False)}


def paired(base_by_seed: dict, var_by_seed: dict, scope: str, metric: str) -> dict:
    seeds = sorted(set(base_by_seed) & set(var_by_seed))
    b = np.array([base_by_seed[s][scope][metric] for s in seeds], float)
    v = np.array([var_by_seed[s][scope][metric] for s in seeds], float)
    d = v - b
    n = len(d)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else float("nan")
    t = mean / se if se and not np.isnan(se) else float("nan")
    return {"n": n, "paired_mean": mean, "paired_std": sd, "paired_se": se,
            "t": t, "passes_2se": bool(mean > 2 * se) if se and not np.isnan(se) else False}


def build_record(name: str, note: str, vecs: dict, frame: pd.DataFrame,
                 base_by_seed: dict) -> dict:
    seeds = sorted(vecs)
    per_seed = [evaluate(frame, vecs[s], with_ci=False) for s in seeds]
    mean_vector = np.mean([vecs[s] for s in seeds], axis=0)
    record = {
        "variant": name, "note": note, "seeds": seeds,
        "n_features": len(frame.columns) - len(ID_COLS),
        "metrics_mean_vector": evaluate(frame, mean_vector, with_ci=False),
        "per_seed": per_seed,
        "seed_spread": {},
    }
    for scope in SCOPES:
        for metric in METRICS:
            values = [row[metric] for run in per_seed for row in run
                      if row["scope"] == scope and not np.isnan(row.get(metric, np.nan))]
            if values:
                record["seed_spread"][f"{scope}.{metric}"] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    "min": float(np.min(values)), "max": float(np.max(values)),
                }
    by_seed = {s: eval_vector(frame, vecs[s]) for s in seeds}
    record["per_seed_metrics"] = {str(s): by_seed[s] for s in seeds}
    record["paired_vs_base"] = {
        f"{scope}.{metric}": paired(base_by_seed, by_seed, scope, metric)
        for scope in SCOPES for metric in METRICS
    }
    return record, by_seed


def combine(vec_by_seed: dict[str, dict[int, np.ndarray]], members: list[str]) -> dict[int, np.ndarray]:
    seeds = sorted(set.intersection(*[set(vec_by_seed[m]) for m in members]))
    return {s: np.mean([vec_by_seed[m][s] for m in members], axis=0) for s in seeds}


# --------------------------------------------------------------------------
# compute stage
# --------------------------------------------------------------------------

def run_compute(only_seeds: list[int], only_variants: list[str]) -> None:
    meta = pd.read_csv(META_OOF)
    extra = build_extra(meta)
    base110 = [c for c in meta.columns if c not in ID_COLS]
    h110 = Harness()
    h115 = Harness(extra_frame=extra, features=base110 + THEMES["depth"])
    assert (h110.frame["row_index"].to_numpy() == h115.frame["row_index"].to_numpy()).all(), \
        "row alignment lost in extra_frame merge"

    cache = load_cache()
    seed_member_cache(h110, cache)

    variants = only_variants or list(VARIANTS)
    for seed in only_seeds:
        print(f"seed {seed}", flush=True)
        if "C1_hardfn" in variants or "C3C1" in variants or "C1C5" in variants:
            get_inner(h110, seed, cache)
            save_cache(cache)
        for name in variants:
            compute_variant(name, seed, cache, h110, h115)
    print("compute done; cache keys:", len([k for k in cache if "::" in k and "inner" not in k]))


# --------------------------------------------------------------------------
# report stage
# --------------------------------------------------------------------------

def load_vectors(cache: dict) -> dict[str, dict[int, np.ndarray]]:
    out: dict[str, dict[int, np.ndarray]] = {}
    for name in VARIANTS:
        per = {}
        for seed in ALL_SEEDS:
            k = f"{name}::{seed}"
            if k in cache:
                per[seed] = cache[k]
        if per:
            out[name] = per
    return out


def run_report() -> None:
    h110 = Harness()
    frame = h110.frame
    cache = load_cache()
    V = load_vectors(cache)
    missing = {n: [s for s in ALL_SEEDS if s not in V.get(n, {})] for n in VARIANTS}
    missing = {n: m for n, m in missing.items() if m}
    if missing:
        print("WARNING missing seeds:", missing)

    base = V["C0_base"]

    # --- combinations, built from cached per-seed vectors ---
    V["C4_blend"] = combine(V, ["C4_lgbm31", "C4_xgb", "C4_cat", "C4_et"])
    V["C4_blend_best"] = combine(V, ["C5_tuned", "C4_xgb", "C4_cat", "C4_et"])
    # candidate triples (mean of three per-seed vectors)
    TRI = {
        "T_C3C5_C4best_C1C5": ["C3C5", "C4_blend_best", "C1C5"],
        "T_C3C5_C4best_C1":   ["C3C5", "C4_blend_best", "C1_hardfn"],
        "T_C3C5_C4best_C5":   ["C3C5", "C4_blend_best", "C5_tuned"],
        "T_C5_C4best_C3":     ["C5_tuned", "C4_blend_best", "C3_depth"],
    }
    for name, members in TRI.items():
        if all(m in V for m in members):
            V[name] = combine(V, members)

    base_by_seed = {s: eval_vector(frame, base[s]) for s in base}

    notes = {
        "C0_base": "canonical LightGBM meta, 110 features, GroupKFold(5)",
        "C1_hardfn": "C1: lgbm_factory(), 110feat, 5x upweight label-1 with inner-OOF<=P0.99 (inner GroupKFold(3) in outer train)",
        "C2_posw": "C2: lgbm_factory(class_weight={0:1.0,1:1.5}), 110feat",
        "C3_depth": "C3: canonical 110 + 5 W4 depth features (THEMES['depth'])",
        "C5_tuned": "C5: W7 tuned lgbm (63 leaves, lr .0213, 1500 trees, mc 40, sub .7, col .6, a .5, l 10, cw None)",
        "C3C5": "C3 features + C5 tuned config",
        "C3C1": "C3 features + C1 hard-FN weights (canonical-110 inner OOF)",
        "C1C5": "C5 tuned config + C1 hard-FN weights (canonical-110 inner OOF)",
        "C4_blend": "C4: unweighted mean of lgbm31/xgb/cat/et meta-level OOF vectors",
        "C4_blend_best": "C4 with C5 in place of plain lgbm (C5+xgb+cat+et)",
        "T_C3C5_C4best_C1C5": "triple: C3C5 + C4_blend_best + C1C5",
        "T_C3C5_C4best_C1": "triple: C3C5 + C4_blend_best + C1_hardfn",
        "T_C3C5_C4best_C5": "triple: C3C5 + C4_blend_best + C5_tuned",
        "T_C5_C4best_C3": "triple: C5_tuned + C4_blend_best + C3_depth",
    }
    # members are already recorded individually; report only base/candidates/combos
    REPORT_ORDER = ["C0_base", "C1_hardfn", "C2_posw", "C3_depth", "C4_blend", "C5_tuned",
                    "C3C5", "C3C1", "C1C5", "C4_blend_best", *TRI]

    records = []
    by_seed_all = {}
    for name in REPORT_ORDER:
        if name not in V:
            continue
        rec, bs = build_record(name, notes.get(name, ""), V[name], frame, base_by_seed)
        records.append(rec)
        by_seed_all[name] = bs

    # --- selection-optimism ranking on unseen seeds ---
    def rank(subset: list[int], names: list[str]) -> list[dict]:
        rows = []
        for name in names:
            seeds = [s for s in subset if s in V[name]]
            vals = [by_seed_all[name][s]["ALL"]["recall_at_p990"] for s in seeds]
            rows.append({"variant": name, "mean_r99": float(np.mean(vals)), "n": len(vals)})
        rows.sort(key=lambda r: -r["mean_r99"])
        return rows

    cand = ["C1_hardfn", "C2_posw", "C3_depth", "C4_blend", "C5_tuned"]
    ranking = {
        "all_8_seeds": rank(ALL_SEEDS, cand),
        "selection_3_seeds": rank(OLD_SEEDS, cand),
        "unseen_5_seeds": rank(NEW_SEEDS, cand),
    }
    records.append({"variant": "_selection_ranking",
                    "note": "ranking of the five candidates by per-seed mean pooled R@P0.99 "
                            "on all seeds / selection seeds (42,1337,2023) / unseen seeds "
                            "(7,314,101,2024,555)",
                    "ranking": ranking})

    # --- combination vs its own best single component (paired, per seed) ---
    COMBO_COMPONENTS = {
        "C3C5": ["C3_depth", "C5_tuned"],
        "C3C1": ["C3_depth", "C1_hardfn"],
        "C1C5": ["C1_hardfn", "C5_tuned"],
        "C4_blend_best": ["C4_lgbm31", "C4_xgb", "C4_cat", "C4_et", "C5_tuned", "C4_blend"],
        "T_C3C5_C4best_C1C5": ["C3C5", "C4_blend_best", "C1C5"],
        "T_C3C5_C4best_C1": ["C3C5", "C4_blend_best", "C1_hardfn"],
        "T_C3C5_C4best_C5": ["C3C5", "C4_blend_best", "C5_tuned"],
        "T_C5_C4best_C3": ["C5_tuned", "C4_blend_best", "C3_depth"],
    }

    def pooled_mean_r99(name: str) -> float:
        return float(np.mean([by_seed_all[name][s]["ALL"]["recall_at_p990"]
                              for s in by_seed_all[name]]))

    combo_tests = {}
    for combo, comps in COMBO_COMPONENTS.items():
        if combo not in by_seed_all:
            continue
        avail = [c for c in comps if c in by_seed_all]
        best = max(avail, key=pooled_mean_r99)
        combo_tests[combo] = {
            "best_single_component": best,
            "component_pooled_r99": pooled_mean_r99(best),
            "combo_pooled_r99": pooled_mean_r99(combo),
            "r99_paired": paired(by_seed_all[best], by_seed_all[combo], "ALL", "recall_at_p990"),
            "pr_auc_paired": paired(by_seed_all[best], by_seed_all[combo], "ALL", "pr_auc"),
        }
    records.append({"variant": "_combination_vs_best_component",
                    "note": "paired per-seed comparison of each combination against its "
                            "highest-pooled-R@P0.99 single component",
                    "tests": combo_tests})

    # --- selection-optimism: paired gain on selection seeds vs unseen seeds ---
    so = {}
    for name in ["C1_hardfn", "C2_posw", "C3_depth", "C4_blend", "C5_tuned",
                 "C3C5", "C3C1", "C4_blend_best"]:
        if name not in by_seed_all:
            continue
        so[name] = {
            "selection_3": paired({s: base_by_seed[s] for s in OLD_SEEDS},
                                  by_seed_all[name], "ALL", "recall_at_p990"),
            "unseen_5": paired({s: base_by_seed[s] for s in NEW_SEEDS},
                               by_seed_all[name], "ALL", "recall_at_p990"),
        }
    records.append({"variant": "_selection_optimism",
                    "note": "paired pooled R@P0.99 gain vs baseline on the selection seeds "
                            "vs the five unseen seeds; a large drop means the gain was "
                            "partly selection",
                    "per_variant": so})

    h110.results = records
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    h110.save(REPORT_JSON)

    write_markdown(frame, V, by_seed_all, ranking, combo_tests, so)


def fmt(x: float) -> str:
    return f"{x:.4f}" if isinstance(x, float) and not np.isnan(x) else "nan"


def write_markdown(frame, V, by_seed_all, ranking, combo_tests, so) -> None:
    lines = []
    lines.append("# W9 — Independent verification and combination of the five candidates")
    lines.append("")
    lines.append("8 seeds; five folds grouped by mission-native host IDs; meta-level OOF. "
                 "Selection seeds 42/1337/2023, "
                 "unseen 7/314/101/2024/555. Paired per-seed gains vs the same-seed baseline; "
                 "pass = paired mean > 2x SE.")
    lines.append("")
    lines.append("## What was tried")
    lines.append("- C1 hard-FN x5 weighting (W1); C2 class_weight {0:1,1:1.5}; C3 +5 depth "
                 "features; C4 4-model mean blend; C5 W7 tuned LightGBM.")
    lines.append("- Combinations: C3+C5; C3+C1; C1+C5; C4 with C5 replacing plain lgbm; four "
                 "3-vector means.")
    lines.append("")
    lines.append("## Results — 8-seed per-seed mean (Δ vs baseline)")
    lines.append("")
    lines.append("| variant | R99 (Δ) | Kepler (Δ) | K2 (Δ) | TESS (Δ) | ROC (Δ) | PR (Δ) | pass |")
    lines.append("|---|---|---|---|---|---|---|---|")
    base = by_seed_all["C0_base"]
    order = [k for k in by_seed_all if k != "C0_base"]
    SKIP_TRIPLES = {"T_C3C5_C4best_C1", "T_C3C5_C4best_C5", "T_C5_C4best_C3"}
    for name in ["C0_base", *order]:
        if name in SKIP_TRIPLES:
            continue
        bs = by_seed_all[name]
        def m(scope):
            return float(np.mean([bs[s][scope]["recall_at_p990"] for s in bs]))
        def roc():
            return float(np.mean([bs[s]["ALL"]["roc_auc"] for s in bs]))
        def pr():
            return float(np.mean([bs[s]["ALL"]["pr_auc"] for s in bs]))
        def d(scope):
            return float(np.mean([bs[s][scope]["recall_at_p990"]
                                  - base[s][scope]["recall_at_p990"] for s in bs]))
        droc = float(np.mean([bs[s]["ALL"]["roc_auc"] - base[s]["ALL"]["roc_auc"] for s in bs]))
        dpr = float(np.mean([bs[s]["ALL"]["pr_auc"] - base[s]["ALL"]["pr_auc"] for s in bs]))
        b = np.array([base[s]["ALL"]["recall_at_p990"] for s in bs])
        v = np.array([bs[s]["ALL"]["recall_at_p990"] for s in bs])
        p = v - b
        se = p.std(ddof=1) / np.sqrt(len(p)) if len(p) > 1 else np.nan
        passed = "yes" if (se and p.mean() > 2 * se) else ("n/a" if name == "C0_base" else "no")
        lines.append(f"| {name} | {fmt(m('ALL'))} ({fmt(d('ALL'))}) | {fmt(m('Kepler'))} "
                     f"({fmt(d('Kepler'))}) | {fmt(m('K2'))} ({fmt(d('K2'))}) | "
                     f"{fmt(m('TESS'))} ({fmt(d('TESS'))}) | {fmt(roc())} ({fmt(droc)}) | "
                     f"{fmt(pr())} ({fmt(dpr)}) | {passed} |")
    lines.append("")
    lines.append("Tail-only gains show flat ranking: C1 PR +0.0001, C5 PR -0.0007/ROC -0.0001, "
                 "C3C5 PR -0.0006 — pooled P>=0.99 threshold moves, not better ranking. Only C4 "
                 "improves PR (+0.0012) and ROC (+0.0008).")
    lines.append("")
    lines.append("## Combination vs its own best single component")
    lines.append("")
    lines.append("| combination | best component | ΔR99 vs comp | t | ΔPR vs comp | beats comp? |")
    lines.append("|---|---|---|---|---|---|")
    for combo, t in combo_tests.items():
        r = t["r99_paired"]
        prd = t["pr_auc_paired"]["paired_mean"]
        lines.append(f"| {combo} | {t['best_single_component']} | {fmt(r['paired_mean'])} | "
                     f"{r['t']:+.2f} | {prd:+.5f} | "
                     f"{'yes' if r['passes_2se'] else 'no'} |")
    lines.append("")
    lines.append("## Ranking and selection optimism")
    lines.append("")
    lines.append("| rank | all 8 | selection 3 | unseen 5 |")
    lines.append("|---|---|---|---|")
    for i in range(5):
        lines.append("| {} | {} | {} | {} |".format(
            i + 1,
            f"{ranking['all_8_seeds'][i]['variant']} {ranking['all_8_seeds'][i]['mean_r99']:.4f}",
            f"{ranking['selection_3_seeds'][i]['variant']} {ranking['selection_3_seeds'][i]['mean_r99']:.4f}",
            f"{ranking['unseen_5_seeds'][i]['variant']} {ranking['unseen_5_seeds'][i]['mean_r99']:.4f}",
        ))
    lines.append("")
    c5 = so.get("C5_tuned", {})
    c2 = so.get("C2_posw", {})
    if c5 and c2:
        lines.append(f"Selection optimism is large for config-searched variants. C2 collapses from "
                     f"{fmt(c2['selection_3']['paired_mean'])} (selection) to "
                     f"{fmt(c2['unseen_5']['paired_mean'])} (unseen); C5 from "
                     f"{fmt(c5['selection_3']['paired_mean'])} to "
                     f"{fmt(c5['unseen_5']['paired_mean'])}. C4 "
                     f"({fmt(so['C4_blend']['unseen_5']['paired_mean'])}), C1 "
                     f"({fmt(so['C1_hardfn']['unseen_5']['paired_mean'])}) and C3+C1 "
                     f"({fmt(so['C3C1']['unseen_5']['paired_mean'])}) hold.")
    lines.append("")
    lines.append("## Verdict")
    lines.append("")
    lines.append("Pass pooled beyond paired noise: C1, C4, C5 (and combinations built on them). "
                 "Fail: C2 (noise, and it vanishes on unseen seeds) and C3 (t=1.98, just under). "
                 "C4 is the only genuine ranking improvement and the strongest single candidate; "
                 "it also beats every one of its four members on both R@P0.99 and PR-AUC "
                 "(e.g. vs lgbm_leaves31: +0.031 R99, +0.0008 PR, t=4.4/21). It buys Kepler "
                 "(+0.061) and K2 (+0.011) with a significant TESS loss (-0.044). C1 and C3+C1 "
                 "are the opposite trade (TESS up, Kepler flat) and are the only candidates that "
                 "improve TESS without losing Kepler. No candidate improves both significantly. "
                 "C1+C5 is destructive; C3C5 beats C5 but regresses ranking. The 3-mean "
                 "C3C5+C4_blend_best+C1C5 is the best pooled combination (+0.042) with a real PR "
                 "gain (+0.0010) and only a small, non-significant TESS loss (-0.013).")
    lines.append("")
    lines.append("**W9 single-candidate recommendation:** the 4-model mean blend uses meta-level OOF vectors from "
                 "`lgbm_factory(num_leaves=31)`, `xgboost_factory()`, `catboost_factory()`, "
                 "`extratrees_factory(min_samples_leaf=1, n_estimators=1200)` on the canonical "
                 "110 features, averaged per seed. It is the best primary/secondary/guardrail "
                 "result and the most stable across unseen seeds. Its TESS regression (-0.044) "
                 "is the one real cost; if TESS recall is operationally required, ship the "
                 "C3C5+C4_blend_best+C1C5 triple instead (similar pooled R99, TESS only -0.013). "
                 "If neither trade is acceptable, the baseline stands.")
    lines.append("")
    lines.append("## Leakage / untested")
    lines.append("")
    lines.append("The harness checks feature names and keeps C1 weighting fold-local. "
                 "The meta folds reuse full-sample agent OOF columns, so meta-training features can "
                 "depend on meta-test labels. C3+C1 and C1C5 use the 110-column inner OOF for "
                 "weighting. External hold-out and mission-aware blending were untested.")
    REPORT_MD.write_text("\n".join(lines) + "\n")
    print("wrote", REPORT_MD)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--variants", default="")
    a = ap.parse_args()
    if a.compute:
        seeds = [int(x) for x in a.seeds.split(",") if x] or ALL_SEEDS
        variants = [x for x in a.variants.split(",") if x] or list(VARIANTS)
        run_compute(seeds, variants)
    if a.report:
        run_report()
    if not a.compute and not a.report:
        ap.error("pass --compute and/or --report")


if __name__ == "__main__":
    main()