#!/usr/bin/env python3.12
"""Single-learner nested evaluations of the Catalog-v3 rank blend (development stage).

Superseded for the manuscript by experiments/physical_host_full.py, which runs the same
protocol with the configured agent ensembles (Table 4) and every reported ablation
(runs/2026-12-07_catalog_v4_physical_host). This script is kept because it wrote
runs/2026-09-19_catalog_v3_physical_host and runs/2026-09-19_catalog_v3_nested.

Protocol
-----------------------------
For every outer GroupKFold(5) split on host groups
(physical_host_group_id by default; host_star_id with --host-star-id):

  1. Restrict to OUTER-TRAIN hosts only.
  2. Inside outer-train, build agent meta-training features via inner
     host-grouped GroupKFold OOF (never using outer-test rows).
  3. Refit each agent on ALL outer-train hosts.
  4. Score OUTER-TEST with those refitted agents.
  5. Derive agent evidence transforms from the nested probabilities only
     (no fitting that sees outer-test labels).
  6. Fit Branch A / Branch B / rank-blend on outer-safe features only.
  7. Branch B hard-FN weights stay nested inside outer-train
     (inner GroupKFold(3) on outer-train, as in w9_verify).
  8. Score outer-test exactly once per outer fold.
  9. Repeat for the selected seeds.
 10. Never read global meta_dataset_oof.csv agent columns for scoring.

Non-agent catalog / engineered / system-context columns are reused from the
canonical meta table: they are label-free row-wise (or within-host) transforms
and are outer-safe under host-grouped folds (same justification as case_23).

Outputs land under runs/2026-09-19_catalog_v3_physical_host/ (primary, default)
or runs/2026-09-19_catalog_v3_nested/ (--host-star-id ablation) and never
overwrite 2026-09-17_catalog_v2 or 2026-09-18_catalog_v3_rankblend.

The downstream recipe follows Table 7. At the agent layer, each configured
ensemble is represented by its highest-weight learner.

Downstream recipe:
  Branch A = mean(lgbm31, xgb, cat, et) on 110 nested features
  Branch B = LightGBM on 115 (=110 + 5 depth) with 5x hard-FN weights
  score    = 0.5 * rank(A) + 0.5 * rank(B)   (average-ties percentile rank)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "harness"))
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "pipeline_2" / "scripts"))
sys.path.insert(0, str(REPO / "scripts"))

from harness import (  # noqa: E402
    ID_COLS,
    MISSIONS,
    assert_features_allowed,
    bootstrap_ci,
    catboost_factory,
    evaluate,
    extratrees_factory,
    lgbm_factory,
    recall_at_precision,
    threshold_at_precision,
    xgboost_factory,
)
from w4_features import THEMES, build_extra  # noqa: E402
from config import AGENT_CONFIGS, PIPELINE_DISABLED_AGENTS, PROCESSED_DATA_PATH  # noqa: E402
from feature_engineering import (  # noqa: E402
    add_agent_domain_evidence_features,
    add_engineered_features,
    add_system_context_features,
)
from train_oof_agents import (  # noqa: E402
    build_agent_estimators,
    fit_estimators_and_predict,
)
from run_registry import CANONICAL_RUN  # noqa: E402

PHYSICAL_RUN_NAME = "2026-09-19_catalog_v3_physical_host"
MISSION_ID_RUN_NAME = "2026-09-19_catalog_v3_nested"
# Primary protocol: physical-host nested folds (run by default). The mission-ID
# ablation folds (host_star_id) are selected with --host-star-id.
RUN_NAME = PHYSICAL_RUN_NAME
OUT_DIR = REPO / "runs" / RUN_NAME / "results"
CACHE_DIR = OUT_DIR / "cache"
REPORTED_V3 = REPO / "runs" / "2026-09-18_catalog_v3_rankblend" / "results"
META_PATH = REPO / "runs" / CANONICAL_RUN / "results" / "meta_dataset_oof.csv"
SCHEMA_PATH = REPO / "runs" / CANONICAL_RUN / "results" / "meta_dataset_schema.json"
PHYSICAL_HOST_CSV = REPO / "processed_data" / "physical_host_groups.csv"
GROUP_COL = "physical_host_group_id"

SEEDS = [7, 42, 101, 314, 555, 1337, 2023, 2024]
OUTER_FOLDS = 5
AGENT_INNER_FOLDS = 5
HARD_FN_INNER_FOLDS = 3
HARD_FN_MULT = 5.0
N_BOOT = 400

AGENT_NAMES = [
    name
    for name in AGENT_CONFIGS
    if name not in PIPELINE_DISABLED_AGENTS
    and not AGENT_CONFIGS[name].get("external_predictions", False)
]


def percentile_rank(scores: np.ndarray) -> np.ndarray:
    return pd.Series(scores).rank(method="average", pct=True).to_numpy(dtype=float)


def paired_delta(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    d = np.asarray(b, float) - np.asarray(a, float)
    n = len(d)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else float("nan")
    t = mean / se if se and not np.isnan(se) else float("nan")
    return {
        "n": n,
        "mean": mean,
        "std": sd,
        "se": se,
        "two_se": 2.0 * se if not np.isnan(se) else float("nan"),
        "t": t,
        "passes_2se": bool(mean > 2 * se) if se and not np.isnan(se) else False,
        "values": [float(x) for x in d],
    }


def host_blocked_delta_ci(
    y: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    groups: np.ndarray,
    metrics: tuple[str, ...] = ("roc_auc", "pr_auc", "recall_at_p980", "recall_at_p990"),
    n_boot: int = N_BOOT,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Paired host-blocked bootstrap CI for Δ(b − a) on each metric."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(seed)
    hosts = np.unique(groups)
    index_by_host = {h: np.flatnonzero(groups == h) for h in hosts}
    draws: dict[str, list[float]] = {m: [] for m in metrics}

    def metric_value(name: str, yy: np.ndarray, ss: np.ndarray) -> float:
        if len(np.unique(yy)) < 2:
            return float("nan")
        if name == "roc_auc":
            return float(roc_auc_score(yy, ss))
        if name == "pr_auc":
            return float(average_precision_score(yy, ss))
        if name == "recall_at_p980":
            return recall_at_precision(yy, ss, 0.98)
        if name == "recall_at_p990":
            return recall_at_precision(yy, ss, 0.99)
        raise KeyError(name)

    for _ in range(n_boot):
        picked = rng.choice(hosts, size=len(hosts), replace=True)
        idx = np.concatenate([index_by_host[h] for h in picked])
        ya, sa, sb = y[idx], score_a[idx], score_b[idx]
        if len(np.unique(ya)) < 2:
            continue
        for m in metrics:
            va = metric_value(m, ya, sa)
            vb = metric_value(m, ya, sb)
            if np.isnan(va) or np.isnan(vb):
                continue
            draws[m].append(vb - va)
    return {
        m: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        for m, v in draws.items()
        if v
    }


def evidence_columns(frame: pd.DataFrame, probs: pd.DataFrame) -> pd.DataFrame:
    """Agent-derived evidence transforms (same formulas as feature_engineering / case_23)."""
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


def primary_agent_config(config: dict[str, Any]) -> dict[str, Any]:
    """case_23-style single learner: highest-weight ensemble member, else the lone model.

    Feature lists stay the flag-free pipeline_2 AGENT_CONFIGS definitions. Nesting is the
    protocol fix; agent internals are not re-tuned here.
    """
    out = dict(config)
    if config.get("ensemble_models"):
        best = max(config["ensemble_models"], key=lambda e: float(e.get("weight", 1.0)))
        out = {
            **config,
            "model": best["model"],
            "model_params": dict(best.get("model_params") or {}),
            "ensemble_models": None,
        }
    return out


def nested_agent_probabilities(
    agents: dict[str, dict[str, Any]],
    agent_frame: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int,
    group_col: str = "host_star_id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inner-OOF agent scores on outer-train; refit-on-outer-train scores on outer-test."""
    train = agent_frame.iloc[train_idx]
    test = agent_frame.iloc[test_idx]
    train_out = pd.DataFrame(index=train.index)
    test_out = pd.DataFrame(index=test.index)
    y_tr = train["target"].astype(int)
    groups_tr = train[group_col].astype(str)
    folds = list(
        GroupKFold(n_splits=AGENT_INNER_FOLDS).split(
            np.zeros(len(train)), y_tr, groups_tr
        )
    )

    for name in AGENT_NAMES:
        config = primary_agent_config(agents[name])
        features = [f for f in agents[name]["features"] if f in agent_frame.columns]
        if not features:
            raise ValueError(f"{name}: none of its features are present")
        banned = [f for f in features if "fp_flag" in f]
        if banned:
            raise ValueError(f"{name} requested label-adjacent features: {banned}")

        col = f"{name}_oof_probability"
        Xtr = train[features]
        Xte = test[features]
        oof = np.full(len(train), np.nan, dtype=float)

        for fit_idx, pred_idx in folds:
            estimators = build_agent_estimators(config, Xtr.iloc[fit_idx], random_state=seed)
            oof[pred_idx] = fit_estimators_and_predict(
                estimators, Xtr.iloc[fit_idx], y_tr.iloc[fit_idx], Xtr.iloc[pred_idx]
            )
        if np.isnan(oof).any():
            raise AssertionError(f"{name}: incomplete inner OOF on outer-train")
        train_out[col] = oof

        estimators = build_agent_estimators(config, Xtr, random_state=seed)
        test_out[col] = fit_estimators_and_predict(estimators, Xtr, y_tr, Xte)
        print(f"        {name:32s} ok", flush=True)

    return train_out, test_out


def prepare_matrices(
    meta: pd.DataFrame,
    reused: list[str],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    train_probs: pd.DataFrame,
    test_probs: pd.DataFrame,
):
    meta_tr = meta.iloc[train_idx]
    meta_te = meta.iloc[test_idx]
    train_ev = evidence_columns(meta_tr, train_probs)
    test_ev = evidence_columns(meta_te, test_probs)

    Xtr = pd.concat([meta_tr[reused].reset_index(drop=True),
                     train_probs.reset_index(drop=True),
                     train_ev.reset_index(drop=True)], axis=1)
    Xte = pd.concat([meta_te[reused].reset_index(drop=True),
                     test_probs.reset_index(drop=True),
                     test_ev.reset_index(drop=True)], axis=1)

    # Depth extras from catalog scalars already in the matrix / meta.
    depth_src_tr = meta_tr.copy()
    depth_src_te = meta_te.copy()
    if "row_index" not in depth_src_tr.columns:
        depth_src_tr = depth_src_tr.assign(row_index=np.arange(len(depth_src_tr)))
        depth_src_te = depth_src_te.assign(row_index=np.arange(len(depth_src_te)))
    depth_tr = build_extra(depth_src_tr.reset_index(drop=True))[THEMES["depth"]]
    depth_te = build_extra(depth_src_te.reset_index(drop=True))[THEMES["depth"]]
    Xtr115 = pd.concat([Xtr, depth_tr.reset_index(drop=True)], axis=1)
    Xte115 = pd.concat([Xte, depth_te.reset_index(drop=True)], axis=1)

    feats110 = list(Xtr.columns)
    feats115 = list(Xtr115.columns)
    assert_features_allowed(feats110)
    assert_features_allowed(feats115)
    assert list(Xtr.columns) == list(Xte.columns)
    assert list(Xtr115.columns) == list(Xte115.columns)
    return Xtr, Xte, Xtr115, Xte115


def _as_model_frame(X: pd.DataFrame) -> pd.DataFrame:
    return (
        X.apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(-1.0)
    )


def fit_predict_plain(factory, seed: int, Xtr: pd.DataFrame, ytr: np.ndarray,
                      Xte: pd.DataFrame) -> np.ndarray:
    model = factory(seed)
    model.fit(Xtr, ytr)
    return model.predict_proba(Xte)[:, 1]


def fit_predict_branch_a(seed: int, Xtr: pd.DataFrame, ytr: np.ndarray,
                         Xte: pd.DataFrame) -> np.ndarray:
    members = [
        lgbm_factory(num_leaves=31),
        xgboost_factory(),
        catboost_factory(),
        extratrees_factory(min_samples_leaf=1, n_estimators=1200),
    ]
    preds = [fit_predict_plain(f, seed, Xtr, ytr, Xte) for f in members]
    return np.mean(preds, axis=0)


def fit_predict_branch_b(
    seed: int,
    Xtr110: pd.DataFrame,
    Xtr115: pd.DataFrame,
    ytr: np.ndarray,
    groups_tr: np.ndarray,
    Xte115: pd.DataFrame,
) -> np.ndarray:
    """Hard-FN weights from inner GKFold(3) on outer-train; fit on 115 cols."""
    n = len(Xtr110)
    inner = np.full(n, np.nan)
    for itr, iva in GroupKFold(HARD_FN_INNER_FOLDS).split(
        Xtr110, ytr, groups=groups_tr
    ):
        model = lgbm_factory()(seed)
        model.fit(Xtr110.iloc[itr], ytr[itr])
        inner[iva] = model.predict_proba(Xtr110.iloc[iva])[:, 1]
    if np.isnan(inner).any():
        raise AssertionError("incomplete hard-FN inner OOF")

    w = np.ones(n, dtype=float)
    thr = threshold_at_precision(ytr, inner, 0.99)
    if not np.isnan(thr):
        w[(ytr == 1) & (inner <= thr)] = HARD_FN_MULT

    model = lgbm_factory()(seed)
    model.fit(Xtr115, ytr, sample_weight=w)
    return model.predict_proba(Xte115)[:, 1]


def fit_predict_baseline(seed: int, Xtr: pd.DataFrame, ytr: np.ndarray,
                         Xte: pd.DataFrame) -> np.ndarray:
    return fit_predict_plain(lgbm_factory(), seed, Xtr, ytr, Xte)


def cache_path(kind: str, seed: int, fold: int, tag: str = "real") -> Path:
    return CACHE_DIR / f"{kind}_{tag}_seed{seed}_fold{fold}.npz"


def load_or_build_agent_fold(
    agents: dict,
    agent_frame: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int,
    fold: int,
    tag: str = "real",
    group_col: str = "host_star_id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = cache_path("agents", seed, fold, tag=tag)
    if path.exists():
        z = np.load(path, allow_pickle=True)
        train_probs = pd.DataFrame(z["train_probs"].item())
        test_probs = pd.DataFrame(z["test_probs"].item())
        # restore indices
        train_probs.index = agent_frame.iloc[train_idx].index
        test_probs.index = agent_frame.iloc[test_idx].index
        print(f"      [cache] agents {tag} seed={seed} fold={fold}", flush=True)
        return train_probs, test_probs

    print(f"      [fit] agents {tag} seed={seed} fold={fold}", flush=True)
    train_probs, test_probs = nested_agent_probabilities(
        agents, agent_frame, train_idx, test_idx, seed, group_col=group_col
    )
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        train_probs=train_probs.to_dict(orient="list"),
        test_probs=test_probs.to_dict(orient="list"),
        train_index=train_idx,
        test_index=test_idx,
    )
    return train_probs, test_probs


def run_seed(
    seed: int,
    meta: pd.DataFrame,
    agent_frame: pd.DataFrame,
    reused: list[str],
    folds: list[tuple[np.ndarray, np.ndarray]],
    y: np.ndarray,
    groups: np.ndarray,
    variants: list[str],
    shuffle_labels: bool,
    group_col: str = "host_star_id",
) -> dict[str, np.ndarray]:
    n = len(meta)
    out = {v: np.full(n, np.nan) for v in variants}
    y_work = permuted_labels(y, seed) if shuffle_labels else y.copy()

    tag = "shuffle" if shuffle_labels else "real"
    need_agents = any(
        v in variants for v in ("baseline", "rank_blend", "shuffle_rank_blend")
    )

    for fold_i, (tr, te) in enumerate(folds):
        t0 = time.time()
        print(f"    outer fold {fold_i + 1}/{len(folds)} ({tag})", flush=True)
        ytr = y_work[tr]
        groups_tr = groups[tr]

        if need_agents:
            agent_view = agent_frame.copy()
            agent_view["target"] = y_work
            meta_view = meta.copy()
            meta_view["target"] = y_work

            train_probs, test_probs = load_or_build_agent_fold(
                AGENT_CONFIGS, agent_view, tr, te, seed, fold_i, tag=tag,
                group_col=group_col,
            )
            Xtr, Xte, Xtr115, Xte115 = prepare_matrices(
                meta_view, reused, tr, te, train_probs, test_probs
            )
            Xtr_m = _as_model_frame(Xtr)
            Xte_m = _as_model_frame(Xte)
            Xtr115_m = _as_model_frame(Xtr115)
            Xte115_m = _as_model_frame(Xte115)

            if "baseline" in variants and not shuffle_labels:
                out["baseline"][te] = fit_predict_baseline(seed, Xtr_m, ytr, Xte_m)

            if "rank_blend" in variants and not shuffle_labels:
                a = fit_predict_branch_a(seed, Xtr_m, ytr, Xte_m)
                b = fit_predict_branch_b(
                    seed, Xtr_m, Xtr115_m, ytr, groups_tr, Xte115_m
                )
                out.setdefault("_branch_a", np.full(n, np.nan))
                out.setdefault("_branch_b", np.full(n, np.nan))
                out["_branch_a"][te] = a
                out["_branch_b"][te] = b

            if shuffle_labels and "shuffle_rank_blend" in variants:
                a = fit_predict_branch_a(seed, Xtr_m, ytr, Xte_m)
                b = fit_predict_branch_b(
                    seed, Xtr_m, Xtr115_m, ytr, groups_tr, Xte115_m
                )
                out.setdefault("_shuffle_a", np.full(n, np.nan))
                out.setdefault("_shuffle_b", np.full(n, np.nan))
                out["_shuffle_a"][te] = a
                out["_shuffle_b"][te] = b

        # Apples-to-apples: same rank-blend recipe, catalog/engineered only (no agents).
        if "no_agent" in variants and not shuffle_labels:
            tr_df = meta.iloc[tr].reset_index(drop=True)
            te_df = meta.iloc[te].reset_index(drop=True)
            Xtr94 = _as_model_frame(tr_df[reused])
            Xte94 = _as_model_frame(te_df[reused])
            depth_tr = build_extra(tr_df)[THEMES["depth"]]
            depth_te = build_extra(te_df)[THEMES["depth"]]
            Xtr115 = _as_model_frame(pd.concat([Xtr94, depth_tr.reset_index(drop=True)], axis=1))
            Xte115 = _as_model_frame(pd.concat([Xte94, depth_te.reset_index(drop=True)], axis=1))
            a = fit_predict_branch_a(seed, Xtr94, ytr, Xte94)
            b = fit_predict_branch_b(seed, Xtr94, Xtr115, ytr, groups_tr, Xte115)
            out.setdefault("_no_agent_a", np.full(n, np.nan))
            out.setdefault("_no_agent_b", np.full(n, np.nan))
            out["_no_agent_a"][te] = a
            out["_no_agent_b"][te] = b

        print(f"      fold done in {time.time() - t0:.0f}s", flush=True)

    if "_branch_a" in out and "_branch_b" in out:
        if np.isnan(out["_branch_a"]).any() or np.isnan(out["_branch_b"]).any():
            raise AssertionError("incomplete Branch A/B OOF")
        out["rank_blend"] = 0.5 * (
            percentile_rank(out["_branch_a"]) + percentile_rank(out["_branch_b"])
        )
        del out["_branch_a"]
        del out["_branch_b"]

    if "_no_agent_a" in out and "_no_agent_b" in out:
        if np.isnan(out["_no_agent_a"]).any() or np.isnan(out["_no_agent_b"]).any():
            raise AssertionError("incomplete no-agent Branch A/B OOF")
        out["no_agent"] = 0.5 * (
            percentile_rank(out["_no_agent_a"]) + percentile_rank(out["_no_agent_b"])
        )
        del out["_no_agent_a"]
        del out["_no_agent_b"]

    if "_shuffle_a" in out and "_shuffle_b" in out:
        out["shuffle_rank_blend"] = 0.5 * (
            percentile_rank(out["_shuffle_a"]) + percentile_rank(out["_shuffle_b"])
        )
        del out["_shuffle_a"]
        del out["_shuffle_b"]

    for v in variants:
        if v not in out:
            continue
        if np.isnan(out[v]).any():
            raise AssertionError(f"incomplete OOF for {v} seed={seed}")
    return {k: out[k] for k in out if not k.startswith("_")}


def summarize_variant(
    name: str,
    vectors: dict[int, np.ndarray],
    frame: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    baseline_vectors: dict[int, np.ndarray] | None = None,
) -> dict[str, Any]:
    seeds = sorted(vectors)
    per_seed = {s: evaluate(frame, vectors[s], with_ci=False) for s in seeds}
    mean_vec = np.mean([vectors[s] for s in seeds], axis=0)
    mean_metrics = evaluate(frame, mean_vec, with_ci=True)

    seed_table: dict[str, dict[str, Any]] = {}
    for scope in ("ALL", *MISSIONS):
        seed_table[scope] = {}
        for metric in ("roc_auc", "pr_auc", "recall_at_p980", "recall_at_p990"):
            vals = []
            for s in seeds:
                row = next(r for r in per_seed[s] if r["scope"] == scope)
                vals.append(float(row[metric]))
            arr = np.asarray(vals, float)
            seed_table[scope][metric] = {
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                "min": float(arr.min()),
                "max": float(arr.max()),
                "values": vals,
            }

    paired = {}
    host_delta_ci = {}
    if baseline_vectors is not None:
        for scope in ("ALL", *MISSIONS):
            paired[scope] = {}
            for metric in ("roc_auc", "pr_auc", "recall_at_p980", "recall_at_p990"):
                a = np.array([
                    next(r for r in evaluate(frame, baseline_vectors[s], with_ci=False)
                         if r["scope"] == scope)[metric]
                    for s in seeds
                ], float)
                b = np.array(seed_table[scope][metric]["values"], float)
                paired[scope][metric] = paired_delta(a, b)
        # host-blocked Δ CI on mean vectors
        mean_base = np.mean([baseline_vectors[s] for s in seeds], axis=0)
        host_delta_ci["ALL"] = host_blocked_delta_ci(y, mean_base, mean_vec, groups)
        for mission in MISSIONS:
            mask = (frame["source_mission"] == mission).to_numpy()
            host_delta_ci[mission] = host_blocked_delta_ci(
                y[mask], mean_base[mask], mean_vec[mask], groups[mask]
            )

    return {
        "variant": name,
        "seeds": seeds,
        "mean_vector_metrics": mean_metrics,
        "seed_summary": seed_table,
        "paired_vs_baseline": paired,
        "host_blocked_delta_ci_vs_baseline": host_delta_ci,
        "mean_vector": mean_vec,
        "per_seed_vectors": vectors,
    }


def mark_reported_artifacts() -> None:
    parent = REPO / "runs" / "2026-09-17_catalog_v2" / "results"
    roles = {
        parent: "These agent columns supplied the development-stage (model-selection) evaluation.",
        REPORTED_V3: "Development-stage rank-blend evaluation used during model selection.",
    }
    for run, role in roles.items():
        stamp = run / "PROTOCOL_NOTE.md"
        if run.exists() and not stamp.exists():
            stamp.write_text(
                "# Protocol note\n\n"
                f"{role}\n\n"
                "The five meta folds are GroupKFold(5) on mission-native `host_star_id`. "
                "The agent OOF columns were generated once on the full sample and reused "
                "across the meta folds, so they are not refit inside each meta fold.\n\n"
                "The manuscript reports the physical-host nested evaluation, which groups "
                "the five folds by reconciled physical hosts and rebuilds the agents "
                "inside each outer training partition. "
                "See runs/2026-12-07_catalog_v4_physical_host.\n",
                encoding="utf-8",
            )


def write_protocol_note(evaluation: str, primary: bool) -> None:
    regen = (
        "Superseded by runs/2026-12-07_catalog_v4_physical_host (configured agent "
        "ensembles, all reported ablations), which the manuscript reports.\n"
        if primary else ""
    )
    (OUT_DIR / "PROTOCOL_NOTE.md").write_text(
        f"""# Catalog-v3 {evaluation}

This run groups the five outer folds by `{GROUP_COL}`. For each fold,
it builds out-of-fold agent features inside the outer training partition.
It then refits the agents on that partition and scores the outer test hosts.
Each configured agent ensemble is represented by its highest-weight learner.

The development-stage evaluation (`2026-09-18_catalog_v3_rankblend`)
groups folds by mission-native host IDs and reuses full-sample agent OOF
columns from `2026-09-17_catalog_v2`. Both evaluations use the same Branch A,
Branch B and percentile-rank blend, including fold-local hard-FN weighting.
{regen}""",
        encoding="utf-8",
    )


def compare_to_reported(nested_summary: dict) -> dict:
    reported_csv = REPORTED_V3 / "nested_cv_bootstrap.csv"
    if not reported_csv.exists():
        return {"available": False}
    boot = pd.read_csv(reported_csv)
    rows = []
    mean_metrics = nested_summary["mean_vector_metrics"]
    for row in mean_metrics:
        scope = row["scope"]
        src = boot[(boot["model"] == "rank_blend_v3") & (boot["scope"] == scope)]
        if src.empty:
            continue
        src = src.iloc[0]
        rows.append({
            "scope": scope,
            "nested_roc_auc": row["roc_auc"],
            "reported_roc_auc": float(src["roc_auc"]),
            "delta_roc_auc": row["roc_auc"] - float(src["roc_auc"]),
            "nested_pr_auc": row["pr_auc"],
            "reported_pr_auc": float(src["pr_auc"]),
            "delta_pr_auc": row["pr_auc"] - float(src["pr_auc"]),
            "nested_r98": row["recall_at_p980"],
            "reported_r98": float(src["recall_at_p980"]),
            "delta_r98": row["recall_at_p980"] - float(src["recall_at_p980"]),
            "nested_r99": row["recall_at_p990"],
            "reported_r99": float(src["recall_at_p990"]),
            "delta_r99": row["recall_at_p990"] - float(src["recall_at_p990"]),
        })
    return {"available": True, "rows": rows}


def permuted_labels(y: np.ndarray, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).permutation(y)


def write_shuffle_report(frame: pd.DataFrame, y: np.ndarray, scores: dict) -> None:
    by_seed = {}
    for seed, vector in sorted(scores.items()):
        labeled = frame.assign(target=permuted_labels(y, seed))
        by_seed[str(seed)] = evaluate(labeled, vector, with_ci=False)
    (OUT_DIR / "shuffle_summary.json").write_text(
        json.dumps({"group_column": GROUP_COL, "per_seed_metrics": by_seed}, indent=2) + "\n",
        encoding="utf-8",
    )
    for seed, rows in by_seed.items():
        print(f"Shuffle seed {seed}: pooled ROC-AUC {rows[0]['roc_auc']:.4f}", flush=True)


def main() -> int:
    global RUN_NAME, OUT_DIR, CACHE_DIR, GROUP_COL

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variants",
        default="baseline,rank_blend,no_agent",
        help="comma-separated: baseline,rank_blend,no_agent,shuffle_rank_blend",
    )
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument(
        "--host-star-id",
        action="store_true",
        help="mission-ID ablation: GroupKFold + bootstrap on host_star_id "
        "(writes the 2026-09-19_catalog_v3_nested run dir)",
    )
    args = parser.parse_args()

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    run_shuffle = variants == ["shuffle_rank_blend"]
    if "shuffle_rank_blend" in variants and not run_shuffle:
        parser.error("run shuffle_rank_blend separately from the observed-label variants")

    if args.host_star_id:
        RUN_NAME = MISSION_ID_RUN_NAME
        OUT_DIR = REPO / "runs" / RUN_NAME / "results"
        CACHE_DIR = OUT_DIR / "cache"
        GROUP_COL = "host_star_id"
    elif not PHYSICAL_HOST_CSV.exists():
        raise SystemExit(
            f"missing {PHYSICAL_HOST_CSV}; run experiments/build_physical_host_groups.py"
        )

    if run_shuffle:
        OUT_DIR = OUT_DIR / "shuffle_control"
        CACHE_DIR = OUT_DIR / "cache"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not run_shuffle and not args.report_only:
        mark_reported_artifacts()

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    reused = (
        schema.get("raw_catalog_columns", [])
        + schema["engineered_feature_columns"]
        + schema["system_context_columns"]
        + schema["domain_evidence_columns"]
    )
    meta = pd.read_csv(META_PATH)
    raw = pd.read_csv(PROCESSED_DATA_PATH)
    raw = add_system_context_features(
        add_agent_domain_evidence_features(add_engineered_features(raw))
    )
    assert len(raw) == len(meta), "row count mismatch raw vs meta"
    assert (raw["target"].to_numpy() == meta["target"].to_numpy()).all()

    if not args.host_star_id:
        phg = pd.read_csv(PHYSICAL_HOST_CSV)
        phg["host_star_id"] = phg["host_star_id"].astype(str)
        meta["host_star_id"] = meta["host_star_id"].astype(str)
        raw["host_star_id"] = raw["host_star_id"].astype(str)
        meta = meta.merge(
            phg[["source_mission", "host_star_id", "physical_host_group_id"]],
            on=["source_mission", "host_star_id"],
            how="left",
            validate="many_to_one",
        )
        if meta["physical_host_group_id"].isna().any():
            n_miss = int(meta["physical_host_group_id"].isna().sum())
            raise SystemExit(f"physical_host_group_id missing for {n_miss} meta rows")
        raw = raw.merge(
            phg[["source_mission", "host_star_id", "physical_host_group_id"]],
            on=["source_mission", "host_star_id"],
            how="left",
            validate="many_to_one",
        )

    # Agent frame: engineered catalog used by AGENT_CONFIGS (flag-free).
    agent_frame = raw.copy()
    missing_any = []
    for name in AGENT_NAMES:
        for f in AGENT_CONFIGS[name]["features"]:
            if f not in agent_frame.columns:
                missing_any.append((name, f))
    if missing_any:
        raise SystemExit(f"missing agent features: {missing_any[:20]}")

    y = meta["target"].to_numpy().astype(int)
    groups = meta[GROUP_COL].astype(str).to_numpy()
    folds = list(GroupKFold(OUTER_FOLDS).split(np.zeros(len(meta)), y, groups))

    n_groups = int(pd.Series(groups).nunique())
    print(
        f"nested v3 | run={RUN_NAME} | groups={GROUP_COL} (n={n_groups}) | "
        f"reused={len(reused)} | agents={len(AGENT_NAMES)} | "
        f"seeds={seeds} | variants={variants}",
        flush=True,
    )

    vector_store: dict[str, dict[int, np.ndarray]] = {v: {} for v in variants}
    oof_path = OUT_DIR / "oof_vectors.npz"

    if args.report_only:
        if not oof_path.exists():
            raise SystemExit(f"no stored score vectors at {oof_path}")
        with np.load(oof_path, allow_pickle=False) as z:
            for key in z.files:
                variant, seed_s = key.rsplit("::", 1)
                vector_store.setdefault(variant, {})[int(seed_s)] = z[key]
    else:
        for seed in seeds:
            print(f"\n=== seed {seed} ===", flush=True)
            seed_path = CACHE_DIR / f"seed_{seed}_vectors.npz"
            if seed_path.exists():
                z = np.load(seed_path, allow_pickle=False)
                for v in variants:
                    if v in z.files:
                        vector_store[v][seed] = z[v]
                        print(f"  [cache] loaded {v}", flush=True)

            missing = [v for v in variants if seed not in vector_store.get(v, {})]
            if not missing:
                print(f"  seed {seed} complete from cache", flush=True)
                continue
            print(f"  missing from cache: {missing}; computing", flush=True)

            need = [v for v in missing if v != "shuffle_rank_blend"]
            if need:
                got = run_seed(
                    seed, meta, agent_frame, reused, folds, y, groups, need,
                    shuffle_labels=False, group_col=GROUP_COL,
                )
                for v, vec in got.items():
                    vector_store.setdefault(v, {})[seed] = vec

            if "shuffle_rank_blend" in missing:
                got = run_seed(
                    seed, meta, agent_frame, reused, folds, y, groups,
                    ["shuffle_rank_blend"], shuffle_labels=True, group_col=GROUP_COL,
                )
                vector_store["shuffle_rank_blend"][seed] = got["shuffle_rank_blend"]

            save_payload = {
                v: vector_store[v][seed]
                for v in variants
                if seed in vector_store.get(v, {})
            }
            np.savez_compressed(seed_path, **save_payload)

        # write aggregate OOF archive
        flat = {}
        for v, by_seed in vector_store.items():
            for s, vec in by_seed.items():
                flat[f"{v}::{s}"] = vec
        np.savez_compressed(oof_path, **flat)

    if run_shuffle:
        available = vector_store["shuffle_rank_blend"]
        if missing_seeds := set(seeds) - available.keys():
            raise SystemExit(f"no shuffled score vectors for seeds {sorted(missing_seeds)}")
        by_seed = {seed: available[seed] for seed in seeds}
        write_shuffle_report(meta, y, by_seed)
        return 0

    # --- reporting ---
    frame = meta.copy()
    summaries = {}
    base_vecs = vector_store.get("baseline")

    for v in variants:
        if v not in vector_store or not vector_store[v]:
            continue
        print(f"\nsummarizing {v}", flush=True)
        summaries[v] = summarize_variant(
            v,
            vector_store[v],
            frame,
            y,
            groups,
            baseline_vectors=base_vecs if v != "baseline" and base_vecs else None,
        )

    # persist mean-vector CSV like v3
    if "rank_blend" in summaries:
        mean_blend = summaries["rank_blend"]["mean_vector"]
        pred = meta[["row_index", "host_star_id", "source_mission", "target"]].copy()
        pred["rank_blend_oof"] = mean_blend
        if "baseline" in summaries:
            pred["baseline_oof"] = summaries["baseline"]["mean_vector"]
        if "no_agent" in summaries:
            pred["no_agent_oof"] = summaries["no_agent"]["mean_vector"]
        pred.to_csv(OUT_DIR / "meta_model_oof_predictions.csv", index=False)

        # bootstrap table
        boot_rows = []
        for v in ("baseline", "rank_blend", "no_agent"):
            if v not in summaries:
                continue
            for row in summaries[v]["mean_vector_metrics"]:
                boot_rows.append({
                    "model": v,
                    "scope": row["scope"],
                    "roc_auc": row["roc_auc"],
                    "pr_auc": row["pr_auc"],
                    "best_f1": row["best_f1"],
                    "recall_at_p980": row["recall_at_p980"],
                    "recall_at_p990": row["recall_at_p990"],
                    "recall_at_p995": row.get("recall_at_p995", float("nan")),
                    "p99_threshold": row["p99_threshold"],
                    "p99_tp": row["p99_tp"],
                    "p99_fp": row["p99_fp"],
                    "p99_fn": row["p99_fn"],
                    "p99_tn": row["p99_tn"],
                    "roc_auc_ci": json.dumps(row.get("roc_auc_ci")),
                    "pr_auc_ci": json.dumps(row.get("pr_auc_ci")),
                    "recall_at_p990_ci": json.dumps(row.get("recall_at_p990_ci")),
                })
        pd.DataFrame(boot_rows).to_csv(OUT_DIR / "nested_cv_bootstrap.csv", index=False)

    comparison = compare_to_reported(summaries["rank_blend"]) if "rank_blend" in summaries else {}

    # JSON summary without huge vectors
    serializable = {}
    for v, s in summaries.items():
        serializable[v] = {
            "variant": s["variant"],
            "seeds": s["seeds"],
            "mean_vector_metrics": s["mean_vector_metrics"],
            "seed_summary": s["seed_summary"],
            "paired_vs_baseline": s["paired_vs_baseline"],
            "host_blocked_delta_ci_vs_baseline": s["host_blocked_delta_ci_vs_baseline"],
        }
    payload = {
        "run": RUN_NAME,
        "status": "NESTED_STACKING_LOCKED_EVAL",
        "protocol": "true nested agent stacking; global meta agent columns unused",
        "reported_evaluation_runs": [
            "2026-09-17_catalog_v2",
            "2026-09-18_catalog_v3_rankblend",
        ],
        "seeds": seeds,
        "variants": variants,
        "n_reused_non_agent_features": len(reused),
        "agent_inner_folds": AGENT_INNER_FOLDS,
        "outer_folds": OUTER_FOLDS,
        "summaries": serializable,
        "comparison_to_reported_v3": comparison,
    }
    (OUT_DIR / "run_config.json").write_text(json.dumps({
        "run": RUN_NAME,
        "status": payload["status"],
        "recipe": {
            "agent_stacking": "nested inner-OOF on outer-train; refit for outer-test",
            "branch_a": "mean(lgbm31,xgb,cat,et) on nested 110",
            "branch_b": "LightGBM on nested 115 with hard-FN x5 from inner GKFold(3)",
            "score": "0.5*rank(A)+0.5*rank(B)",
        },
        "seeds": seeds,
        "folds": f"GroupKFold(5) on {GROUP_COL}",
        "n_rows": int(len(meta)),
        "n_groups": n_groups,
        "physical_hosts": not bool(args.host_star_id),
    }, indent=2), encoding="utf-8")
    (OUT_DIR / "nested_summary.json").write_text(
        json.dumps(payload, indent=2, default=float), encoding="utf-8"
    )

    evaluation = (
        "mission-ID nested check" if args.host_star_id else "single-learner physical-host nested check"
    )
    provenance = (
        "Development-stage check. The manuscript reports "
        "runs/2026-12-07_catalog_v4_physical_host."
    )
    lines = [
        f"# {RUN_NAME} — {evaluation}",
        "",
        f"Agent features were rebuilt within each outer training partition grouped by {GROUP_COL}.",
        provenance,
        "",
    ]
    for v, s in serializable.items():
        lines.append(f"## {v}")
        lines.append("")
        lines.append("| scope | ROC-AUC | AP | R@P0.98 | R@P0.99 | TP | FP | FN |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in s["mean_vector_metrics"]:
            lines.append(
                f"| {row['scope']} | {row['roc_auc']:.4f} | {row['pr_auc']:.4f} | "
                f"{row['recall_at_p980']:.4f} | {row['recall_at_p990']:.4f} | "
                f"{row['p99_tp']} | {row['p99_fp']} | {row['p99_fn']} |"
            )
        lines.append("")
        if s["paired_vs_baseline"]:
            lines.append("Paired 8-seed Δ vs nested baseline (ALL):")
            for metric, st in s["paired_vs_baseline"].get("ALL", {}).items():
                lines.append(
                    f"- {metric}: mean={st['mean']:+.4f}  2SE={st['two_se']:.4f}  "
                    f"t={st['t']:.2f}  pass={st['passes_2se']}"
                )
            lines.append("")
            if s["host_blocked_delta_ci_vs_baseline"]:
                lines.append("Host-blocked bootstrap 95% CI for Δ (mean vectors, ALL):")
                for metric, ci in s["host_blocked_delta_ci_vs_baseline"].get("ALL", {}).items():
                    lines.append(f"- Δ {metric}: [{ci[0]:+.4f}, {ci[1]:+.4f}]")
                lines.append("")

    if comparison.get("available"):
        lines.append("## This run minus the development-stage mission-ID evaluation (mean vectors)")
        lines.append("")
        lines.append("| scope | ΔROC | ΔAP | ΔR98 | ΔR99 |")
        lines.append("|---|---:|---:|---:|---:|")
        for r in comparison["rows"]:
            lines.append(
                f"| {r['scope']} | {r['delta_roc_auc']:+.4f} | {r['delta_pr_auc']:+.4f} | "
                f"{r['delta_r98']:+.4f} | {r['delta_r99']:+.4f} |"
            )
        lines.append("")

    (OUT_DIR / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    write_protocol_note(evaluation, primary=not args.host_star_id)
    print("\n" + "\n".join(lines))
    print(f"\nWrote {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
