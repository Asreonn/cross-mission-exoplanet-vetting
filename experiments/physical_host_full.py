#!/usr/bin/env python3.12
"""Physical-host nested evaluation of the locked rank blend and every reported ablation.

This is the evaluation the manuscript describes in Sections 3.3-3.7:

* labeled transit candidates of the three archive tables (K2 rows discovered by other
  methods are excluded);
* host-level (sibling) features computed over every catalog row of a host, adjudicated or
  not (``processed_data/phase1_all_candidates.csv``), so they do not depend on dispositions;
* outer GroupKFold(5) on ``physical_host_group_id`` (reconciled host groups);
* the eight domain agents are rebuilt inside every outer training partition with their
  configured fixed-weight ensembles (Table 4), inner GroupKFold(5) on physical hosts;
* Branch A, Branch B and the percentile-rank blend are fitted on outer-train rows only and
  score each outer-test row exactly once. Branch B's hard-FN mask comes from an inner
  GroupKFold(3) LightGBM on the non-agent columns, so it is out of fold for the whole
  stack. Each branch score is converted to a percentile against a reference distribution
  of inner-OOF scores on the outer-training partition, so the blend of a candidate does not
  depend on the other test candidates (a per-candidate, deployable rule);
* eight seeds {7, 42, 101, 314, 555, 1337, 2023, 2024}; selection seeds {42, 1337, 2023}.

Every Table 10 variant, the agent-layer ablation, the availability-mask ablation, the
common-coverage ablation, single-seed leave-one-agent ablations and the end-to-end
shuffled-label control are computed on the same outer folds and the same nested agent
features, so every difference between two numbers is a difference between models.

Stages (resumable; every outer fold is cached under ``results/cache``)::

    python experiments/physical_host_full.py --stage fit --seeds 42,1337
    python experiments/physical_host_full.py --stage loo --seeds 42
    python experiments/physical_host_full.py --stage shuffle --seeds 42
    python experiments/physical_host_full.py --stage report
    python experiments/physical_host_full.py --stage search --seeds 42      # W1-W3, W6, W8
    python experiments/physical_host_full.py --stage search-report

``--agent-mode primary`` represents each agent ensemble by its highest-weight learner
(code check only).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "harness"))
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "pipeline_2" / "scripts"))
sys.path.insert(0, str(REPO / "scripts"))

from harness import (  # noqa: E402
    MISSIONS,
    assert_features_allowed,
    catboost_factory,
    evaluate,
    extratrees_factory,
    lgbm_factory,
    threshold_at_precision,
    xgboost_factory,
)
from w4_features import THEMES, build_extra  # noqa: E402
from config import AGENT_CONFIGS, PROCESSED_DATA_PATH  # noqa: E402
from feature_engineering import (  # noqa: E402
    add_agent_domain_evidence_features,
    add_engineered_features,
    add_system_context_features,
    clean_model_features,
)
from train_oof_agents import build_agent_estimators, fit_estimators_and_predict  # noqa: E402
from run_registry import CANONICAL_RUN  # noqa: E402
from nested_v3_rank_blend import (  # noqa: E402
    AGENT_NAMES,
    evidence_columns,
    host_blocked_delta_ci,
    paired_delta,
    percentile_rank,
    permuted_labels,
    primary_agent_config,
)

RUN_NAME = "2026-12-07_catalog_v4_physical_host"
OUT_DIR = REPO / "runs" / RUN_NAME / "results"
CACHE_DIR = OUT_DIR / "cache"
ALL_CANDIDATES_CSV = REPO / "processed_data" / "phase1_all_candidates.csv"
SCHEMA_PATH = REPO / "runs" / CANONICAL_RUN / "results" / "meta_dataset_schema.json"
PHYSICAL_HOST_CSV = REPO / "processed_data" / "physical_host_groups.csv"
GROUP_COL = "physical_host_group_id"

SEEDS = [7, 42, 101, 314, 555, 1337, 2023, 2024]
SELECTION_SEEDS = [42, 1337, 2023]
CONFIRMATION_SEEDS = [7, 101, 314, 555, 2024]
LOO_SEED = 42
SHUFFLE_SEED = 42
OUTER_FOLDS = 5
AGENT_INNER_FOLDS = 5
HARD_FN_INNER_FOLDS = 3
HARD_FN_MULT = 5.0
COMMON_COVERAGE = 0.10
FOLD_FILTER: set[int] | None = None  # --folds: restrict fit/loo/shuffle/search to these folds

# W7 Optuna LightGBM, frozen in experiments/w9_verify.py (TUNED_KW).
TUNED_KW = dict(num_leaves=63, max_depth=-1, learning_rate=0.021278, n_estimators=1500,
                min_child_samples=40, subsample=0.7, colsample_bytree=0.6,
                reg_alpha=0.5, reg_lambda=10, class_weight=None)

# Table 10 variants on the nested 110/115 matrices:
#   name -> (matrix, kind, factory builder); kind "weighted" = 5x hard-FN weights
#   whose mask comes from inner GroupKFold(3) LightGBM OOF on the outer-train 110 matrix.
META_VARIANTS: dict[str, tuple[str, str, Any]] = {
    "C0_base": ("110", "plain", lambda: lgbm_factory()),
    "C1_hardfn": ("110", "weighted", lambda: lgbm_factory()),
    "C2_posw": ("110", "plain", lambda: lgbm_factory(class_weight={0: 1.0, 1: 1.5})),
    "C3_depth": ("115", "plain", lambda: lgbm_factory()),
    "C4_lgbm31": ("110", "plain", lambda: lgbm_factory(num_leaves=31)),
    "C4_xgb": ("110", "plain", lambda: xgboost_factory()),
    "C4_cat": ("110", "plain", lambda: catboost_factory()),
    "C4_et": ("110", "plain",
              lambda: extratrees_factory(min_samples_leaf=1, n_estimators=1200)),
    "C5_tuned": ("110", "plain", lambda: lgbm_factory(**TUNED_KW)),
    "C3C5": ("115", "plain", lambda: lgbm_factory(**TUNED_KW)),
    "C3C1": ("115", "weighted", lambda: lgbm_factory()),
    "C1C5": ("110", "weighted", lambda: lgbm_factory(**TUNED_KW)),
}
BRANCH_A_MEMBERS = ["C4_lgbm31", "C4_xgb", "C4_cat", "C4_et"]
FEATURE_SET_VARIANTS = ("no_agent", "no_masks", "common_feats")


# --------------------------------------------------------------------------- data


def load_data() -> dict[str, Any]:
    """Labeled transit candidates with host features from the full catalog.

    * rows: the labeled table (``phase2_enriched.csv``) minus K2 planets not discovered
      by transit;
    * ``num_planets_in_system`` and the ``sys_*`` sibling features are computed over every
      catalog row of the host (adjudicated or not) and mapped onto the labeled rows;
    * the 94 non-agent meta columns are built from these rows with the pipeline's feature
      functions and the fixed -1 sentinel (identical to the archived meta table when the
      sibling features are computed on labeled rows only).
    """
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    reused = (
        schema.get("raw_catalog_columns", [])
        + schema["engineered_feature_columns"]
        + schema["system_context_columns"]
        + schema["domain_evidence_columns"]
    )
    raw = pd.read_csv(PROCESSED_DATA_PATH)
    raw["host_star_id"] = raw["host_star_id"].astype(str)
    raw["row_index"] = np.arange(len(raw))

    allc = pd.read_csv(ALL_CANDIDATES_CSV, low_memory=False)
    allc["host_star_id"] = allc["host_star_id"].astype(str)
    labeled = allc[allc["labeled_row_index"] >= 0]
    if len(labeled) != len(raw) or not (
        labeled.sort_values("labeled_row_index")["target"].to_numpy() == raw["target"].to_numpy()
    ).all():
        raise SystemExit("phase1_all_candidates.csv is not aligned with the labeled table")
    non_transit = set(labeled.loc[labeled["discovery_method"] != "Transit", "labeled_row_index"])
    context = allc[allc["discovery_method"] == "Transit"].reset_index(drop=True)

    # host features over the full catalog (dispositions play no role)
    raw["num_planets_in_system"] = raw["host_star_id"].map(
        context["host_star_id"].value_counts()).astype(float)
    ctx = add_system_context_features(context)
    ctx = ctx[ctx["labeled_row_index"] >= 0].set_index("labeled_row_index")
    sys_cols = schema["system_context_columns"]
    raw = add_agent_domain_evidence_features(add_engineered_features(raw))
    for column in sys_cols:
        raw[column] = ctx[column].reindex(raw["row_index"]).to_numpy()

    keep = ~raw["row_index"].isin(non_transit)
    raw = raw[keep].reset_index(drop=True)

    phg = pd.read_csv(PHYSICAL_HOST_CSV)
    phg["host_star_id"] = phg["host_star_id"].astype(str)
    keys = phg[["source_mission", "host_star_id", GROUP_COL]]
    raw = raw.merge(keys, on=["source_mission", "host_star_id"], how="left",
                    validate="many_to_one")
    if raw[GROUP_COL].isna().any():
        raise SystemExit(f"{GROUP_COL} missing for some rows")

    meta = pd.concat(
        [raw[["row_index", "host_star_id", "source_mission", "target", GROUP_COL]],
         clean_model_features(raw, reused)], axis=1)

    missing = [(a, f) for a in AGENT_NAMES for f in AGENT_CONFIGS[a]["features"]
               if f not in raw.columns]
    if missing:
        raise SystemExit(f"missing agent features: {missing[:10]}")

    y = meta["target"].to_numpy().astype(int)
    groups = meta[GROUP_COL].astype(str).to_numpy()
    folds = list(GroupKFold(OUTER_FOLDS).split(np.zeros(len(meta)), y, groups))
    return {"meta": meta, "raw": raw, "reused": reused, "y": y, "groups": groups,
            "folds": folds, "n_excluded_non_transit": len(non_transit)}


def common_coverage_features(meta: pd.DataFrame, reused: list[str]) -> list[str]:
    """Non-mask catalog columns with >=10% non-sentinel coverage on every mission.

    Same rule as experiments/ablation_rankblend_robustness.py; label-free.
    """
    out = []
    for column in reused:
        if column.endswith("_available"):
            continue
        values = pd.to_numeric(meta[column], errors="coerce")
        ok = True
        for mission in MISSIONS:
            sub = values[meta["source_mission"] == mission]
            if float((sub.notna() & (sub != -1)).mean()) < COMMON_COVERAGE:
                ok = False
                break
        if ok:
            out.append(column)
    return out


def as_model_frame(X: pd.DataFrame) -> pd.DataFrame:
    return (X.apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan).fillna(-1.0))


# --------------------------------------------------------------------------- agents


def agent_config(name: str, mode: str) -> dict[str, Any]:
    config = AGENT_CONFIGS[name]
    return primary_agent_config(config) if mode == "primary" else dict(config)


def nested_agents(raw: pd.DataFrame, y_work: np.ndarray, tr: np.ndarray, te: np.ndarray,
                  groups: np.ndarray, seed: int, mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inner-OOF agent scores on outer-train; refit-on-outer-train scores on outer-test."""
    train = raw.iloc[tr]
    test = raw.iloc[te]
    y_tr = pd.Series(y_work[tr], index=train.index)
    inner = list(GroupKFold(AGENT_INNER_FOLDS).split(np.zeros(len(tr)), y_tr, groups[tr]))
    train_out = pd.DataFrame(index=train.index)
    test_out = pd.DataFrame(index=test.index)
    for name in AGENT_NAMES:
        config = agent_config(name, mode)
        features = list(AGENT_CONFIGS[name]["features"])
        if any("fp_flag" in f for f in features):
            raise ValueError(f"{name} requests label-adjacent features")
        Xtr, Xte = train[features], test[features]
        oof = np.full(len(tr), np.nan)
        for fit_idx, pred_idx in inner:
            est = build_agent_estimators(config, Xtr.iloc[fit_idx], random_state=seed)
            oof[pred_idx] = fit_estimators_and_predict(
                est, Xtr.iloc[fit_idx], y_tr.iloc[fit_idx], Xtr.iloc[pred_idx])
        if np.isnan(oof).any():
            raise AssertionError(f"{name}: incomplete inner OOF")
        column = f"{name}_oof_probability"
        train_out[column] = oof
        est = build_agent_estimators(config, Xtr, random_state=seed)
        test_out[column] = fit_estimators_and_predict(est, Xtr, y_tr, Xte)
    return train_out, test_out


def agent_cache_path(cache_dir: Path, tag: str, seed: int, fold: int) -> Path:
    return cache_dir / f"agents_{tag}_seed{seed}_fold{fold}.npz"


def load_or_fit_agents(data: dict, y_work: np.ndarray, tr: np.ndarray, te: np.ndarray,
                       seed: int, fold: int, tag: str, mode: str,
                       cache_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = agent_cache_path(cache_dir, tag, seed, fold)
    raw = data["raw"]
    if not path.exists() and os.environ.get("PHF_WAIT_AGENTS"):
        # another process (the fit stage) is producing this fold's agents: wait, don't refit
        while not path.exists():
            time.sleep(20)
        time.sleep(5)
    if path.exists():
        z = np.load(path, allow_pickle=True)
        if not (np.array_equal(z["train_index"], tr) and np.array_equal(z["test_index"], te)):
            raise AssertionError(f"fold indices in {path.name} do not match")
        train_probs = pd.DataFrame(z["train_probs"].item(), index=raw.index[tr])
        test_probs = pd.DataFrame(z["test_probs"].item(), index=raw.index[te])
        return train_probs, test_probs
    t0 = time.time()
    train_probs, test_probs = nested_agents(raw, y_work, tr, te, data["groups"], seed, mode)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, train_probs=train_probs.to_dict(orient="list"),
                        test_probs=test_probs.to_dict(orient="list"),
                        train_index=tr, test_index=te)
    print(f"      agents {tag} seed={seed} fold={fold} fitted in {time.time() - t0:.0f}s",
          flush=True)
    return train_probs, test_probs


# --------------------------------------------------------------------------- matrices


def fold_matrices(data: dict, tr: np.ndarray, te: np.ndarray, train_probs: pd.DataFrame,
                  test_probs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    meta, reused = data["meta"], data["reused"]
    meta_tr = meta.iloc[tr].reset_index(drop=True)
    meta_te = meta.iloc[te].reset_index(drop=True)
    tp = train_probs.reset_index(drop=True)
    sp = test_probs.reset_index(drop=True)
    ev_tr = evidence_columns(meta_tr, tp)
    ev_te = evidence_columns(meta_te, sp)
    X110_tr = pd.concat([meta_tr[reused], tp, ev_tr], axis=1)
    X110_te = pd.concat([meta_te[reused], sp, ev_te], axis=1)
    depth_tr = build_extra(meta_tr)[THEMES["depth_v4"]].reset_index(drop=True)
    depth_te = build_extra(meta_te)[THEMES["depth_v4"]].reset_index(drop=True)
    assert_features_allowed(list(X110_tr.columns) + list(depth_tr.columns))
    if X110_tr.shape[1] != 110:
        raise AssertionError(f"expected 110 columns, got {X110_tr.shape[1]}")
    return {"X110_tr": X110_tr, "X110_te": X110_te, "depth_tr": depth_tr,
            "depth_te": depth_te, "meta_tr": meta_tr, "meta_te": meta_te}


def non_agent(X: pd.DataFrame) -> pd.DataFrame:
    """Columns that are not agent OOF outputs (catalog, engineered, sibling, domain)."""
    return X[[c for c in X.columns if "_oof" not in c]]


def hard_fn_weights(seed: int, Xtr: pd.DataFrame, ytr: np.ndarray,
                    groups_tr: np.ndarray) -> np.ndarray:
    """5x weight on planets that an inner model misses at its P>=0.99 point.

    The inner model is a LightGBM on the non-agent columns of the outer-training rows, fitted
    with GroupKFold(3) on physical hosts; it uses no agent output, so its scores are out of
    fold for the whole stack. Planets scored strictly below the threshold (i.e. not selected
    at the operating point) are up-weighted.
    """
    Xn = non_agent(Xtr)
    if Xn.shape[1] == 0:  # agents-only control: the agent columns are all there is
        Xn = Xtr
    inner = np.full(len(Xn), np.nan)
    for itr, iva in GroupKFold(HARD_FN_INNER_FOLDS).split(Xn, ytr, groups=groups_tr):
        model = lgbm_factory()(seed)
        model.fit(Xn.iloc[itr], ytr[itr])
        inner[iva] = model.predict_proba(Xn.iloc[iva])[:, 1]
    if np.isnan(inner).any():
        raise AssertionError("incomplete hard-FN inner OOF")
    w = np.ones(len(Xn))
    thr = threshold_at_precision(ytr, inner, 0.99)
    if not np.isnan(thr):
        w[(ytr == 1) & (inner < thr)] = HARD_FN_MULT
    return w


def ecdf_rank(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Average-ties percentile of `values` within a fixed reference distribution."""
    ref = np.sort(np.asarray(reference, float))
    lo = np.searchsorted(ref, values, side="left")
    hi = np.searchsorted(ref, values, side="right")
    return (lo + hi) / (2.0 * len(ref))


def branch_references(seed: int, Xtr_m: pd.DataFrame, Xtr_d: pd.DataFrame, ytr: np.ndarray,
                      groups_tr: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inner GroupKFold(3) OOF scores of Branch A and Branch B on the outer-training rows."""
    ref_a = np.full(len(Xtr_m), np.nan)
    ref_b = np.full(len(Xtr_m), np.nan)
    for itr, iva in GroupKFold(HARD_FN_INNER_FOLDS).split(Xtr_m, ytr, groups=groups_tr):
        ref_a[iva] = np.mean([
            fit_predict(META_VARIANTS[m][2](), seed, Xtr_m.iloc[itr], ytr[itr], Xtr_m.iloc[iva])
            for m in BRANCH_A_MEMBERS], axis=0)
        ref_b[iva] = fit_predict(lgbm_factory(), seed, Xtr_d.iloc[itr], ytr[itr],
                                 Xtr_d.iloc[iva], weight=w[itr])
    if np.isnan(ref_a).any() or np.isnan(ref_b).any():
        raise AssertionError("incomplete branch reference OOF")
    return ref_a, ref_b


def fit_predict(factory, seed: int, Xtr, ytr, Xte, weight=None) -> np.ndarray:
    model = factory(seed)
    if weight is None:
        model.fit(Xtr, ytr)
    else:
        model.fit(Xtr, ytr, sample_weight=weight)
    return model.predict_proba(Xte)[:, 1]


def recipe_on(seed: int, Xtr: pd.DataFrame, Xte: pd.DataFrame, depth_tr: pd.DataFrame,
              depth_te: pd.DataFrame, ytr: np.ndarray, groups_tr: np.ndarray,
              precomputed: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Locked recipe on a base matrix: Branch A, Branch B (+ depth), deployable rank blend.

    `precomputed` may hold the test-fold predictions "A", "B" and the weights "w" when they
    were already fitted (the reported matrix), so that only the reference fits are added.
    """
    Xtr_m, Xte_m = as_model_frame(Xtr), as_model_frame(Xte)
    Xtr_d = as_model_frame(pd.concat([Xtr, depth_tr], axis=1))
    Xte_d = as_model_frame(pd.concat([Xte, depth_te], axis=1))
    pre = precomputed or {}
    w = pre["w"] if "w" in pre else hard_fn_weights(seed, Xtr_m, ytr, groups_tr)
    a = pre["A"] if "A" in pre else np.mean(
        [fit_predict(META_VARIANTS[m][2](), seed, Xtr_m, ytr, Xte_m) for m in BRANCH_A_MEMBERS],
        axis=0)
    b = pre["B"] if "B" in pre else fit_predict(lgbm_factory(), seed, Xtr_d, ytr, Xte_d, weight=w)
    ref_a, ref_b = branch_references(seed, Xtr_m, Xtr_d, ytr, groups_tr, w)
    blend = 0.5 * (ecdf_rank(ref_a, a) + ecdf_rank(ref_b, b))
    return {"A": a, "B": b, "blend": blend}


# --------------------------------------------------------------------------- stages


def members_path(cache_dir: Path, seed: int, fold: int, stage: str) -> Path:
    return cache_dir / f"{stage}_seed{seed}_fold{fold}.npz"


def stage_fit(data: dict, seed: int, mode: str, cache_dir: Path, only: list[str] | None) -> None:
    y, groups, folds = data["y"], data["groups"], data["folds"]
    masks = [c for c in data["reused"] if c.endswith("_available")]
    common = common_coverage_features(data["meta"], data["reused"])
    for fold, (tr, te) in enumerate(folds):
        if FOLD_FILTER is not None and fold not in FOLD_FILTER:
            continue
        path = members_path(cache_dir, seed, fold, "members")
        if path.exists():
            continue
        t0 = time.time()
        ytr, gtr = y[tr], groups[tr]
        train_probs, test_probs = load_or_fit_agents(data, y, tr, te, seed, fold, "real",
                                                     mode, cache_dir)
        m = fold_matrices(data, tr, te, train_probs, test_probs)
        X110_tr, X110_te = as_model_frame(m["X110_tr"]), as_model_frame(m["X110_te"])
        X115_tr = as_model_frame(pd.concat([m["X110_tr"], m["depth_tr"]], axis=1))
        X115_te = as_model_frame(pd.concat([m["X110_te"], m["depth_te"]], axis=1))
        out: dict[str, np.ndarray] = {}
        w110 = None
        names = only or list(META_VARIANTS)
        for name in names:
            matrix, kind, builder = META_VARIANTS[name]
            Xtr_, Xte_ = (X110_tr, X110_te) if matrix == "110" else (X115_tr, X115_te)
            weight = None
            if kind == "weighted":
                if w110 is None:
                    w110 = hard_fn_weights(seed, X110_tr, ytr, gtr)
                weight = w110
            out[name] = fit_predict(builder(), seed, Xtr_, ytr, Xte_, weight=weight)
        if only is None:
            if w110 is None:
                w110 = hard_fn_weights(seed, X110_tr, ytr, gtr)
            main = recipe_on(seed, m["X110_tr"], m["X110_te"], m["depth_tr"], m["depth_te"],
                             ytr, gtr, precomputed={
                                 "A": np.mean([out[k] for k in BRANCH_A_MEMBERS], axis=0),
                                 "B": out["C3C1"], "w": w110})
            out["rank_blend"] = main["blend"]
            sets = {
                "no_agent": list(data["reused"]),
                "no_masks": [c for c in m["X110_tr"].columns if c not in masks],
                "common_feats": common,
            }
            for name, cols in sets.items():
                r = recipe_on(seed, m["X110_tr"][cols], m["X110_te"][cols], m["depth_tr"],
                              m["depth_te"], ytr, gtr)
                out[f"{name}__A"], out[f"{name}__B"] = r["A"], r["B"]
                out[name] = r["blend"]
        out["test_index"] = te
        np.savez_compressed(path, **out)
        print(f"    seed={seed} fold={fold} members done in {time.time() - t0:.0f}s", flush=True)


def stage_loo(data: dict, seed: int, mode: str, cache_dir: Path) -> None:
    y, groups, folds = data["y"], data["groups"], data["folds"]
    for fold, (tr, te) in enumerate(folds):
        if FOLD_FILTER is not None and fold not in FOLD_FILTER:
            continue
        path = members_path(cache_dir, seed, fold, "loo")
        if path.exists():
            continue
        t0 = time.time()
        train_probs, test_probs = load_or_fit_agents(data, y, tr, te, seed, fold, "real",
                                                     mode, cache_dir)
        m = fold_matrices(data, tr, te, train_probs, test_probs)
        out = {}
        for agent in AGENT_NAMES:
            drop = [c for c in m["X110_tr"].columns if c.startswith(agent + "_oof")
                    or c.startswith(agent + "_singleton_oof")]
            keep = [c for c in m["X110_tr"].columns if c not in drop]
            r = recipe_on(seed, m["X110_tr"][keep], m["X110_te"][keep], m["depth_tr"],
                          m["depth_te"], y[tr], groups[tr])
            out[f"{agent}__A"], out[f"{agent}__B"] = r["A"], r["B"]
            out[agent] = r["blend"]
            out[f"{agent}__ndrop"] = np.array([len(drop)])
        out["test_index"] = te
        np.savez_compressed(path, **out)
        print(f"    loo seed={seed} fold={fold} done in {time.time() - t0:.0f}s", flush=True)


def stage_shuffle(data: dict, seed: int, mode: str, cache_dir: Path) -> None:
    y, groups, folds = data["y"], data["groups"], data["folds"]
    y_perm = permuted_labels(y, seed)
    for fold, (tr, te) in enumerate(folds):
        if FOLD_FILTER is not None and fold not in FOLD_FILTER:
            continue
        path = members_path(cache_dir, seed, fold, "shuffle")
        if path.exists():
            continue
        t0 = time.time()
        train_probs, test_probs = load_or_fit_agents(data, y_perm, tr, te, seed, fold,
                                                     "shuffle", mode, cache_dir)
        m = fold_matrices(data, tr, te, train_probs, test_probs)
        r = recipe_on(seed, m["X110_tr"], m["X110_te"], m["depth_tr"], m["depth_te"],
                      y_perm[tr], groups[tr])
        np.savez_compressed(path, A=r["A"], B=r["B"], blend=r["blend"], test_index=te)
        print(f"    shuffle seed={seed} fold={fold} done in {time.time() - t0:.0f}s", flush=True)


# --------------------------------------------------------------------------- controls

# Availability-information and agent-layer controls on the same outer folds, seeds and nested
# agent features. Each variant runs the locked recipe (Branch A, Branch B, deployable blend).
#   no_avail           catalog columns without the ten masks, and the -1 missing-value sentinel
#                      replaced by training-fold medians: the catalog part no longer encodes
#                      which fields are missing (the agent columns are kept unchanged)
#   no_avail_no_agent  the same catalog matrix without the agent columns (84 columns)
#   agent_perm         the full matrix with the 16 agent columns permuted across rows (jointly,
#                      separately in training and test): same width, no agent information
#   agents_only        the 16 agent columns alone
CONTROL_VARIANTS = ("no_avail", "no_avail_no_agent", "agent_perm", "agents_only")


def median_filled(Xtr: pd.DataFrame, Xte: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Missing values (NaN, inf and the -1 sentinel) replaced by training-fold medians."""
    def clean(X: pd.DataFrame) -> pd.DataFrame:
        X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        return X.mask(X == -1.0)
    tr, te = clean(Xtr), clean(Xte)
    med = tr.median().fillna(0.0)
    return tr.fillna(med), te.fillna(med)


def stage_controls(data: dict, seed: int, mode: str, cache_dir: Path) -> None:
    y, groups, folds = data["y"], data["groups"], data["folds"]
    masks = [c for c in data["reused"] if c.endswith("_available")]
    catalog = [c for c in data["reused"] if c not in masks]
    for fold, (tr, te) in enumerate(folds):
        if FOLD_FILTER is not None and fold not in FOLD_FILTER:
            continue
        path = members_path(cache_dir, seed, fold, "controls")
        if path.exists():
            continue
        t0 = time.time()
        ytr, gtr = y[tr], groups[tr]
        train_probs, test_probs = load_or_fit_agents(data, y, tr, te, seed, fold, "real",
                                                     mode, cache_dir)
        m = fold_matrices(data, tr, te, train_probs, test_probs)
        agent_cols = [c for c in m["X110_tr"].columns if c not in data["reused"]]
        if len(agent_cols) != 16 or len(catalog) != 84:
            raise AssertionError(f"unexpected widths: {len(agent_cols)} agent, {len(catalog)} catalog")
        ctr, cte = median_filled(m["X110_tr"][catalog], m["X110_te"][catalog])
        dtr, dte = median_filled(m["depth_tr"], m["depth_te"])
        rng = np.random.default_rng(1000 * seed + fold)
        ptr, pte = m["X110_tr"].copy(), m["X110_te"].copy()
        ptr[agent_cols] = ptr[agent_cols].to_numpy()[rng.permutation(len(ptr))]
        pte[agent_cols] = pte[agent_cols].to_numpy()[rng.permutation(len(pte))]
        variants = {
            "no_avail": (pd.concat([ctr, m["X110_tr"][agent_cols]], axis=1),
                         pd.concat([cte, m["X110_te"][agent_cols]], axis=1), dtr, dte),
            "no_avail_no_agent": (ctr, cte, dtr, dte),
            "agent_perm": (ptr, pte, m["depth_tr"], m["depth_te"]),
            "agents_only": (m["X110_tr"][agent_cols], m["X110_te"][agent_cols],
                            m["depth_tr"], m["depth_te"]),
        }
        out: dict[str, np.ndarray] = {}
        for name, (xa, xb, da, db) in variants.items():
            r = recipe_on(seed, xa, xb, da, db, ytr, gtr)
            out[f"{name}__A"], out[f"{name}__B"] = r["A"], r["B"]
            out[name] = r["blend"]
        out["test_index"] = te
        np.savez_compressed(path, **out)
        print(f"    controls seed={seed} fold={fold} done in {time.time() - t0:.0f}s", flush=True)


def stage_controls_report(data: dict, cache_dir: Path) -> dict:
    meta, y, groups = data["meta"], data["y"], data["groups"]
    n = len(meta)
    frame = meta.copy()
    vecs: dict[int, dict[str, np.ndarray]] = {}
    for seed in SEEDS:
        ctl = assemble(cache_dir, "controls", seed, n)
        mem = assemble(cache_dir, "members", seed, n)
        if ctl is None or mem is None:
            raise SystemExit(f"seed {seed} incomplete; run --stage controls first")
        v = {k: ctl[k] for k in ctl}
        for k in ("rank_blend", "no_agent", "no_masks", "C0_base"):
            v[k] = mem[k]
        v["no_agent__A"] = mem["no_agent__A"]
        v["branch_a"] = np.mean([mem[k] for k in BRANCH_A_MEMBERS], axis=0)
        vecs[seed] = v
    names = sorted(vecs[SEEDS[0]])
    per_seed = {nm: {s: per_seed_metrics(frame, vecs[s][nm]) for s in SEEDS} for nm in names}
    mean_vectors = {nm: np.mean([vecs[s][nm] for s in SEEDS], axis=0) for nm in names}
    mean_metrics = {nm: {r["scope"]: r for r in evaluate(frame, mean_vectors[nm], with_ci=False)}
                    for nm in names}
    comparisons = {  # (variant, reference): paired difference variant - reference
        "no_avail_vs_rank_blend": ("no_avail", "rank_blend"),
        "no_avail_no_agent_vs_no_agent": ("no_avail_no_agent", "no_agent"),
        "no_masks_vs_rank_blend": ("no_masks", "rank_blend"),
        "agent_perm_vs_rank_blend": ("agent_perm", "rank_blend"),
        "no_agent_vs_rank_blend": ("no_agent", "rank_blend"),
        "agent_perm_vs_no_agent": ("agent_perm", "no_agent"),
        "agents_only_vs_C0_base": ("agents_only", "C0_base"),
        "agents_only_branch_a_vs_no_agent_branch_a": ("agents_only__A", "no_agent__A"),
    }
    paired = {k: paired_table(per_seed, a, b, SEEDS) for k, (a, b) in comparisons.items()}
    host_ci = {k: host_blocked_delta_ci(y, mean_vectors[b], mean_vectors[a], groups)
               for k, (a, b) in comparisons.items()}
    summary = {"run": RUN_NAME, "seeds": SEEDS, "variants": list(CONTROL_VARIANTS),
               "comparisons": {k: list(v) for k, v in comparisons.items()},
               "mean_vector_metrics": mean_metrics, "paired": paired,
               "host_blocked_delta_ci": host_ci}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "controls_summary.json").write_text(json.dumps(summary, indent=2, default=float)
                                                   + "\n", encoding="utf-8")
    lines = [f"# {RUN_NAME} — availability and agent-layer controls", "",
             "Locked recipe on the same outer folds, seeds and nested agent features. "
             "Eight-seed mean-vector metrics; paired differences are variant minus reference.",
             "", "| variant | ROC-AUC | PR-AUC | R@P0.98 | R@P0.99 | Kepler R@P0.99 | "
             "TESS R@P0.98 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for nm in ["rank_blend", "no_masks", *CONTROL_VARIANTS, "no_agent", "C0_base"]:
        q = mean_metrics[nm]
        lines.append(f"| {nm} | {q['ALL']['roc_auc']:.4f} | {q['ALL']['pr_auc']:.4f} | "
                     f"{q['ALL']['recall_at_p980']:.4f} | {q['ALL']['recall_at_p990']:.4f} | "
                     f"{q['Kepler']['recall_at_p990']:.4f} | {q['TESS']['recall_at_p980']:.4f} |")
    lines += ["", "| comparison | ΔROC | t | ΔPR | t | ΔR@P0.98 | t | ΔR@P0.99 | t |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, p in paired.items():
        q = p["ALL"]
        cells = " | ".join(f"{q[m]['mean']:+.4f} | {q[m]['t']:.2f}"
                           for m in ("roc_auc", "pr_auc", "recall_at_p980", "recall_at_p990"))
        lines.append(f"| {k} | {cells} |")
    (OUT_DIR / "CONTROLS_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return summary


# --------------------------------------------------------------------------- search

# Development-search families (W1-W3, W6, W8) re-evaluated on the same outer folds and
# nested agent features. Every weight, threshold, specialist and calibrator is derived
# from inner GroupKFold(3) OOF scores inside the outer-train partition only.
INTERACTION_FEATURES = ("period", "depth", "snr", "duration", "star_radius")
LOCAL_FEATURES = ("log_period", "log_depth", "log_snr", "transit_duty_cycle",
                  "star_radius", "planet_radius", "equilibrium_temp", "impact_parameter")
SPECIALISTS = ("spec_lowinfo", "spec_giant", "spec_single", "spec_shortp")


def inner_oof(seed: int, factory, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
              weight: np.ndarray | None = None, fit_mask: np.ndarray | None = None) -> np.ndarray:
    """Inner GroupKFold(3) OOF on an outer-train matrix (optionally fitting on a subset)."""
    out = np.full(len(X), np.nan)
    for itr, iva in GroupKFold(HARD_FN_INNER_FOLDS).split(X, y, groups=groups):
        fit = itr if fit_mask is None else itr[fit_mask[itr]]
        model = factory(seed)
        kw = {} if weight is None else {"sample_weight": weight[fit]}
        model.fit(X.iloc[fit], y[fit], **kw)
        out[iva] = model.predict_proba(X.iloc[iva])[:, 1]
    return out


def specialist_masks(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """W6 groups; label-free, computed on the full table (definitions fixed in W6)."""
    num = lambda c: pd.to_numeric(frame[c], errors="coerce").to_numpy()  # noqa: E731
    avail = [c for c in frame.columns if c.endswith("_available")]
    n_avail = frame[avail].apply(pd.to_numeric, errors="coerce").sum(axis=1).to_numpy()
    lp = num("log_period")
    return {"spec_lowinfo": n_avail == 0, "spec_giant": num("planet_radius") > 4.0,
            "spec_single": num("sys_is_multi") <= 0, "spec_shortp": lp <= np.nanmedian(lp)}


def mission_frame(frame: pd.DataFrame) -> pd.DataFrame:
    mission = frame["source_mission"].to_numpy()
    out = pd.DataFrame(index=frame.index)
    out["mission_k2"] = (mission == "K2").astype(float)
    out["mission_tess"] = (mission == "TESS").astype(float)
    for feat in INTERACTION_FEATURES:
        base = pd.to_numeric(frame[feat], errors="coerce").to_numpy(dtype=float)
        out[f"{feat}_x_k2"] = base * (mission == "K2")
        out[f"{feat}_x_tess"] = base * (mission == "TESS")
    return out


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def stage_search(data: dict, seed: int, mode: str, cache_dir: Path) -> None:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    y, groups, folds, meta = data["y"], data["groups"], data["folds"], data["meta"]
    masks_all = specialist_masks(meta)
    pending = []
    for fold, (tr, te) in enumerate(folds):
        if FOLD_FILTER is not None and fold not in FOLD_FILTER:
            continue
        path = members_path(cache_dir, seed, fold, "search")
        if path.exists():
            continue
        lock = path.with_suffix(".lock")
        if not acquire_lock(lock):
            pending.append(path)  # another process is computing this fold
            continue
        try:
            _search_fold(data, seed, fold, tr, te, mode, cache_dir, path, masks_all)
        finally:
            lock.unlink(missing_ok=True)
    for path in pending:
        while not path.exists():
            time.sleep(20)


def acquire_lock(lock: Path) -> bool:
    """Atomic per-fold lock; a lock whose owner process is gone is taken over."""
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            pid = int(lock.read_text().strip() or 0)
            os.kill(pid, 0)
            return False
        except (ValueError, ProcessLookupError, FileNotFoundError):
            lock.unlink(missing_ok=True)
            return acquire_lock(lock)
        except PermissionError:
            return False
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return True


def _search_fold(data: dict, seed: int, fold: int, tr: np.ndarray, te: np.ndarray, mode: str,
                 cache_dir: Path, path: Path, masks_all: dict) -> None:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    y, groups, meta = data["y"], data["groups"], data["meta"]
    if True:
        t0 = time.time()
        ytr, gtr = y[tr], groups[tr]
        mis_tr = meta["source_mission"].to_numpy()[tr]
        mis_te = meta["source_mission"].to_numpy()[te]
        train_probs, test_probs = load_or_fit_agents(data, y, tr, te, seed, fold, "real",
                                                     mode, cache_dir)
        m = fold_matrices(data, tr, te, train_probs, test_probs)
        Xtr, Xte = as_model_frame(m["X110_tr"]), as_model_frame(m["X110_te"])
        out: dict[str, np.ndarray] = {}

        base_inner = inner_oof(seed, lgbm_factory(), Xtr, ytr, gtr)  # for calibration
        # weights come from an inner model without agent columns (out of fold for the stack)
        w_inner = inner_oof(seed, lgbm_factory(), non_agent(Xtr), ytr, gtr)
        base_te = fit_predict(lgbm_factory(), seed, Xtr, ytr, Xte)
        out["base"] = base_te
        thr = threshold_at_precision(ytr, w_inner, 0.99)

        # W1: hard-negative upweighting (top 5% of negatives; negatives at/above P>=0.99)
        neg = ytr == 0
        top5 = neg & (w_inner >= np.quantile(w_inner[neg], 0.95))
        above = neg & (w_inner >= thr) if not np.isnan(thr) else np.zeros_like(neg)
        for name, mask, mult in (("hardneg_top5_x2", top5, 2.0), ("hardneg_top5_x5", top5, 5.0),
                                 ("hardneg_p99_x5", above, 5.0)):
            w = np.ones(len(ytr))
            w[mask] = mult
            out[name] = fit_predict(lgbm_factory(), seed, Xtr, ytr, Xte, weight=w)

        # W2: class weights and focal sample weights (p from the fold-local inner OOF)
        for name, cw in (("posw_0.5", {0: 1.0, 1: 0.5}), ("posw_0.75", {0: 1.0, 1: 0.75}),
                         ("posw_2", {0: 1.0, 1: 2.0}), ("cw_none", None)):
            out[name] = fit_predict(lgbm_factory(class_weight=cw), seed, Xtr, ytr, Xte)
        for gamma in (0.5, 1.0, 2.0):
            p = np.clip(w_inner, 1e-6, 1 - 1e-6)
            w = np.where(ytr == 1, (1 - p) ** gamma, p ** gamma)
            w = w / w.mean()
            out[f"focal_{gamma}"] = fit_predict(lgbm_factory(class_weight=None), seed,
                                                Xtr, ytr, Xte, weight=w)

        # W3: mission interactions (B), separate per-mission models (C), per-mission
        # logistic calibrator on pooled score + local features (D)
        mf_tr = mission_frame(m["meta_tr"]).reset_index(drop=True)
        mf_te = mission_frame(m["meta_te"]).reset_index(drop=True)
        out["mission_interactions"] = fit_predict(
            lgbm_factory(), seed, as_model_frame(pd.concat([m["X110_tr"], mf_tr], axis=1)), ytr,
            as_model_frame(pd.concat([m["X110_te"], mf_te], axis=1)))
        sep = np.full(len(te), np.nan)
        cal_d = np.full(len(te), np.nan)
        loc_tr = as_model_frame(m["meta_tr"][list(LOCAL_FEATURES)]).to_numpy(float)
        loc_te = as_model_frame(m["meta_te"][list(LOCAL_FEATURES)]).to_numpy(float)
        Xc_tr = np.column_stack([_logit(base_inner), loc_tr])
        Xc_te = np.column_stack([_logit(base_te), loc_te])
        for mission in MISSIONS:
            a, b = mis_tr == mission, mis_te == mission
            sep[b] = fit_predict(lgbm_factory(), seed, Xtr[a], ytr[a], Xte[b])
            cal = Pipeline([("scale", StandardScaler()),
                            ("lr", LogisticRegression(max_iter=2000, class_weight="balanced",
                                                      random_state=seed))])
            cal.fit(Xc_tr[a], ytr[a])
            cal_d[b] = cal.predict_proba(Xc_te[b])[:, 1]
        out["mission_separate"] = sep
        out["mission_calibrator"] = cal_d

        # W6: restricted specialists as stacked features (inner OOF on outer-train)
        spec_tr, spec_te = {}, {}
        for name in SPECIALISTS:
            mask_tr = masks_all[name][tr]
            spec_tr[name] = inner_oof(seed, lgbm_factory(), Xtr, ytr, gtr, fit_mask=mask_tr)
            spec_te[name] = fit_predict(lgbm_factory(), seed, Xtr[mask_tr], ytr[mask_tr], Xte)
        S_tr = pd.DataFrame(spec_tr)
        S_te = pd.DataFrame(spec_te)
        out["specialists_4"] = fit_predict(lgbm_factory(), seed, pd.concat([Xtr, S_tr], axis=1),
                                           ytr, pd.concat([Xte, S_te], axis=1))
        out["specialists_mean"] = fit_predict(
            lgbm_factory(), seed, pd.concat([Xtr, S_tr.mean(axis=1).rename("spec_mean")], axis=1),
            ytr, pd.concat([Xte, S_te.mean(axis=1).rename("spec_mean")], axis=1))

        # W8: Platt / isotonic calibration of the baseline, global and per mission,
        # fitted on the inner OOF scores of outer-train rows only
        platt = LogisticRegression(max_iter=2000).fit(_logit(base_inner)[:, None], ytr)
        out["platt_global"] = platt.predict_proba(_logit(base_te)[:, None])[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(base_inner, ytr)
        out["isotonic_global"] = iso.predict(base_te)
        pm, im = np.full(len(te), np.nan), np.full(len(te), np.nan)
        for mission in MISSIONS:
            a, b = mis_tr == mission, mis_te == mission
            pl = LogisticRegression(max_iter=2000).fit(_logit(base_inner[a])[:, None], ytr[a])
            pm[b] = pl.predict_proba(_logit(base_te[b])[:, None])[:, 1]
            iso_m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(base_inner[a], ytr[a])
            im[b] = iso_m.predict(base_te[b])
        out["platt_mission"], out["isotonic_mission"] = pm, im

        out["test_index"] = te
        np.savez_compressed(path, **out)
        print(f"    search seed={seed} fold={fold} done in {time.time() - t0:.0f}s", flush=True)


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error, equal-width bins on [0, 1] (as in W8)."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean())
                     for b in range(n_bins) if (idx == b).any()))


def stage_search_report(data: dict, cache_dir: Path) -> dict:
    meta, y = data["meta"], data["y"]
    n, frame = len(meta), meta.copy()
    by_seed = {}
    for seed in SEEDS:
        vec = assemble(cache_dir, "search", seed, n)
        if vec is None:
            raise SystemExit(f"search seed {seed} incomplete")
        by_seed[seed] = vec
    names = sorted(by_seed[SEEDS[0]])
    per_seed = {k: {s: per_seed_metrics(frame, by_seed[s][k]) for s in SEEDS} for k in names}
    mean_vec = {k: np.mean([by_seed[s][k] for s in SEEDS], axis=0) for k in names}
    result = {"run": RUN_NAME, "baseline": "base (single LightGBM, 110 nested columns)",
              "variants": {}}
    for k in names:
        mv = {r["scope"]: r for r in evaluate(frame, mean_vec[k], with_ci=False)}
        entry = {"mean_vector": mv}
        if k != "base":
            entry["paired_vs_base"] = paired_table(per_seed, k, "base", SEEDS)
            entry["paired_vs_base_selection"] = paired_table(per_seed, k, "base", SELECTION_SEEDS)
            entry["paired_vs_base_confirmation"] = paired_table(per_seed, k, "base",
                                                                CONFIRMATION_SEEDS)
        calib = {}
        for scope in SCOPES:
            mask = np.ones(n, bool) if scope == "ALL" else (meta["source_mission"] == scope).to_numpy()
            p = np.clip(mean_vec[k][mask], 0, 1)
            calib[scope] = {"ece": ece(y[mask], p), "brier": float(np.mean((p - y[mask]) ** 2))}
        entry["calibration"] = calib
        result["variants"][k] = entry
    (OUT_DIR / "search_summary.json").write_text(json.dumps(result, indent=1, default=float) + "\n",
                                                 encoding="utf-8")
    np.savez_compressed(OUT_DIR / "search_oof_vectors.npz",
                        **{f"{k}::{s}": by_seed[s][k] for s in SEEDS for k in names})
    lines = [f"# {RUN_NAME} — development-search families on the physical-host folds", "",
             "| variant | pooled R@P0.99 | ΔR@P0.99 (paired) | t | ΔPR-AUC | ROC-AUC | ECE |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for k in names:
        e = result["variants"][k]
        a = e["mean_vector"]["ALL"]
        if k == "base":
            lines.append(f"| {k} | {a['recall_at_p990']:.4f} | — | — | — | {a['roc_auc']:.4f} | "
                         f"{e['calibration']['ALL']['ece']:.4f} |")
            continue
        p = e["paired_vs_base"]["ALL"]
        lines.append(f"| {k} | {a['recall_at_p990']:.4f} | {p['recall_at_p990']['mean']:+.4f} | "
                     f"{p['recall_at_p990']['t']:.2f} | {p['pr_auc']['mean']:+.4f} | "
                     f"{a['roc_auc']:.4f} | {e['calibration']['ALL']['ece']:.4f} |")
    (OUT_DIR / "SEARCH_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return result


# --------------------------------------------------------------------------- assembly


def assemble(cache_dir: Path, stage: str, seed: int, n: int) -> dict[str, np.ndarray] | None:
    vectors: dict[str, np.ndarray] = {}
    for fold in range(OUTER_FOLDS):
        path = members_path(cache_dir, seed, fold, stage)
        if not path.exists():
            return None
        z = np.load(path)
        te = z["test_index"]
        for key in z.files:
            if key == "test_index" or key.endswith("__ndrop"):
                continue
            vectors.setdefault(key, np.full(n, np.nan))[te] = z[key]
    for key, vec in vectors.items():
        if np.isnan(vec).any():
            raise AssertionError(f"{stage} seed={seed}: incomplete OOF for {key}")
    return vectors


def blend(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 0.5 * (percentile_rank(a) + percentile_rank(b))


def derived_vectors(v: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = dict(v)
    out["branch_a"] = np.mean([v[m] for m in BRANCH_A_MEMBERS], axis=0)
    out["branch_b"] = v["C3C1"]
    # "rank_blend" and the feature-set blends are stored per fold (deployable rule)
    return out


def per_seed_metrics(frame: pd.DataFrame, vec: np.ndarray) -> dict[str, dict]:
    return {r["scope"]: r for r in evaluate(frame, vec, with_ci=False)}


METRICS = ("roc_auc", "pr_auc", "recall_at_p980", "recall_at_p990", "best_f1")
SCOPES = ("ALL", *MISSIONS)


def paired_table(per_seed: dict[str, dict[int, dict]], name: str, base: str,
                 seeds: list[int]) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for scope in SCOPES:
        out[scope] = {}
        for metric in METRICS:
            a = np.array([per_seed[base][s][scope][metric] for s in seeds], float)
            b = np.array([per_seed[name][s][scope][metric] for s in seeds], float)
            out[scope][metric] = paired_delta(a, b)
    return out


def seed_stats(per_seed: dict[int, dict], seeds: list[int], scope: str, metric: str) -> dict:
    vals = np.array([per_seed[s][scope][metric] for s in seeds], float)
    return {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(vals.min()), "max": float(vals.max()),
            "values": {str(s): float(per_seed[s][scope][metric]) for s in seeds}}


def fold_composition(data: dict) -> list[dict]:
    meta, y, groups = data["meta"], data["y"], data["groups"]
    rows = []
    for i, (tr, te) in enumerate(data["folds"]):
        shared_phys = len(set(groups[tr]) & set(groups[te]))
        hs = meta["source_mission"].astype(str) + ":" + meta["host_star_id"].astype(str)
        shared_ids = len(set(hs.iloc[tr]) & set(hs.iloc[te]))
        rows.append({"fold": i, "n_test": int(len(te)), "positive_rate": float(y[te].mean()),
                     "shared_physical_hosts": shared_phys,
                     "shared_mission_native_ids": shared_ids,
                     "n_test_groups": int(len(set(groups[te])))})
    return rows


def stage_report(data: dict, cache_dir: Path) -> dict:
    meta, y, groups = data["meta"], data["y"], data["groups"]
    n = len(meta)
    frame = meta.copy()

    raw_by_seed = {}
    for seed in SEEDS:
        vec = assemble(cache_dir, "members", seed, n)
        if vec is None:
            raise SystemExit(f"seed {seed} incomplete; run --stage fit first")
        raw_by_seed[seed] = derived_vectors(vec)
    names = sorted(next(iter(raw_by_seed.values())).keys())
    per_seed = {name: {s: per_seed_metrics(frame, raw_by_seed[s][name]) for s in SEEDS}
                for name in names}
    mean_vectors = {name: np.mean([raw_by_seed[s][name] for s in SEEDS], axis=0)
                    for name in names}

    headline_names = ["rank_blend", "C0_base", "branch_a", "branch_b", "no_agent",
                      "no_masks", "common_feats"]
    mean_metrics = {}
    for name in names:
        with_ci = name in ("rank_blend", "C0_base")
        mean_metrics[name] = {r["scope"]: r for r in evaluate(frame, mean_vectors[name],
                                                               with_ci=with_ci)}

    paired = {name: paired_table(per_seed, name, "C0_base", SEEDS)
              for name in names if name != "C0_base"}
    paired_sel = {name: paired_table(per_seed, name, "C0_base", SELECTION_SEEDS)
                  for name in names if name != "C0_base"}
    paired_conf = {name: paired_table(per_seed, name, "C0_base", CONFIRMATION_SEEDS)
                   for name in names if name != "C0_base"}
    vs_blend = {name: paired_table(per_seed, name, "rank_blend", SEEDS)
                for name in ("no_agent", "no_masks", "common_feats")}

    delta_ci = host_blocked_delta_ci(y, mean_vectors["C0_base"], mean_vectors["rank_blend"],
                                     groups)
    delta_ci_vs_a = host_blocked_delta_ci(y, mean_vectors["branch_a"], mean_vectors["rank_blend"],
                                          groups)

    # Kepler + TESS only (K2 parameters differ in provenance between planets and false
    # positives, see availability_by_label.csv); same models, K2 rows left out of scoring.
    from harness import bootstrap_ci, scope_metrics
    kt = (meta["source_mission"] != "K2").to_numpy()
    kepler_tess = {}
    for name in ("rank_blend", "C0_base", "branch_a", "branch_b"):
        row = scope_metrics(y[kt], mean_vectors[name][kt], "Kepler+TESS")
        row.update(bootstrap_ci(y[kt], mean_vectors[name][kt], groups[kt]))
        kepler_tess[name] = row
    kt_paired = {}
    for name in ("rank_blend", "branch_a", "branch_b"):
        kt_paired[name] = {}
        for metric in METRICS:
            def m_of(vec, metric=metric):
                r = scope_metrics(y[kt], vec[kt], "kt")
                return r[metric]
            a_vals = np.array([m_of(raw_by_seed[s]["C0_base"]) for s in SEEDS])
            b_vals = np.array([m_of(raw_by_seed[s][name]) for s in SEEDS])
            kt_paired[name][metric] = paired_delta(a_vals, b_vals)
    kt_delta_ci = host_blocked_delta_ci(y[kt], mean_vectors["C0_base"][kt],
                                        mean_vectors["rank_blend"][kt], groups[kt])

    # availability of each catalog field by class within each mission
    proc = data["raw"]
    avail_rows = []
    for mission in MISSIONS:
        sub = proc[proc["source_mission"] == mission]
        for column in data["reused"][:40]:
            if column.endswith("_available") or column not in sub:
                continue
            v = pd.to_numeric(sub[column], errors="coerce")
            p1 = float(v[sub["target"] == 1].notna().mean())
            p0 = float(v[sub["target"] == 0].notna().mean())
            avail_rows.append({"mission": mission, "feature": column,
                               "present_planets": p1, "present_false_positives": p0,
                               "difference": p1 - p0})
    pd.DataFrame(avail_rows).sort_values(["mission", "difference"], key=None).to_csv(
        OUT_DIR / "availability_by_label.csv", index=False)

    rb_seed = {scope: {metric: seed_stats(per_seed["rank_blend"], SEEDS, scope, metric)
                       for metric in METRICS} for scope in SCOPES}
    rb_sel = seed_stats(per_seed["rank_blend"], SELECTION_SEEDS, "ALL", "recall_at_p990")
    rb_conf = seed_stats(per_seed["rank_blend"], CONFIRMATION_SEEDS, "ALL", "recall_at_p990")

    # Agent outer-test OOF probabilities: standalone AUCs and diversity.
    agent_oof = {s: np.full((n, len(AGENT_NAMES)), np.nan) for s in SEEDS}
    for s in SEEDS:
        for fold, (tr, te) in enumerate(data["folds"]):
            z = np.load(agent_cache_path(cache_dir, "real", s, fold), allow_pickle=True)
            probs = z["test_probs"].item()
            for j, agent in enumerate(AGENT_NAMES):
                agent_oof[s][te, j] = probs[f"{agent}_oof_probability"]
    agent_mean = np.mean([agent_oof[s] for s in SEEDS], axis=0)
    agent_auc = {}
    for j, agent in enumerate(AGENT_NAMES):
        row = {"ALL": float(roc_auc_score(y, agent_mean[:, j]))}
        for mission in MISSIONS:
            mask = (meta["source_mission"] == mission).to_numpy()
            row[mission] = float(roc_auc_score(y[mask], agent_mean[mask, j]))
        agent_auc[agent] = row

    def mean_offdiag_spearman(mat: np.ndarray) -> float:
        rho = spearmanr(mat).correlation
        k = rho.shape[0]
        return float((rho.sum() - np.trace(rho)) / (k * (k - 1)))

    spearman = {
        "seed_42": mean_offdiag_spearman(agent_oof[42]),
        "mean_over_seeds": float(np.mean([mean_offdiag_spearman(agent_oof[s]) for s in SEEDS])),
        "seed_mean_vectors": mean_offdiag_spearman(agent_mean),
    }

    # Leave-one-agent (single seed).
    loo = None
    loo_raw = assemble(cache_dir, "loo", LOO_SEED, n)
    if loo_raw is not None:
        full = per_seed["rank_blend"][LOO_SEED]["ALL"]
        loo = {"seed": LOO_SEED, "full": {"roc_auc": full["roc_auc"],
                                          "recall_at_p990": full["recall_at_p990"]},
               "agents": {}}
        for agent in AGENT_NAMES:
            vec = loo_raw[agent]
            r = per_seed_metrics(frame, vec)["ALL"]
            loo["agents"][agent] = {"roc_auc": r["roc_auc"], "pr_auc": r["pr_auc"],
                                    "recall_at_p990": r["recall_at_p990"],
                                    "delta_roc_auc": r["roc_auc"] - full["roc_auc"],
                                    "delta_recall_at_p990": r["recall_at_p990"] - full["recall_at_p990"]}

    shuffle = None
    sh_raw = assemble(cache_dir, "shuffle", SHUFFLE_SEED, n)
    if sh_raw is not None:
        vec = sh_raw["blend"]
        y_perm = permuted_labels(y, SHUFFLE_SEED)
        shuffle = {"seed": SHUFFLE_SEED,
                   "roc_auc_vs_permuted_labels": float(roc_auc_score(y_perm, vec)),
                   "roc_auc_vs_true_labels": float(roc_auc_score(y, vec))}

    masks = [c for c in data["reused"] if c.endswith("_available")]
    common = common_coverage_features(meta, data["reused"])

    def strip(d: dict) -> dict:
        return {k: v for k, v in d.items()}

    result = {
        "run": RUN_NAME,
        "protocol": {
            "outer": f"GroupKFold({OUTER_FOLDS}) on {GROUP_COL}",
            "n_rows": int(n), "n_groups": int(len(set(groups))),
            "agents": "configured fixed-weight ensembles (Table 4), nested inner "
                      f"GroupKFold({AGENT_INNER_FOLDS}) on {GROUP_COL} within outer-train; "
                      "refit on outer-train for outer-test",
            "hard_fn": f"inner GroupKFold({HARD_FN_INNER_FOLDS}) on {GROUP_COL} within outer-train",
            "seeds": SEEDS, "selection_seeds": SELECTION_SEEDS,
            "confirmation_seeds": CONFIRMATION_SEEDS,
            "n_features": {"110": 110, "115": 115, "no_agent": len(data["reused"]),
                           "no_masks": 110 - len(masks), "common_feats": len(common)},
            "n_masks": len(masks),
        },
        "fold_composition": fold_composition(data),
        "mean_vector_metrics": {k: mean_metrics[k] for k in names},
        "paired_vs_baseline": paired,
        "paired_vs_baseline_selection_seeds": paired_sel,
        "paired_vs_baseline_confirmation_seeds": paired_conf,
        "paired_vs_rank_blend": vs_blend,
        "rank_blend_host_blocked_delta_ci_vs_baseline": delta_ci,
        "rank_blend_host_blocked_delta_ci_vs_branch_a": delta_ci_vs_a,
        "kepler_tess": {"mean_vector_metrics": kepler_tess, "paired_vs_baseline": kt_paired,
                        "rank_blend_host_blocked_delta_ci_vs_baseline": kt_delta_ci},
        "n_excluded_non_transit": data.get("n_excluded_non_transit"),
        "rank_blend_seed_summary": rb_seed,
        "rank_blend_selection_vs_confirmation_r99": {"selection": rb_sel,
                                                     "confirmation": rb_conf},
        "agent_outer_oof_auc_seed_mean": agent_auc,
        "agent_spearman_mean_offdiag": spearman,
        "leave_one_agent": loo,
        "shuffle_control": shuffle,
        "headline_variants": headline_names,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(json.dumps(result, indent=2, default=float) + "\n",
                                          encoding="utf-8")
    flat = {f"{name}::{s}": raw_by_seed[s][name] for s in SEEDS for name in names}
    np.savez_compressed(OUT_DIR / "oof_vectors.npz", **flat)
    pred = meta[["row_index", "host_star_id", GROUP_COL, "source_mission", "target"]].copy()
    for name in ("rank_blend", "C0_base", "branch_a", "branch_b", "no_agent"):
        pred[f"{name}_oof"] = mean_vectors[name]
    pred.to_csv(OUT_DIR / "meta_model_oof_predictions.csv", index=False)
    write_report(result)
    return result


def write_report(r: dict) -> None:
    mv = r["mean_vector_metrics"]
    lines = [f"# {r['run']}", "",
             "Physical-host nested evaluation of the locked rank blend. Outer "
             f"{r['protocol']['outer']}; {r['protocol']['n_groups']} host groups; agents: "
             f"{r['protocol']['agents']}. Eight seeds.", "",
             "## Rank blend (eight-seed mean vector)", "",
             "| scope | ROC-AUC | PR-AUC | R@P0.98 | R@P0.99 | TP | FP | best F1 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for scope in SCOPES:
        m = mv["rank_blend"][scope]
        lines.append(f"| {scope} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | "
                     f"{m['recall_at_p980']:.4f} | {m['recall_at_p990']:.4f} | {m['p99_tp']} | "
                     f"{m['p99_fp']} | {m['best_f1']:.4f} |")
    b = mv["C0_base"]["ALL"]
    a = mv["rank_blend"]["ALL"]
    lines += ["", f"Baseline LightGBM pooled: TP {b['p99_tp']} / FP {b['p99_fp']}; "
              f"rank blend recovers {a['p99_tp'] - b['p99_tp']:+d} planets at P>=0.99.", "",
              "## Paired eight-seed tests versus the baseline (pooled)", "",
              "| variant | ΔR@P0.99 | t | ΔPR-AUC | t | ΔTESS R@P0.99 |", "|---|---:|---:|---:|---:|---:|"]
    for name, p in r["paired_vs_baseline"].items():
        if name.endswith("__A") or name.endswith("__B"):
            continue
        q = p["ALL"]
        lines.append(f"| {name} | {q['recall_at_p990']['mean']:+.4f} | {q['recall_at_p990']['t']:.2f} | "
                     f"{q['pr_auc']['mean']:+.4f} | {q['pr_auc']['t']:.2f} | "
                     f"{p['TESS']['recall_at_p990']['mean']:+.4f} |")
    if r["shuffle_control"]:
        lines += ["", f"Shuffled-label control (seed {r['shuffle_control']['seed']}): ROC-AUC "
                  f"{r['shuffle_control']['roc_auc_vs_permuted_labels']:.4f}"]
    lines += ["", "Full numbers: `summary.json`."]
    (OUT_DIR / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    global OUT_DIR, CACHE_DIR, FOLD_FILTER
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("fit", "loo", "shuffle", "search", "report",
                                       "search-report", "controls", "controls-report"),
                   required=True)
    p.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    p.add_argument("--agent-mode", choices=("ensemble", "primary"), default="ensemble")
    p.add_argument("--cache-dir", default=None,
                   help="override the cache directory (code checks only)")
    p.add_argument("--only", default=None, help="comma-separated META_VARIANTS subset (checks)")
    p.add_argument("--folds", default=None, help="comma-separated outer folds (one process per "
                   "fold keeps memory bounded)")
    args = p.parse_args()
    cache_dir = Path(args.cache_dir) if args.cache_dir else CACHE_DIR
    if args.agent_mode == "primary" and args.cache_dir is None:
        raise SystemExit("--agent-mode primary is a code check; pass --cache-dir")
    if args.folds:
        FOLD_FILTER = {int(f) for f in args.folds.split(",")}
    data = load_data()
    seeds = [int(s) for s in args.seeds.split(",") if s]
    only = [x for x in args.only.split(",")] if args.only else None
    print(f"{RUN_NAME} | stage={args.stage} | seeds={seeds} | agents={args.agent_mode} | "
          f"groups={len(set(data['groups']))}", flush=True)
    if args.stage == "report":
        stage_report(data, cache_dir)
        return 0
    if args.stage == "search-report":
        stage_search_report(data, cache_dir)
        return 0
    if args.stage == "controls-report":
        stage_controls_report(data, cache_dir)
        return 0
    for seed in seeds:
        if args.stage == "fit":
            stage_fit(data, seed, args.agent_mode, cache_dir, only)
        elif args.stage == "loo":
            stage_loo(data, seed, args.agent_mode, cache_dir)
        elif args.stage == "search":
            stage_search(data, seed, args.agent_mode, cache_dir)
        elif args.stage == "controls":
            stage_controls(data, seed, args.agent_mode, cache_dir)
        else:
            stage_shuffle(data, seed, args.agent_mode, cache_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
