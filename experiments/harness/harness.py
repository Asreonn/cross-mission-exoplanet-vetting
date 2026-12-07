#!/usr/bin/env python3.12
"""Shared evaluation harness for the catalog-only high-precision experiment program.

W9 uses the archived Catalog-v2 meta table and GroupKFold(5) on mission-native
`host_star_id`. Harness variants share the folds of their input frame. When that
frame carries `physical_host_group_id`, the harness groups by that column.

The harness checks feature names and fits each meta model on its training rows.
Its default inputs include archived agent OOF columns computed across the full
sample, so meta-level OOF alone does not validate the upstream agent layer.
The nested robustness runs use the metric helpers and rebuild their own agent
features. Pooled and per-mission metrics include PR-AUC, R@P0.98/0.99/0.995,
and the confusion counts at the P>=0.99 operating point.

Usage from an experiment script:

    from harness import Harness, evaluate, lgbm_factory
    h = Harness()
    result = h.run("my_variant", lgbm_factory(num_leaves=31), seeds=(42, 1337, 2023))
    h.save("experiments/reports/my_experiment.json")
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline_2" / "scripts"))
sys.path.insert(0, str(REPO / "scripts"))
from config import EXCLUDED_LABEL_ADJACENT_FEATURES, META_MODEL_CONFIGS  # noqa: E402
from config import N_JOBS as N_THREADS  # noqa: E402
from run_registry import CANONICAL_RUN  # noqa: E402

CANONICAL_RESULTS = REPO / "runs" / CANONICAL_RUN / "results"
META_OOF = CANONICAL_RESULTS / "meta_dataset_oof.csv"
RAW_CATALOG = REPO / "processed_data" / "phase2_enriched.csv"

ID_COLS = ("row_index", "host_star_id", "source_mission", "target",
           "physical_host_group_id", "match_basis")
N_FOLDS = 5
MISSIONS = ("Kepler", "K2", "TESS")
PRECISION_FLOORS = (0.98, 0.99, 0.995)
DEFAULT_SEEDS = (42, 1337, 2023)
N_BOOTSTRAP = 400

#: Substrings that mark a column as coming from data this program forbids. Checked against
#: every feature name before any fit. Kept deliberately broad -- a false alarm costs one
#: rename, a miss costs the whole result.
FORBIDDEN_SUBSTRINGS = (
    "fp_flag", "robovetter", "disposition", "koi_score", "koi_pdisp", "koi_fpflag",
    "lightcurve", "light_curve", "_lc_", "sap_flux", "flux_series", "flux_std",
    "pixel", "centroid", "difference_image", "tpf", "cnn", "agent_9", "agent_10",
    "folded", "phase_fold", "cadence", "quarter_", "sector_", "dv_", "mes_bin",
)

#: Catalog columns whose names brush against a forbidden token but are ordinary tabular
#: measurements. `insolation_flux` is stellar irradiance in Earth units, a scalar from the
#: catalog -- not a flux time series. Anything added here needs a one-line justification.
ALLOWED_DESPITE_TOKEN = {
    "insolation_flux": "scalar stellar irradiance S/S_earth from the catalog",
}


# --------------------------------------------------------------------------
# leak checks
# --------------------------------------------------------------------------

def assert_features_allowed(columns: Sequence[str]) -> None:
    """Raise unless every column is a legitimate catalog-derived feature."""
    banned = set(EXCLUDED_LABEL_ADJACENT_FEATURES)
    hits = sorted(c for c in columns if c in banned)
    if hits:
        raise ValueError(f"label-adjacent columns in feature matrix: {hits}")

    lowered = {c: c.lower() for c in columns if c not in ALLOWED_DESPITE_TOKEN}
    forbidden = sorted(
        c for c, low in lowered.items()
        # agent_9/agent_10 are the light-curve and pixel agents; agent_1..8 are catalog-only
        if any(token in low for token in FORBIDDEN_SUBSTRINGS)
    )
    if forbidden:
        raise ValueError(f"forbidden (non-catalog or label-derived) columns: {forbidden}")

    for column in columns:
        if column in ID_COLS:
            raise ValueError(f"identifier column used as a feature: {column}")


def assert_agent_columns_are_flag_free() -> None:
    """The agent probabilities must come from the run that excludes the flags."""
    schema = json.loads((CANONICAL_RESULTS / "meta_dataset_schema.json").read_text())
    excluded = set(schema.get("label_adjacent_excluded", []))
    if not excluded:
        raise ValueError(
            f"{CANONICAL_RUN} schema records no label-adjacent exclusions -- the agent "
            "probabilities may have been produced by a flag-reading agent layer"
        )
    present = {
        column
        for key in ("engineered_feature_columns", "system_context_columns",
                    "domain_evidence_columns", "raw_catalog_columns")
        for column in schema.get(key, [])
    }
    leaked = sorted(excluded & present)
    if leaked:
        raise ValueError(f"canonical run's own meta input carries: {leaked}")


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

def recall_at_precision(y: np.ndarray, score: np.ndarray, floor: float) -> float:
    """Highest recall on the PR curve whose precision still clears `floor`."""
    if len(np.unique(y)) < 2:
        return float("nan")
    precision, recall, _ = precision_recall_curve(y, score)
    eligible = precision[:-1] >= floor
    return float(recall[:-1][eligible].max()) if eligible.any() else 0.0


def threshold_at_precision(y: np.ndarray, score: np.ndarray, floor: float) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    precision, recall, thresholds = precision_recall_curve(y, score)
    eligible = precision[:-1] >= floor
    if not eligible.any():
        return float("nan")
    best = np.flatnonzero(eligible)[int(np.argmax(recall[:-1][eligible]))]
    return float(thresholds[best])


def best_f1(y: np.ndarray, score: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    if not len(f1):
        return float("nan")
    return float(f1_score(y, (score >= thresholds[int(np.nanargmax(f1))]).astype(int)))


def scope_metrics(y: np.ndarray, score: np.ndarray, scope: str) -> dict:
    """Every number the program requires, for one population."""
    out = {
        "scope": scope,
        "n": int(len(y)),
        "n_positive": int(y.sum()),
        "roc_auc": float(roc_auc_score(y, score)) if len(np.unique(y)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y, score)) if len(np.unique(y)) > 1 else float("nan"),
        "best_f1": best_f1(y, score),
    }
    for floor in PRECISION_FLOORS:
        out[f"recall_at_p{int(floor * 1000):03d}"] = recall_at_precision(y, score, floor)

    # confusion counts at the P>=0.99 operating point
    threshold = threshold_at_precision(y, score, 0.99)
    if np.isnan(threshold):
        out.update({"p99_threshold": float("nan"), "p99_tp": 0, "p99_fp": 0,
                    "p99_fn": int(y.sum()), "p99_tn": int((1 - y).sum())})
    else:
        tn, fp, fn, tp = confusion_matrix(y, (score >= threshold).astype(int),
                                          labels=[0, 1]).ravel()
        out.update({"p99_threshold": float(threshold), "p99_tp": int(tp),
                    "p99_fp": int(fp), "p99_fn": int(fn), "p99_tn": int(tn)})
    return out


def bootstrap_ci(y: np.ndarray, score: np.ndarray, groups: np.ndarray,
                 seed: int = 42, n_boot: int = N_BOOTSTRAP) -> dict:
    """Host-blocked bootstrap: resample whole host stars, not rows."""
    rng = np.random.default_rng(seed)
    hosts = np.unique(groups)
    index_by_host = {h: np.flatnonzero(groups == h) for h in hosts}
    draws: dict[str, list[float]] = {"roc_auc": [], "pr_auc": [], "recall_at_p990": []}
    for _ in range(n_boot):
        picked = rng.choice(hosts, size=len(hosts), replace=True)
        idx = np.concatenate([index_by_host[h] for h in picked])
        yb, sb = y[idx], score[idx]
        if len(np.unique(yb)) < 2:
            continue
        draws["roc_auc"].append(roc_auc_score(yb, sb))
        draws["pr_auc"].append(average_precision_score(yb, sb))
        draws["recall_at_p990"].append(recall_at_precision(yb, sb, 0.99))
    return {
        f"{k}_ci": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        for k, v in draws.items() if v
    }


def group_ids(frame: pd.DataFrame) -> np.ndarray:
    """Prefer physical_host_group_id when present; else mission-native host_star_id."""
    if "physical_host_group_id" in frame.columns:
        return frame["physical_host_group_id"].astype(str).to_numpy()
    return frame["host_star_id"].astype(str).to_numpy()


def evaluate(frame: pd.DataFrame, score: np.ndarray, with_ci: bool = True) -> list[dict]:
    """Pooled plus per-mission metrics for one OOF score vector."""
    y = frame["target"].to_numpy()
    groups = group_ids(frame)
    rows = [scope_metrics(y, score, "ALL")]
    if with_ci:
        rows[0].update(bootstrap_ci(y, score, groups))
    for mission in MISSIONS:
        mask = (frame["source_mission"] == mission).to_numpy()
        if mask.sum() == 0 or len(np.unique(y[mask])) < 2:
            continue
        row = scope_metrics(y[mask], score[mask], mission)
        if with_ci:
            row.update(bootstrap_ci(y[mask], score[mask], groups[mask]))
        rows.append(row)
    return rows


# --------------------------------------------------------------------------
# model factories
# --------------------------------------------------------------------------

def lgbm_factory(**overrides) -> Callable[[int], object]:
    """The canonical LightGBM meta config, with overrides. `n_jobs` stays capped."""
    params = {**META_MODEL_CONFIGS["lightgbm_meta"], **overrides}

    class_weight = params.pop("class_weight", "balanced")

    def build(seed: int):
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**params, class_weight=class_weight,
                              random_state=seed, n_jobs=N_THREADS, verbose=-1)
    return build


def catboost_factory(**overrides) -> Callable[[int], object]:
    defaults = dict(iterations=1200, learning_rate=0.03, depth=6, l2_leaf_reg=3)
    params = {**defaults, **overrides}

    def build(seed: int):
        from catboost import CatBoostClassifier
        return CatBoostClassifier(**params, loss_function="Logloss",
                                  auto_class_weights="Balanced", random_seed=seed,
                                  thread_count=N_THREADS, verbose=False, allow_writing_files=False)
    return build


def xgboost_factory(**overrides) -> Callable[[int], object]:
    defaults = dict(n_estimators=1200, learning_rate=0.03, max_depth=5,
                    subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0)
    params = {**defaults, **overrides}

    def build(seed: int):
        from xgboost import XGBClassifier
        return XGBClassifier(**params, tree_method="hist", eval_metric="logloss",
                             random_state=seed, n_jobs=N_THREADS)
    return build


def extratrees_factory(**overrides) -> Callable[[int], object]:
    defaults = dict(n_estimators=800, min_samples_leaf=2, max_features="log2")
    params = {**defaults, **overrides}

    def build(seed: int):
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(**params, class_weight="balanced",
                                    random_state=seed, n_jobs=N_THREADS)
    return build


# --------------------------------------------------------------------------
# the harness
# --------------------------------------------------------------------------

@dataclass
class Harness:
    """Fixed data, fixed folds, fixed metrics.

    `features=None` uses the canonical 110-feature meta input. Pass a list to restrict or
    extend it; anything you pass is leak-checked before a single fit happens.
    """

    features: Sequence[str] | None = None
    extra_frame: pd.DataFrame | None = None
    results: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        assert_agent_columns_are_flag_free()
        self.frame = pd.read_csv(META_OOF)
        if self.extra_frame is not None:
            overlap = set(self.extra_frame.columns) & set(self.frame.columns) - {"row_index"}
            if overlap:
                raise ValueError(f"extra_frame duplicates existing columns: {sorted(overlap)}")
            self.frame = self.frame.merge(self.extra_frame, on="row_index",
                                          how="left", validate="one_to_one")
        self.y = self.frame["target"].to_numpy()
        self.groups = pd.Series(group_ids(self.frame), index=self.frame.index)
        chosen = list(self.features) if self.features is not None else [
            c for c in self.frame.columns if c not in ID_COLS
        ]
        assert_features_allowed(chosen)
        self.feature_names = chosen
        self.X = (self.frame[chosen].apply(pd.to_numeric, errors="coerce")
                  .replace([np.inf, -np.inf], np.nan).fillna(-1.0))
        # Materialise the grouped folds once for variants evaluated on this frame.
        self.folds = list(GroupKFold(N_FOLDS).split(self.X, self.y, groups=self.groups))

    # -- core -------------------------------------------------------------

    def oof(self, factory: Callable[[int], object], seed: int,
            sample_weight: np.ndarray | None = None) -> np.ndarray:
        """Score each row with a meta model fitted on that fold's training rows."""
        scores = np.full(len(self.X), np.nan)
        for train_idx, test_idx in self.folds:
            model = factory(seed)
            kwargs = {}
            if sample_weight is not None:
                kwargs["sample_weight"] = sample_weight[train_idx]
            model.fit(self.X.iloc[train_idx], self.y[train_idx], **kwargs)
            scores[test_idx] = model.predict_proba(self.X.iloc[test_idx])[:, 1]
        if np.isnan(scores).any():
            raise AssertionError("some rows never received an out-of-fold prediction")
        return scores

    def run(self, name: str, factory: Callable[[int], object],
            seeds: Iterable[int] = DEFAULT_SEEDS,
            sample_weight: np.ndarray | None = None,
            with_ci: bool = True, note: str = "") -> dict:
        """Score one variant over several seeds and record mean, spread and per-seed values."""
        seeds = list(seeds)
        per_seed, vectors = [], []
        for seed in seeds:
            score = self.oof(factory, seed, sample_weight)
            vectors.append(score)
            per_seed.append(evaluate(self.frame, score, with_ci=False))

        mean_vector = np.mean(vectors, axis=0)
        record = {
            "variant": name,
            "note": note,
            "n_features": len(self.feature_names),
            "seeds": seeds,
            "metrics_mean_vector": evaluate(self.frame, mean_vector, with_ci=with_ci),
            "per_seed": per_seed,
            "seed_spread": {},
        }
        for scope in ("ALL", *MISSIONS):
            for metric in ("roc_auc", "pr_auc", "recall_at_p990"):
                values = [
                    row[metric] for run in per_seed for row in run
                    if row["scope"] == scope and not np.isnan(row.get(metric, np.nan))
                ]
                if values:
                    record["seed_spread"][f"{scope}.{metric}"] = {
                        "mean": float(np.mean(values)),
                        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                        "min": float(np.min(values)), "max": float(np.max(values)),
                    }
        self.results.append(record)
        self._print(record)
        return record

    # -- reporting --------------------------------------------------------

    @staticmethod
    def _print(record: dict) -> None:
        pooled = next(r for r in record["metrics_mean_vector"] if r["scope"] == "ALL")
        line = (f"{record['variant']:34s} feat={record['n_features']:3d}  "
                f"AUC={pooled['roc_auc']:.4f}  PR={pooled['pr_auc']:.4f}  "
                f"R@P99={pooled['recall_at_p990']:.4f}")
        for row in record["metrics_mean_vector"]:
            if row["scope"] != "ALL":
                line += f"  {row['scope']}={row['recall_at_p990']:.4f}"
        print(line, flush=True)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "canonical_run": CANONICAL_RUN,
            "folds": "GroupKFold(5) on host_star_id",
            "n_rows": int(len(self.frame)),
            "features": self.feature_names,
            "results": self.results,
        }, indent=2, default=float))
        print(f"\nsaved {out}")
        return out

    def table(self) -> pd.DataFrame:
        """Flat pooled+per-mission table, for a quick eyeball or a markdown dump."""
        rows = []
        for record in self.results:
            for scope_row in record["metrics_mean_vector"]:
                rows.append({"variant": record["variant"], **scope_row})
        return pd.DataFrame(rows)


BASELINE_NAME = "canonical_lightgbm_meta_110"


def baseline(h: Harness, seeds: Iterable[int] = DEFAULT_SEEDS) -> dict:
    """The incumbent every experiment must beat, on the same folds and seeds."""
    return h.run(BASELINE_NAME, lgbm_factory(), seeds=seeds,
                 note="canonical meta config, 110 features, GroupKFold(5)")
