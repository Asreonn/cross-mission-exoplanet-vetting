#!/usr/bin/env python3.12
"""Cross-validated performance of the DEPLOYABLE model, broken down by mission.

Section 5.4 grades the deployable model's forward predictions on 98 TESS candidates
and then asks whether cross-validation was over-optimistic. That question can only be
answered against the deployable model's own TESS cross-validation number -- comparing
a deployable forward result against Catalog-A8's TESS CV value compares two different
models. No per-mission number existed for the deployable model, only the pooled 0.9915,
so this script computes it.

The model, the feature transforms and the splitter are the ones case 27 uses to score
open candidates, reproduced here on the training snapshot alone -- no network access.

    python3.12 case_studies/case_31_temporal_validation/scripts/run_deployable_cv_by_mission.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

CASE_STUDIES = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CASE_STUDIES))
sys.path.insert(0, str(CASE_STUDIES / "case_27_prospective_triage" / "scripts"))

from research_extension_utils import PHASE3, REPO_ROOT, ensure_results  # noqa: E402
from run_prospective_triage import ID_COLUMNS  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "pipeline_2" / "scripts"))
import feature_engineering as fe  # noqa: E402
from config import RANDOM_STATE  # noqa: E402

CASE_DIR = Path(__file__).resolve().parents[1]
OUT = ensure_results(CASE_DIR) / "deployable_cv_by_mission.csv"
BOOTSTRAP = 2000


def bootstrap_auc(y: np.ndarray, score: np.ndarray, hosts: np.ndarray) -> tuple[float, float]:
    """Host-blocked percentile interval: resample whole host stars, never single rows."""
    blocks = pd.Series(np.arange(len(y))).groupby(hosts).apply(list).to_numpy()
    rng = np.random.default_rng(RANDOM_STATE)
    draws = []
    for _ in range(BOOTSTRAP):
        picked = rng.integers(0, len(blocks), len(blocks))
        index = np.concatenate([blocks[i] for i in picked])
        if len(np.unique(y[index])) < 2:
            continue
        draws.append(roc_auc_score(y[index], score[index]))
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def main() -> int:
    training = pd.read_csv(PHASE3, low_memory=False)
    frame = fe.add_system_context_features(fe.add_engineered_features(training.copy()))
    features = [c for c in frame.columns if c not in ID_COLUMNS and frame[c].dtype != object]
    print(f"{len(frame):,} rows   {len(features)} features")

    matrix = frame[features].replace([np.inf, -np.inf], np.nan)
    matrix = matrix.fillna(matrix.median())
    y = frame["target"].astype(int).to_numpy()
    hosts = frame["host_star_id"].to_numpy()

    model = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.05, random_state=RANDOM_STATE
    )
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(model, matrix, y, cv=splitter, groups=hosts,
                            method="predict_proba", n_jobs=1)[:, 1]

    rows = []
    for scope in ["ALL", *sorted(frame["source_mission"].unique())]:
        mask = np.ones(len(frame), bool) if scope == "ALL" else (
            frame["source_mission"] == scope).to_numpy()
        low, high = bootstrap_auc(y[mask], oof[mask], hosts[mask])
        rows.append({"scope": scope, "n": int(mask.sum()), "n_positive": int(y[mask].sum()),
                     "roc_auc": float(roc_auc_score(y[mask], oof[mask])),
                     "ci_low": low, "ci_high": high})
        print(f"  {scope:7s} n={rows[-1]['n']:6,d}  ROC-AUC {rows[-1]['roc_auc']:.4f} "
              f"[{low:.4f}-{high:.4f}]", flush=True)

    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\n{OUT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
