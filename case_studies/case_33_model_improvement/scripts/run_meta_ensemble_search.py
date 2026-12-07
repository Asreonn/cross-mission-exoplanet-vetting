#!/usr/bin/env python3.12
"""Is there headroom beyond the single best config? Ensembles and harder settings.

Part 2 of case 33 found three configurations that each beat the incumbent meta
model. The obvious follow-up: do they beat *each other* when combined, and does
pushing the search further find anything more?

Same discipline as before -- 5 CV seeds, and a variant only counts if it clears
the seed-to-seed spread.

Run:
    python3.12 case_studies/case_33_model_improvement/scripts/run_meta_ensemble_search.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

CASE_STUDIES = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CASE_STUDIES))
from research_extension_utils import REPO_ROOT, ensure_results  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "pipeline_2" / "scripts"))
from config import META_MODEL_CONFIGS, N_FOLDS, REPEAT_SEEDS  # noqa: E402

CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS = ensure_results(CASE_DIR)
META_OOF = REPO_ROOT / "pipeline_2" / "results" / "meta_dataset_oof.csv"
IDENTITY = {"row_index", "host_star_id", "source_mission", "target"}

BASE = dict(META_MODEL_CONFIGS["lightgbm_meta"])
SUBSAMPLED = {**BASE, "subsample": 0.8, "subsample_freq": 1, "n_estimators": 1500}
DEEPER = {**BASE, "num_leaves": 31, "max_depth": 8, "n_estimators": 1500}


def recall_at_p99(y, scores) -> float:
    precision, recall, _ = precision_recall_curve(y, scores)
    eligible = precision >= 0.99
    return float(recall[eligible].max()) if eligible.any() else 0.0


def oof_scores(estimator, x, y, groups, seed) -> np.ndarray:
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    return cross_val_predict(
        estimator, x, y, cv=splitter, groups=groups, method="predict_proba", n_jobs=1
    )[:, 1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    seeds = REPEAT_SEEDS[: args.seeds]

    frame = pd.read_csv(META_OOF)
    features = [c for c in frame.columns if c not in IDENTITY]
    x = frame[features].replace([np.inf, -np.inf], np.nan)
    y = frame["target"].to_numpy()
    groups = frame["host_star_id"].to_numpy()
    print(f"[1/2] {len(y):,} rows, {len(features)} features, seeds {seeds}")

    from lightgbm import LGBMClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier

    results = {
        name: {"auc": [], "r99": []}
        for name in (
            "row subsampling (part-2 best)",
            "aggressive subsampling",
            "mean of 3 winners",
            "rank-mean of 3 winners",
            "logit-mean of 3 winners",
        )
    }

    for seed in seeds:
        sub = oof_scores(
            LGBMClassifier(random_state=seed, n_jobs=2, verbose=-1, **SUBSAMPLED),
            x,
            y,
            groups,
            seed,
        )
        deep = oof_scores(
            LGBMClassifier(random_state=seed, n_jobs=2, verbose=-1, **DEEPER),
            x,
            y,
            groups,
            seed,
        )
        hist = oof_scores(
            HistGradientBoostingClassifier(
                max_iter=1000, learning_rate=0.03, max_leaf_nodes=31, random_state=seed
            ),
            x,
            y,
            groups,
            seed,
        )
        aggressive = oof_scores(
            LGBMClassifier(
                random_state=seed,
                n_jobs=2,
                verbose=-1,
                **{
                    **BASE,
                    "subsample": 0.6,
                    "subsample_freq": 1,
                    "colsample_bytree": 0.6,
                    "n_estimators": 2000,
                },
            ),
            x,
            y,
            groups,
            seed,
        )

        eps = 1e-9

        def logit(p):
            clipped = np.clip(p, eps, 1 - eps)
            return np.log(clipped / (1 - clipped))

        candidates = {
            "row subsampling (part-2 best)": sub,
            "aggressive subsampling": aggressive,
            "mean of 3 winners": (sub + deep + hist) / 3.0,
            "rank-mean of 3 winners": (rankdata(sub) + rankdata(deep) + rankdata(hist))
            / (3.0 * len(y)),
            "logit-mean of 3 winners": (logit(sub) + logit(deep) + logit(hist)) / 3.0,
        }
        for name, scores in candidates.items():
            results[name]["auc"].append(roc_auc_score(y, scores))
            results[name]["r99"].append(recall_at_p99(y, scores))
        print(f"  seed {seed} done")

    rows = []
    for name, values in results.items():
        rows.append(
            {
                "variant": name,
                "roc_auc_mean": round(float(np.mean(values["auc"])), 5),
                "roc_auc_std": round(float(np.std(values["auc"])), 5),
                "r99_mean": round(float(np.mean(values["r99"])), 4),
                "r99_std": round(float(np.std(values["r99"])), 4),
            }
        )
    table = pd.DataFrame(rows).sort_values("r99_mean", ascending=False)
    table.to_csv(RESULTS / "meta_ensemble_search.csv", index=False)
    print("\n[2/2] Results")
    print(table.to_string(index=False))

    best_single = table[table["variant"].str.startswith("row subsampling")].iloc[0]
    others = table[~table["variant"].str.startswith("row subsampling")]
    noise = float(table["r99_std"].median())
    improved = others[others["r99_mean"] > best_single["r99_mean"] + noise]

    summary = {
        "n_seeds": len(seeds),
        "single_best_r99": float(best_single["r99_mean"]),
        "single_best_auc": float(best_single["roc_auc_mean"]),
        "top_r99_variant": str(table.iloc[0]["variant"]),
        "top_r99": float(table.iloc[0]["r99_mean"]),
        "seed_noise_r99": round(noise, 4),
        "ensembling_helps": bool(not improved.empty),
        "variants_beating_single_best": improved["variant"].tolist(),
    }
    (RESULTS / "meta_ensemble_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print("\n" + json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
