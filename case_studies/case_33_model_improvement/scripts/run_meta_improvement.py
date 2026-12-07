#!/usr/bin/env python3.12
"""Can the canonical meta model be improved? Multi-seed, on the real dataset.

Case 11 tuned a meta model, but on a 9,809-row tuned-agent variant that scores
ROC-AUC 0.977 -- not the canonical 10,976-row pipeline that produces the paper's
0.9934. So the headline model has never actually been tuned under a multi-seed
protocol on the data it is reported on. This closes that gap.

Two metrics matter and they do not move together:

  ROC-AUC    the headline (0.9934). Aggregate ranking quality.
  R@P0.99    the operational number (0.8199). Depends on the extreme tail and is
             far noisier, so it needs the multi-seed treatment most.

As in the TCE study, a variant only counts as better if its mean beats the
incumbent by more than the seed-to-seed spread. Picking the best of seven on one
seed would report noise.

Run:
    python3.12 case_studies/case_33_model_improvement/scripts/run_meta_improvement.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

CASE_STUDIES = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CASE_STUDIES))

from research_extension_utils import REPO_ROOT, ensure_results  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "pipeline_2" / "scripts"))
from config import META_MODEL_CONFIGS, N_FOLDS, REPEAT_SEEDS  # noqa: E402

CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS = ensure_results(CASE_DIR)
FIGURE_DIR = REPO_ROOT / "paper_figures_english"
META_OOF = REPO_ROOT / "pipeline_2" / "results" / "meta_dataset_oof.csv"

IDENTITY = {"row_index", "host_star_id", "source_mission", "target"}
HEADLINE_AUC = 0.9934
HEADLINE_R99 = 0.8199


def recall_at_p99(y, scores) -> float:
    precision, recall, _ = precision_recall_curve(y, scores)
    eligible = precision >= 0.99
    return float(recall[eligible].max()) if eligible.any() else 0.0


def variants() -> dict:
    """Each entry maps a seed to a fresh estimator. Incumbent listed first."""

    def lgbm(**kwargs):
        def factory(seed):
            from lightgbm import LGBMClassifier

            return LGBMClassifier(random_state=seed, n_jobs=2, verbose=-1, **kwargs)

        return factory

    def histgb(**kwargs):
        def factory(seed):
            from sklearn.ensemble import HistGradientBoostingClassifier

            return HistGradientBoostingClassifier(random_state=seed, **kwargs)

        return factory

    incumbent = dict(META_MODEL_CONFIGS["lightgbm_meta"])
    deeper = {**incumbent, "num_leaves": 31, "max_depth": 8, "n_estimators": 1500}
    slower = {**incumbent, "learning_rate": 0.008, "n_estimators": 2500}
    stronger_reg = {
        **incumbent,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
        "min_child_samples": 30,
        "colsample_bytree": 0.6,
    }
    subsampled = {
        **incumbent,
        "subsample": 0.8,
        "subsample_freq": 1,
        "n_estimators": 1500,
    }

    return {
        "incumbent (config.py lightgbm_meta)": lgbm(**incumbent),
        "deeper trees": lgbm(**deeper),
        "slower + more rounds": lgbm(**slower),
        "stronger regularisation": lgbm(**stronger_reg),
        "row subsampling": lgbm(**subsampled),
        "histgb equivalent": histgb(
            max_iter=1000, learning_rate=0.03, max_leaf_nodes=31
        ),
    }


def score_variant(name, factory, x, y, groups, seeds) -> dict:
    aucs, r99s = [], []
    for seed in seeds:
        splitter = StratifiedGroupKFold(
            n_splits=N_FOLDS, shuffle=True, random_state=seed
        )
        scores = cross_val_predict(
            factory(seed),
            x,
            y,
            cv=splitter,
            groups=groups,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]
        aucs.append(roc_auc_score(y, scores))
        r99s.append(recall_at_p99(y, scores))
    return {
        "variant": name,
        "roc_auc_mean": round(float(np.mean(aucs)), 5),
        "roc_auc_std": round(float(np.std(aucs)), 5),
        "r99_mean": round(float(np.mean(r99s)), 4),
        "r99_std": round(float(np.std(r99s)), 4),
        "r99_per_seed": [round(v, 4) for v in r99s],
        "auc_per_seed": [round(v, 5) for v in aucs],
    }


def make_figure(table: pd.DataFrame, incumbent: dict) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(14.5, 5.6))

    for axis, mean_col, std_col, label, reference, ref_label in (
        (
            left,
            "roc_auc_mean",
            "roc_auc_std",
            "ROC-AUC",
            HEADLINE_AUC,
            "reported headline",
        ),
        (
            right,
            "r99_mean",
            "r99_std",
            "Recall @ Precision 0.99",
            HEADLINE_R99,
            "reported value",
        ),
    ):
        ordered = table.sort_values(mean_col)
        positions = np.arange(len(ordered))
        colors = [
            "#4a5568" if name == incumbent["variant"] else "#2b6cb0"
            for name in ordered["variant"]
        ]
        axis.barh(
            positions,
            ordered[mean_col],
            xerr=ordered[std_col],
            color=colors,
            error_kw={"ecolor": "#2d3748", "capsize": 3},
        )
        axis.axvline(reference, color="#c53030", linestyle="--", linewidth=1.4)
        for position, row in zip(positions, ordered.itertuples()):
            value = getattr(row, mean_col)
            spread = getattr(row, std_col)
            fmt = f"{value:.5f}" if mean_col.startswith("roc") else f"{value:.4f}"
            axis.text(
                value + spread + (0.0004 if mean_col.startswith("roc") else 0.006),
                position,
                fmt,
                va="center",
                fontsize=8.5,
            )
        axis.set_yticks(positions)
        axis.set_yticklabels(ordered["variant"], fontsize=8.5)
        axis.set_xlabel(
            f"{label} (mean of {len(table.iloc[0]['r99_per_seed'])} CV seeds, ±1 sd)"
        )
        axis.spines[["top", "right"]].set_visible(False)

    lo = min(table["roc_auc_mean"] - table["roc_auc_std"]) - 0.0006
    left.set_xlim(lo, max(table["roc_auc_mean"] + table["roc_auc_std"]) + 0.0016)
    left.set_title(
        f"(a) Headline metric — incumbent {incumbent['roc_auc_mean']:.5f} "
        f"± {incumbent['roc_auc_std']:.5f}",
        fontsize=10.5,
    )
    right.set_title(
        f"(b) Operating point — incumbent {incumbent['r99_mean']:.4f} "
        f"± {incumbent['r99_std']:.4f}",
        fontsize=10.5,
    )

    fig.suptitle(
        "Canonical meta model: multi-seed tuning search on the reported dataset",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    png = FIGURE_DIR / "fig33_meta_improvement.png"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "fig33_meta_improvement.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {png.relative_to(REPO_ROOT)}")
    return png


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()

    seeds = REPEAT_SEEDS[: args.seeds]
    frame = pd.read_csv(META_OOF)
    features = [c for c in frame.columns if c not in IDENTITY]
    x = frame[features].replace([np.inf, -np.inf], np.nan)
    y = frame["target"].to_numpy()
    groups = frame["host_star_id"].to_numpy()
    print(f"[1/3] {len(y):,} rows, {len(features)} meta features, seeds {seeds}")

    print("[2/3] Evaluating variants")
    rows = []
    for name, factory in variants().items():
        row = score_variant(name, factory, x, y, groups, seeds)
        rows.append(row)
        print(
            f"  {name:<38} AUC {row['roc_auc_mean']:.5f} +- {row['roc_auc_std']:.5f}"
            f" | R@P0.99 {row['r99_mean']:.4f} +- {row['r99_std']:.4f}"
        )

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "meta_variant_comparison.csv", index=False)
    incumbent = table[table["variant"].str.startswith("incumbent")].iloc[0].to_dict()

    auc_noise = float(max(incumbent["roc_auc_std"], table["roc_auc_std"].median()))
    r99_noise = float(max(incumbent["r99_std"], table["r99_std"].median()))
    table["auc_gain"] = (table["roc_auc_mean"] - incumbent["roc_auc_mean"]).round(5)
    table["r99_gain"] = (table["r99_mean"] - incumbent["r99_mean"]).round(4)
    table["beats_auc_noise"] = table["auc_gain"] > auc_noise
    table["beats_r99_noise"] = table["r99_gain"] > r99_noise

    others = table[table["variant"] != incumbent["variant"]]
    auc_winners = others[others["beats_auc_noise"]]["variant"].tolist()
    r99_winners = others[others["beats_r99_noise"]]["variant"].tolist()

    print("\n[3/3] Verdict")
    print(f"  seed noise: AUC ~{auc_noise:.5f} | R@P0.99 ~{r99_noise:.4f}")
    print(f"  beats AUC noise    : {auc_winners or 'none'}")
    print(f"  beats R@P0.99 noise: {r99_winners or 'none'}")

    if not args.no_figure:
        make_figure(table, incumbent)

    summary = {
        "n_seeds": len(seeds),
        "n_rows": int(len(y)),
        "n_features": len(features),
        "incumbent": {
            "roc_auc": incumbent["roc_auc_mean"],
            "roc_auc_std": incumbent["roc_auc_std"],
            "r99": incumbent["r99_mean"],
            "r99_std": incumbent["r99_std"],
        },
        "seed_noise": {"roc_auc": round(auc_noise, 5), "r99": round(r99_noise, 4)},
        "best_auc_variant": str(table.loc[table["roc_auc_mean"].idxmax(), "variant"]),
        "best_auc": float(table["roc_auc_mean"].max()),
        "best_r99_variant": str(table.loc[table["r99_mean"].idxmax(), "variant"]),
        "best_r99": float(table["r99_mean"].max()),
        "auc_winners": auc_winners,
        "r99_winners": r99_winners,
        "incumbent_should_be_replaced": bool(auc_winners or r99_winners),
    }
    (RESULTS / "meta_improvement_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print("\n" + json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
