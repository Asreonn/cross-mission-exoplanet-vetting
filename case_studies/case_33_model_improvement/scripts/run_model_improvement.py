#!/usr/bin/env python3.12
"""Can the TCE-level model be improved? Measured across seeds, not picked.

The KOI-level stack has already been tuned (cases 01, 03, 10, 11) and LightGBM
is the defensible pick there. The TCE-level model from case 32 has not: it was
built with library defaults, so it is the obvious place to look for headroom.

The trap this script is built to avoid: R@P0.99 depends on the extreme tail of
the score distribution and is therefore noisy. Running six variants and quoting
the best one would report selection noise as an improvement. So every variant is
evaluated over **five independent CV seeds**, and a variant only counts as better
if its mean beats the baseline by more than the seed-to-seed spread.

Run:
    python3.12 case_studies/case_33_model_improvement/scripts/run_model_improvement.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

CASE_STUDIES = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CASE_STUDIES))

from research_extension_utils import REPO_ROOT, ensure_results  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "pipeline_2" / "scripts"))
from config import N_FOLDS, REPEAT_SEEDS  # noqa: E402

CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS = ensure_results(CASE_DIR)
FIGURE_DIR = REPO_ROOT / "paper_figures_english"
LABELED = (
    REPO_ROOT
    / "case_studies"
    / "case_32_tce_level"
    / "results"
    / "raw"
    / "dr25_tce_labeled.csv"
)
EXOMINER_R99 = 0.936


def recall_at_p99(y, scores) -> float:
    precision, recall, _ = precision_recall_curve(y, scores)
    eligible = precision >= 0.99
    return float(recall[eligible].max()) if eligible.any() else 0.0


def build_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = frame.copy()

    def numeric(column: str) -> pd.Series:
        return pd.to_numeric(out[column], errors="coerce")

    period, duration = numeric("tce_period"), numeric("tce_duration")
    depth, snr = numeric("tce_depth"), numeric("tce_model_snr")
    ror = numeric("tce_ror")
    for name, series in (
        ("log_period", period),
        ("log_duration", duration),
        ("log_depth", depth),
        ("log_snr", snr),
        ("log_mes", numeric("tce_max_mult_ev")),
        ("log_prad", numeric("tce_prad")),
        ("log_insol", numeric("tce_insol")),
        ("log_eqt", numeric("tce_eqt")),
    ):
        out[name] = np.log1p(series.clip(lower=0))
    out["duty_cycle"] = (
        (duration / (period * 24.0)).replace([np.inf, -np.inf], np.nan).clip(0, 1)
    )
    out["snr_per_transit"] = snr / numeric("tce_num_transits").clip(lower=1)
    out["mes_snr_ratio"] = (numeric("tce_max_mult_ev") / snr.clip(lower=1e-6)).replace(
        [np.inf, -np.inf], np.nan
    )
    out["depth_ror_residual"] = (
        np.log1p(depth.clip(lower=0)) - np.log1p((1e6 * ror.pow(2)).clip(lower=0))
    ).abs()
    out["log_boot_fap"] = -np.log10(numeric("boot_fap").clip(lower=1e-30))
    out["chisq_ratio"] = (
        numeric("tce_chisq1") / numeric("tce_chisq2").clip(lower=1e-6)
    ).replace([np.inf, -np.inf], np.nan)
    for prefix in ("tce_dikco_msky", "tce_dicco_msky"):
        out[f"{prefix}_sig"] = (
            (numeric(prefix) / numeric(f"{prefix}_err").replace(0, np.nan))
            .abs()
            .replace([np.inf, -np.inf], np.nan)
        )

    exclude = {
        "kepid",
        "tce_plnt_num",
        "av_training_set",
        "koi_tce_plnt_num",
        "koi_disposition",
        "kepoi_name",
        "label_class",
        "target",
    }
    features = [
        c
        for c in out.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(out[c])
    ]
    return out, features


def score_variant(name: str, factory, x, y, groups, seeds) -> dict:
    """One variant, evaluated over several independent CV seeds."""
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
            n_jobs=2,
        )[:, 1]
        aucs.append(roc_auc_score(y, scores))
        r99s.append(recall_at_p99(y, scores))
    return {
        "variant": name,
        "roc_auc_mean": round(float(np.mean(aucs)), 5),
        "roc_auc_std": round(float(np.std(aucs)), 5),
        "r99_mean": round(float(np.mean(r99s)), 4),
        "r99_std": round(float(np.std(r99s)), 4),
        "r99_min": round(float(np.min(r99s)), 4),
        "r99_max": round(float(np.max(r99s)), 4),
        "r99_per_seed": [round(v, 4) for v in r99s],
    }


def variants() -> dict:
    """Each entry maps a seed to a fresh, unfitted estimator."""
    from sklearn.calibration import CalibratedClassifierCV

    def histgb(**kwargs):
        def factory(seed):
            return HistGradientBoostingClassifier(random_state=seed, **kwargs)

        return factory

    def lightgbm(**kwargs):
        def factory(seed):
            from lightgbm import LGBMClassifier

            return LGBMClassifier(random_state=seed, n_jobs=2, verbose=-1, **kwargs)

        return factory

    def calibrated_histgb(seed):
        # Isotonic calibration reshapes the score distribution; the question is
        # whether that helps the extreme-precision tail or only the mid-range.
        return CalibratedClassifierCV(
            HistGradientBoostingClassifier(
                max_iter=500, learning_rate=0.05, random_state=seed
            ),
            method="isotonic",
            cv=3,
        )

    return {
        "baseline (case 32 defaults)": histgb(max_iter=500, learning_rate=0.05),
        "more capacity": histgb(max_iter=1200, learning_rate=0.03, max_leaf_nodes=63),
        "regularised": histgb(
            max_iter=800,
            learning_rate=0.04,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            min_samples_leaf=40,
        ),
        "class-weighted": histgb(
            max_iter=500, learning_rate=0.05, class_weight="balanced"
        ),
        "lightgbm tuned": lightgbm(
            n_estimators=900,
            learning_rate=0.03,
            num_leaves=63,
            min_child_samples=30,
            subsample=0.9,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
        ),
        "lightgbm + scale_pos_weight": lightgbm(
            n_estimators=900,
            learning_rate=0.03,
            num_leaves=63,
            min_child_samples=30,
            scale_pos_weight=10.0,
            reg_lambda=1.0,
        ),
        "isotonic calibrated": calibrated_histgb,
    }


def make_figure(table: pd.DataFrame, baseline: dict) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(14.5, 5.6))
    ordered = table.sort_values("r99_mean")
    positions = np.arange(len(ordered))
    colors = [
        "#4a5568" if name == baseline["variant"] else "#2b6cb0"
        for name in ordered["variant"]
    ]

    left.barh(
        positions,
        ordered["r99_mean"],
        xerr=ordered["r99_std"],
        color=colors,
        error_kw={"ecolor": "#2d3748", "capsize": 3},
    )
    left.axvline(baseline["r99_mean"], color="#c53030", linestyle="--", linewidth=1.4)
    for position, row in zip(positions, ordered.itertuples()):
        left.text(
            row.r99_mean + row.r99_std + 0.008,
            position,
            f"{row.r99_mean:.4f}",
            va="center",
            fontsize=8.5,
        )
    left.set_yticks(positions)
    left.set_yticklabels(ordered["variant"], fontsize=8.5)
    left.set_xlabel("Recall @ Precision 0.99 (mean of 5 CV seeds, ±1 sd)")
    left.set_title(
        "(a) Variant means against baseline\n"
        f"baseline {baseline['r99_mean']:.4f} ± {baseline['r99_std']:.4f}",
        fontsize=10.5,
    )
    left.spines[["top", "right"]].set_visible(False)

    # Per-seed spread makes the noise argument visually checkable.
    for offset, row in enumerate(table.itertuples()):
        right.scatter(
            row.r99_per_seed,
            [offset] * len(row.r99_per_seed),
            color="#2b6cb0",
            alpha=0.75,
            s=42,
        )
        right.scatter(
            [row.r99_mean], [offset], color="#c53030", marker="|", s=320, linewidth=2
        )
    right.set_yticks(range(len(table)))
    right.set_yticklabels(table["variant"], fontsize=8.5)
    right.set_xlabel("Recall @ Precision 0.99, individual seeds")
    right.set_title(
        "(b) Per-seed spread vs between-variant differences",
        fontsize=10.5,
    )
    right.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "TCE-level model: does tuning move the high-precision operating point?",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    png = FIGURE_DIR / "fig32_model_improvement.png"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "fig32_model_improvement.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {png.relative_to(REPO_ROOT)}")
    return png


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()

    seeds = REPEAT_SEEDS[: args.seeds]
    frame = pd.read_csv(LABELED, low_memory=False)
    engineered, features = build_features(frame)
    x = engineered[features].replace([np.inf, -np.inf], np.nan)
    y = engineered["target"].to_numpy()
    groups = engineered["kepid"].to_numpy()
    print(f"[1/3] {len(y):,} TCEs, {len(features)} features, seeds {seeds}")

    print("[2/3] Evaluating variants")
    rows = []
    for name, factory in variants().items():
        row = score_variant(name, factory, x, y, groups, seeds)
        rows.append(row)
        print(
            f"  {name:<32} R@P0.99 {row['r99_mean']:.4f} +- {row['r99_std']:.4f} "
            f"(min {row['r99_min']:.4f}, max {row['r99_max']:.4f}) "
            f"| AUC {row['roc_auc_mean']:.5f}"
        )

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "variant_comparison.csv", index=False)
    baseline = table[table["variant"].str.startswith("baseline")].iloc[0].to_dict()

    # A variant is only "better" if the gain exceeds the pooled seed noise.
    noise = float(max(baseline["r99_std"], table["r99_std"].median()))
    table["gain_over_baseline"] = (table["r99_mean"] - baseline["r99_mean"]).round(4)
    table["beats_noise"] = table["gain_over_baseline"] > noise
    winners = table[table["beats_noise"] & (table["variant"] != baseline["variant"])]

    print("\n[3/3] Verdict")
    print(f"  seed noise (sd) ~ {noise:.4f}")
    if winners.empty:
        print("  no variant improves R@P0.99 beyond seed noise")
    else:
        for row in winners.itertuples():
            print(f"  {row.variant}: +{row.gain_over_baseline:.4f}")

    if not args.no_figure:
        make_figure(table, baseline)

    best_auc = table.loc[table["roc_auc_mean"].idxmax()]
    summary = {
        "n_seeds": len(seeds),
        "baseline_r99": baseline["r99_mean"],
        "baseline_r99_std": baseline["r99_std"],
        "seed_noise_sd": round(noise, 4),
        "best_r99_variant": table.loc[table["r99_mean"].idxmax(), "variant"],
        "best_r99_mean": float(table["r99_mean"].max()),
        "best_auc_variant": str(best_auc["variant"]),
        "best_auc_mean": float(best_auc["roc_auc_mean"]),
        "any_variant_beats_noise": bool(not winners.empty),
        "winners": winners["variant"].tolist(),
        "still_below_exominer": bool(table["r99_mean"].max() < EXOMINER_R99),
    }
    (RESULTS / "improvement_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print("\n" + json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
