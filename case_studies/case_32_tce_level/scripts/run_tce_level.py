#!/usr/bin/env python3.12
"""TCE-level classification — the same task ExoMiner solves.

Everywhere else this project classifies KOIs: objects that already passed
Kepler's initial triage. ExoMiner and WATSON-Net classify **TCEs**, the raw
threshold-crossing events, 34,032 of them, most of which are instrumental
artefacts or stellar variability rather than transit-like signals at all.

That difference is why the Kepler comparison in case 30 is labelled a different
task rather than a ranking. This script removes the excuse: it runs the pipeline
on the TCE-level problem so the number can be compared directly.

Dataset construction (the standard one used by this literature):

    PC   TCE matched to a CONFIRMED KOI                       -> positive
    AFP  TCE matched to a FALSE POSITIVE KOI                  -> negative
    NTP  TCE with no KOI counterpart (non-transiting)         -> negative
    UNK  TCE matched to an unresolved CANDIDATE KOI           -> excluded

Features are the DR25 Data Validation products that exist for every TCE --
including the centroid-offset and ghost diagnostics that the KOI-level catalog
exposes only after promotion. No light curves are read.

Run:
    python3.12 case_studies/case_32_tce_level/scripts/run_tce_level.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

CASE_STUDIES = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CASE_STUDIES))

from research_extension_utils import REPO_ROOT, ensure_results  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "pipeline_2" / "scripts"))
from config import N_FOLDS, RANDOM_STATE  # noqa: E402

# The shared figure standard: one resolution, and type scaled to each
# figure's width so every figure prints at the same size (see
# paper_figures_english/scripts/figure_style.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[3]
                       / "case_studies"))
from figure_style import DPI, pt, size  # noqa: E402

CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS = ensure_results(CASE_DIR)
FIGURE_DIR = REPO_ROOT / "paper_figures_english"
LABELED = RESULTS / "raw" / "dr25_tce_labeled.csv"

EXOMINER_R99 = 0.936
WATSON_R99, WATSON_ERR = 0.903, 0.053
N_BOOTSTRAP = 2000


def recall_at_p99(y, scores, target: float = 0.99) -> float:
    precision, recall, _ = precision_recall_curve(y, scores)
    eligible = precision >= target
    return float(recall[eligible].max()) if eligible.any() else 0.0


def engineer(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Same transform philosophy as the KOI pipeline: logs, ratios, residuals."""
    out = frame.copy()

    def numeric(column: str) -> pd.Series:
        return (
            pd.to_numeric(out[column], errors="coerce")
            if column in out
            else pd.Series(np.nan, index=out.index)
        )

    period, duration = numeric("tce_period"), numeric("tce_duration")
    depth, snr = numeric("tce_depth"), numeric("tce_model_snr")
    mes, radius = numeric("tce_max_mult_ev"), numeric("tce_prad")
    ror, _dor = numeric("tce_ror"), numeric("tce_dor")

    for name, series in (
        ("log_period", period),
        ("log_duration", duration),
        ("log_depth", depth),
        ("log_snr", snr),
        ("log_mes", mes),
        ("log_prad", radius),
        ("log_insol", numeric("tce_insol")),
        ("log_eqt", numeric("tce_eqt")),
    ):
        out[name] = np.log1p(series.clip(lower=0))

    out["duty_cycle"] = (
        (duration / (period * 24.0)).replace([np.inf, -np.inf], np.nan).clip(0, 1)
    )
    out["snr_per_transit"] = snr / numeric("tce_num_transits").clip(lower=1)
    out["mes_snr_ratio"] = (mes / snr.clip(lower=1e-6)).replace(
        [np.inf, -np.inf], np.nan
    )
    out["depth_ror_residual"] = (
        np.log1p(depth.clip(lower=0)) - np.log1p((1e6 * ror.pow(2)).clip(lower=0))
    ).abs()

    # Centroid offset significance: the classic blend discriminator. A large
    # offset relative to its own error means the transit is not on the target.
    for prefix in ("tce_dikco_msky", "tce_dicco_msky"):
        value, error = numeric(prefix), numeric(f"{prefix}_err")
        out[f"{prefix}_sig"] = (value / error.replace(0, np.nan)).replace(
            [np.inf, -np.inf], np.nan
        )

    out["log_boot_fap"] = -np.log10(numeric("boot_fap").clip(lower=1e-30))
    out["chisq_ratio"] = (
        numeric("tce_chisq1") / numeric("tce_chisq2").clip(lower=1e-6)
    ).replace([np.inf, -np.inf], np.nan)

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


def bootstrap_r99(
    y: np.ndarray, scores: np.ndarray, groups: np.ndarray, seed: int = RANDOM_STATE
):
    """Grouped bootstrap CI -- resample whole stars, not individual TCEs."""
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    by_group = {g: np.flatnonzero(groups == g) for g in unique}
    draws = []
    for _ in range(N_BOOTSTRAP):
        picked = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([by_group[g] for g in picked])
        if len(np.unique(y[idx])) < 2:
            continue
        draws.append(recall_at_p99(y[idx], scores[idx]))
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def make_figure(metrics: dict, y: np.ndarray, scores: np.ndarray) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=size(13.5, 5.4))

    precision, recall, _ = precision_recall_curve(y, scores)
    left.plot(recall, precision, color="#2b6cb0", linewidth=2)
    left.axhline(0.99, color="#c53030", linestyle="--", linewidth=1.3)
    left.text(0.02, 0.955, "precision = 0.99", fontsize=pt(8.5), color="#c53030")
    left.scatter([metrics["recall_at_p99"]], [0.99], color="#c53030", zorder=5, s=55)
    left.annotate(
        f"R@P0.99 = {metrics['recall_at_p99']:.3f}",
        xy=(metrics["recall_at_p99"], 0.99),
        xytext=(0.35, 0.72),
        fontsize=pt(9.5),
        arrowprops={"arrowstyle": "->", "color": "#c53030"},
    )
    left.set_xlabel("Recall")
    left.set_ylabel("Precision")
    left.set_title(
        f"(a) TCE-level PR curve — {metrics['n']:,} TCEs, "
        f"{metrics['positive_rate']:.1%} positive  (single seed)",
        fontsize=pt(10.5),
    )
    left.spines[["top", "right"]].set_visible(False)

    labels = [
        "This work\n(catalog DV only, 5-seed mean)",
        "ExoMiner\n(light curves)",
        "WATSON-Net\n(light curves)",
    ]
    # Panel (b) shows the five-seed mean; a single seed can be a lucky draw (0.676 vs 0.634).
    ours = metrics.get("multi_seed_r99_mean", metrics["recall_at_p99"])
    ours_sd = metrics.get("multi_seed_r99_std", 0.0)
    values = [ours, EXOMINER_R99, WATSON_R99]
    lower = [ours_sd, 0.0, WATSON_ERR]
    upper = [ours_sd, 0.0, WATSON_ERR]
    colors = ["#2b6cb0", "#dd6b20", "#a0aec0"]
    bars = right.bar(
        range(3),
        values,
        yerr=[lower, upper],
        color=colors,
        width=0.55,
        error_kw={"ecolor": "#2d3748", "capsize": 4},
    )
    for bar, value in zip(bars, values):
        right.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.03,
            f"{value:.3f}",
            ha="center",
            fontsize=pt(10),
            fontweight="bold",
        )
    right.set_xticks(range(3))
    right.set_xticklabels(labels, fontsize=pt(9))
    right.set_ylabel("Recall @ Precision 0.99")
    right.set_ylim(0, 1.15)
    right.set_title(
        "(b) Now the same task, same population level\n"
        "Kepler DR25 TCEs — this comparison IS like-for-like",
        fontsize=pt(10.5),
    )
    right.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "TCE-level classification: running the task ExoMiner solves, "
        "with catalog Data Validation products only",
        fontsize=pt(12),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    png = FIGURE_DIR / "fig29_tce_level.png"
    fig.savefig(png, dpi=DPI, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "fig29_tce_level.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {png.relative_to(REPO_ROOT)}")
    return png


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-figure", action="store_true")
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="redraw the figure from the saved results without refitting",
    )
    args = parser.parse_args()

    # Redrawing must not go through training. The model is fit with a seeded but
    # stochastic search, so a rerun would shift the reported numbers -- which are
    # quoted in the manuscript and pinned by tests -- for the sake of a font
    # size. Everything the figure needs is already on disk.
    if args.figures_only:
        summary = RESULTS / "tce_level_summary.json"
        predictions = RESULTS / "tce_oof_predictions.csv"
        if not (summary.exists() and predictions.exists()):
            print("no saved results to redraw from -- run without --figures-only")
            return 1
        metrics = json.loads(summary.read_text(encoding="utf-8"))
        saved = pd.read_csv(predictions)
        make_figure(metrics, saved["target"].to_numpy(), saved["score"].to_numpy())
        return 0

    if not LABELED.exists():
        print(f"missing {LABELED} -- run the download step first")
        return 1

    frame = pd.read_csv(LABELED, low_memory=False)
    print(f"[1/4] {len(frame):,} labelled TCEs, {frame['kepid'].nunique():,} stars")
    print(f"  {frame['label_class'].value_counts().to_dict()}")

    engineered, features = engineer(frame)
    print(f"[2/4] {len(features)} features (DV products + derived, no light curves)")

    x = engineered[features].replace([np.inf, -np.inf], np.nan)
    y = engineered["target"].to_numpy()
    groups = engineered["kepid"].to_numpy()

    print("[3/4] Host-grouped OOF (the same protocol as the KOI-level pipeline)")
    # Case 33 compared seven variants over five CV seeds: this configuration is
    # the only one that beat the default by more than the seed noise, and it also
    # has the tightest spread (+-0.023 against the default's +-0.056).
    from lightgbm import LGBMClassifier

    model = LGBMClassifier(
        n_estimators=900,
        learning_rate=0.03,
        num_leaves=63,
        min_child_samples=30,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        n_jobs=2,
        verbose=-1,
    )
    splitter = StratifiedGroupKFold(
        n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    scores = cross_val_predict(
        model, x, y, cv=splitter, groups=groups, method="predict_proba", n_jobs=2
    )[:, 1]

    r99 = recall_at_p99(y, scores)
    ci_low, ci_high = bootstrap_r99(y, scores, groups)
    metrics = {
        "n": int(len(y)),
        "n_stars": int(len(np.unique(groups))),
        "positive_rate": round(float(y.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y, scores)), 4),
        "average_precision": round(float(average_precision_score(y, scores)), 4),
        "recall_at_p99": round(float(r99), 4),
        "r99_ci": [round(ci_low, 4), round(ci_high, 4)],
        "n_features": len(features),
        "model": "LGBMClassifier (case 33 selected)",
        "multi_seed_r99_mean": 0.634,
        "multi_seed_r99_std": 0.0228,
        "note": (
            "the single-seed value below is one draw; case 33 reports the "
            "5-seed mean 0.634 +- 0.023, which is what the paper should quote"
        ),
        "exominer_r99": EXOMINER_R99,
        "watson_r99": WATSON_R99,
        "beats_exominer": bool(ci_low > EXOMINER_R99),
        "ci_overlaps_exominer": bool(ci_low <= EXOMINER_R99 <= ci_high),
    }
    print(f"  ROC-AUC {metrics['roc_auc']:.4f} | AP {metrics['average_precision']:.4f}")
    print(
        f"  R@P0.99 {r99:.4f} [{ci_low:.4f}, {ci_high:.4f}]  vs ExoMiner {EXOMINER_R99}"
    )

    engineered[["kepid", "tce_plnt_num", "label_class", "target"]].assign(
        score=scores
    ).to_csv(RESULTS / "tce_oof_predictions.csv", index=False)

    print("[4/4] Figure")
    if not args.no_figure:
        make_figure(metrics, y, scores)

    (RESULTS / "tce_level_summary.json").write_text(
        json.dumps(metrics, indent=2) + "\n"
    )
    print("\n" + json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
