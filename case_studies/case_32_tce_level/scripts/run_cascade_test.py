#!/usr/bin/env python3.12
"""Cascade design, measured -- no oracle assumption.

``run_cascade_analysis.py`` bounded the cascade by assuming perfect vetting on
the selected slice. That bound says what the architecture *could* reach, not what
it *does*. This script measures the real thing.

The cost split is genuine and lives inside the DR25 Data Validation products:

  cheap      24 scalar catalog columns -- period, depth, SNR, MES, bootstrap FAP,
             stellar parameters, chi-square statistics. Available for every TCE
             at no extra cost.
  expensive   6 pixel-derived columns -- difference-image centroid offsets
             (dikco/dicco with their errors) and the ghost diagnostics
             (cap/hap). These require difference imaging on the pixel data.

The cascade: rank every TCE with stage 1 (cheap only), then compute the
expensive diagnostics for the top k% and rescore those with stage 2 (cheap +
expensive). Everything is out-of-fold on both stages, so no row is scored by a
model that saw it.

The measured question: how much of the full-coverage performance survives when
the expensive stage runs on a fraction of the catalog?

Run:
    python3.12 case_studies/case_32_tce_level/scripts/run_cascade_test.py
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
from sklearn.model_selection import StratifiedGroupKFold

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

# Pixel-level Data Validation products: these are what difference imaging buys.
EXPENSIVE_RAW = [
    "tce_dikco_msky",
    "tce_dikco_msky_err",
    "tce_dicco_msky",
    "tce_dicco_msky_err",
    "tce_cap_stat",
    "tce_hap_stat",
]
IDENTITY = {
    "kepid",
    "tce_plnt_num",
    "av_training_set",
    "koi_tce_plnt_num",
    "koi_disposition",
    "kepoi_name",
    "label_class",
    "target",
}
COVERAGE_GRID = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.00]
EXOMINER_R99 = 0.936
N_BOOTSTRAP = 1000


def recall_at_p99(y, scores) -> float:
    precision, recall, _ = precision_recall_curve(y, scores)
    eligible = precision >= 0.99
    return float(recall[eligible].max()) if eligible.any() else 0.0


def build_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Derive features, keeping the cheap/expensive provenance explicit."""
    out = frame.copy()

    def numeric(column: str) -> pd.Series:
        return pd.to_numeric(out[column], errors="coerce")

    period, duration = numeric("tce_period"), numeric("tce_duration")
    depth, snr = numeric("tce_depth"), numeric("tce_model_snr")
    for name, series in (
        ("log_period", period),
        ("log_duration", duration),
        ("log_depth", depth),
        ("log_snr", snr),
        ("log_mes", numeric("tce_max_mult_ev")),
        ("log_prad", numeric("tce_prad")),
        ("log_insol", numeric("tce_insol")),
    ):
        out[name] = np.log1p(series.clip(lower=0))
    out["duty_cycle"] = (
        (duration / (period * 24.0)).replace([np.inf, -np.inf], np.nan).clip(0, 1)
    )
    out["snr_per_transit"] = snr / numeric("tce_num_transits").clip(lower=1)
    out["log_boot_fap"] = -np.log10(numeric("boot_fap").clip(lower=1e-30))
    out["chisq_ratio"] = (
        numeric("tce_chisq1") / numeric("tce_chisq2").clip(lower=1e-6)
    ).replace([np.inf, -np.inf], np.nan)

    # Derived from pixel data -- these belong to the expensive stage.
    expensive_derived = []
    for prefix in ("tce_dikco_msky", "tce_dicco_msky"):
        name = f"{prefix}_sig"
        out[name] = (
            (numeric(prefix) / numeric(f"{prefix}_err").replace(0, np.nan))
            .abs()
            .replace([np.inf, -np.inf], np.nan)
        )
        expensive_derived.append(name)

    expensive = [c for c in EXPENSIVE_RAW if c in out.columns] + expensive_derived
    cheap = [
        c
        for c in out.columns
        if c not in IDENTITY
        and c not in expensive
        and pd.api.types.is_numeric_dtype(out[c])
    ]
    return out, cheap, expensive


def two_stage_oof(
    x: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    cheap: list[str],
    expensive: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold scores for both stages, on the same folds."""
    stage1 = np.zeros(len(y))
    stage2 = np.zeros(len(y))
    splitter = StratifiedGroupKFold(
        n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    for fold, (train, test) in enumerate(splitter.split(x, y, groups)):
        cheap_model = HistGradientBoostingClassifier(
            max_iter=500, learning_rate=0.05, random_state=RANDOM_STATE
        ).fit(x.iloc[train][cheap], y[train])
        stage1[test] = cheap_model.predict_proba(x.iloc[test][cheap])[:, 1]

        full_model = HistGradientBoostingClassifier(
            max_iter=500, learning_rate=0.05, random_state=RANDOM_STATE
        ).fit(x.iloc[train][cheap + expensive], y[train])
        stage2[test] = full_model.predict_proba(x.iloc[test][cheap + expensive])[:, 1]
        print(f"  fold {fold + 1}/{N_FOLDS} done")
    return stage1, stage2


def evaluate_cascade(
    y: np.ndarray, stage1: np.ndarray, stage2: np.ndarray
) -> pd.DataFrame:
    """Rescore the top k% with the expensive stage; keep stage 1 elsewhere."""
    order = np.argsort(-stage1)
    full_r99 = recall_at_p99(y, stage2)
    cheap_r99 = recall_at_p99(y, stage1)
    rows = []
    for fraction in COVERAGE_GRID:
        k = int(round(fraction * len(y)))
        combined = stage1.copy()
        selected = order[:k]
        # Rescored rows must stay above the untouched ones in rank order, so the
        # cascade cannot lose recall purely from mixing two score scales.
        combined[selected] = 1.0 + stage2[selected]
        value = recall_at_p99(y, combined)
        rows.append(
            {
                "pixel_coverage": fraction,
                "n_pixel_fetches": k,
                "r99_cascade": round(value, 4),
                "r99_cheap_only": round(cheap_r99, 4),
                "r99_full_coverage": round(full_r99, 4),
                "pct_of_full_recovered": round(100 * value / full_r99, 1)
                if full_r99
                else 0.0,
                "pixel_saving_vs_full": round(len(y) / max(k, 1), 1),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_ci(y, scores, groups, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in unique}
    draws = []
    for _ in range(N_BOOTSTRAP):
        picked = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([index[g] for g in picked])
        if len(np.unique(y[idx])) < 2:
            continue
        draws.append(recall_at_p99(y[idx], scores[idx]))
    return round(float(np.percentile(draws, 2.5)), 4), round(
        float(np.percentile(draws, 97.5)), 4
    )


def make_figure(
    cascade: pd.DataFrame, knee: dict, cheap_auc: float, full_auc: float
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=size(14, 5.4))

    x = cascade["pixel_coverage"] * 100
    left.plot(
        x,
        cascade["r99_cascade"],
        marker="o",
        color="#2b6cb0",
        linewidth=2,
        label="Cascade (measured)",
    )
    left.axhline(
        cascade["r99_full_coverage"].iloc[0],
        color="#2f855a",
        linestyle="--",
        linewidth=1.5,
        label=f"Pixel data for all TCEs ({cascade['r99_full_coverage'].iloc[0]:.3f})",
    )
    left.axhline(
        cascade["r99_cheap_only"].iloc[0],
        color="#c53030",
        linestyle=":",
        linewidth=1.5,
        label=f"No pixel data at all ({cascade['r99_cheap_only'].iloc[0]:.3f})",
    )
    left.axhline(
        EXOMINER_R99,
        color="#dd6b20",
        linestyle="-.",
        linewidth=1.3,
        alpha=0.7,
        label=f"ExoMiner, full light curves ({EXOMINER_R99})",
    )
    left.scatter(
        [knee["pixel_coverage"] * 100],
        [knee["r99_cascade"]],
        s=140,
        facecolor="none",
        edgecolor="#2b6cb0",
        linewidth=2.2,
        zorder=5,
    )
    left.annotate(
        f"{knee['pct_of_full_recovered']:.0f}% of full performance\n"
        f"at {knee['pixel_coverage'] * 100:.0f}% pixel coverage\n"
        f"({knee['pixel_saving_vs_full']:.0f}x fewer difference images)",
        xy=(knee["pixel_coverage"] * 100, knee["r99_cascade"]),
        xytext=(knee["pixel_coverage"] * 100 + 12, knee["r99_cascade"] - 0.10),
        fontsize=pt(8.5),
        color="#2b6cb0",
        arrowprops={"arrowstyle": "->", "color": "#2b6cb0"},
    )
    left.set_xlabel("TCEs given pixel-level diagnostics (%)")
    left.set_ylabel("Recall @ Precision 0.99")
    left.set_ylim(0.36, 0.99)
    left.set_title("(a) Measured cascade — no oracle assumption", fontsize=pt(10.5))
    left.legend(frameon=False, fontsize=pt(7.8), loc="upper left", bbox_to_anchor=(0.28, 0.62))
    left.spines[["top", "right"]].set_visible(False)

    labels = [
        "Cheap features\nonly",
        "Cascade\n(10% pixel)",
        "Pixel data\nfor everything",
    ]
    ten = cascade[cascade["pixel_coverage"] == 0.10].iloc[0]
    values = [
        cascade["r99_cheap_only"].iloc[0],
        float(ten["r99_cascade"]),
        cascade["r99_full_coverage"].iloc[0],
    ]
    colors = ["#c53030", "#2b6cb0", "#2f855a"]
    bars = right.bar(range(3), values, color=colors, width=0.55)
    for bar, value in zip(bars, values):
        right.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.3f}",
            ha="center",
            fontsize=pt(10),
            fontweight="bold",
        )
    right.text(
        1,
        0.06,
        f"{int(ten['n_pixel_fetches']):,}\ndifference images",
        ha="center",
        fontsize=pt(8.5),
        color="white",
    )
    right.text(
        2,
        0.06,
        f"{len(cascade) and int(ten['n_pixel_fetches'] * 10):,}\ndifference images",
        ha="center",
        fontsize=pt(8.5),
        color="white",
    )
    right.set_xticks(range(3))
    right.set_xticklabels(labels, fontsize=pt(9))
    right.set_ylabel("Recall @ Precision 0.99")
    right.set_ylim(0, max(values) * 1.25)
    right.set_title(
        f"(b) Pixel diagnostics are the whole story\n"
        f"ROC-AUC barely moves: {cheap_auc:.4f} -> {full_auc:.4f}",
        fontsize=pt(10.5),
    )
    right.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "Cascade tested for real: cheap catalog ranking first, "
        "pixel-level diagnostics only for the top slice",
        fontsize=pt(12),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    png = FIGURE_DIR / "fig31_cascade_measured.png"
    fig.savefig(png, dpi=DPI, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "fig31_cascade_measured.pdf", bbox_inches="tight")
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
    # Redrawing must not go through training: a rerun would shift numbers that
    # the manuscript quotes and the tests pin, for the sake of a font size.
    if args.figures_only:
        summary_path = RESULTS / "cascade_measured_summary.json"
        cascade_path = RESULTS / "cascade_measured.csv"
        if not (summary_path.exists() and cascade_path.exists()):
            print("no saved results to redraw from -- run without --figures-only")
            return 1
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        # The summary stores the knee under shorter names than make_figure uses
        # at runtime, so rebuild the shape it expects rather than loosening the
        # figure code to accept either.
        knee, at_10 = saved["knee_95pct_of_full"], saved["cascade_at_10pct"]
        make_figure(
            pd.read_csv(cascade_path),
            {
                "pixel_coverage": knee["pixel_coverage"],
                "r99_cascade": knee["r99"],
                "pixel_saving_vs_full": knee["pixel_saving"],
                "pct_of_full_recovered": at_10["pct_of_full_recovered"],
            },
            saved["roc_auc_cheap_only"],
            saved["roc_auc_full_coverage"],
        )
        return 0


    frame = pd.read_csv(LABELED, low_memory=False)
    engineered, cheap, expensive = build_features(frame)
    print(
        f"[1/4] {len(frame):,} TCEs | {len(cheap)} cheap features | "
        f"{len(expensive)} pixel-derived features"
    )
    print(f"  expensive: {', '.join(expensive)}")

    x = engineered[cheap + expensive].replace([np.inf, -np.inf], np.nan)
    y = engineered["target"].to_numpy()
    groups = engineered["kepid"].to_numpy()

    print("[2/4] Out-of-fold scores for both stages")
    stage1, stage2 = two_stage_oof(x, y, groups, cheap, expensive)

    cheap_auc = float(roc_auc_score(y, stage1))
    full_auc = float(roc_auc_score(y, stage2))
    print(f"  ROC-AUC: cheap {cheap_auc:.4f} -> full {full_auc:.4f}")
    print(
        f"  R@P0.99: cheap {recall_at_p99(y, stage1):.4f} -> "
        f"full {recall_at_p99(y, stage2):.4f}"
    )

    print("[3/4] Cascade sweep")
    cascade = evaluate_cascade(y, stage1, stage2)
    cascade.to_csv(RESULTS / "cascade_measured.csv", index=False)
    print(cascade.to_string(index=False))

    # Cheapest coverage that recovers >=95% of full-coverage performance.
    qualifying = cascade[cascade["pct_of_full_recovered"] >= 95.0]
    knee = (qualifying.iloc[0] if not qualifying.empty else cascade.iloc[-1]).to_dict()

    ten = cascade[cascade["pixel_coverage"] == 0.10].iloc[0]
    order = np.argsort(-stage1)
    combined = stage1.copy()
    selected = order[: int(round(0.10 * len(y)))]
    combined[selected] = 1.0 + stage2[selected]
    ci = bootstrap_ci(y, combined, groups)

    print("[4/4] Figure")
    if not args.no_figure:
        make_figure(cascade, knee, cheap_auc, full_auc)

    summary = {
        "n_tces": int(len(y)),
        "n_cheap_features": len(cheap),
        "n_expensive_features": len(expensive),
        "expensive_features": expensive,
        "roc_auc_cheap_only": round(cheap_auc, 4),
        "roc_auc_full_coverage": round(full_auc, 4),
        "r99_cheap_only": round(recall_at_p99(y, stage1), 4),
        "r99_full_coverage": round(recall_at_p99(y, stage2), 4),
        "cascade_at_10pct": {
            "r99": float(ten["r99_cascade"]),
            "r99_ci": list(ci),
            "n_pixel_fetches": int(ten["n_pixel_fetches"]),
            "pct_of_full_recovered": float(ten["pct_of_full_recovered"]),
            "pixel_saving": float(ten["pixel_saving_vs_full"]),
        },
        "knee_95pct_of_full": {
            "pixel_coverage": float(knee["pixel_coverage"]),
            "r99": float(knee["r99_cascade"]),
            "pixel_saving": float(knee["pixel_saving_vs_full"]),
        },
        "is_measured_not_oracle": True,
    }
    (RESULTS / "cascade_measured_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print("\n" + json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
