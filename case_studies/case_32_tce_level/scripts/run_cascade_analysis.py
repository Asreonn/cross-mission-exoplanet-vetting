#!/usr/bin/env python3.12
"""Why the catalog-only ceiling exists, and what a cascade could buy.

Case 32 established that catalog-only TCE classification reaches R@P0.99 = 0.628
against ExoMiner's 0.936. This script asks the two follow-up questions that turn
a deficit into a design.

**1. What actually blocks us?** Not weak signals. The planets we miss at P=0.99
have *higher* median SNR than the ones we catch. The ceiling is set by a small
number of false positives that look exactly like planets in Data Validation
space -- on-target centroids, strong signal, planet-sized radius. Catalog columns
do not contain what separates them; light-curve morphology does.

**2. Where do those cases live in our ranking?** If they concentrate near the
top, a cascade becomes viable: rank everything with catalog features (cheap, full
coverage), then spend light-curve I/O only on the top slice.

The cascade numbers here are an **oracle upper bound**. They assume light-curve
vetting on the selected slice is perfect, which no real vetter is. They bound
what the architecture could achieve; they are not an achieved result and must
never be quoted as one.

Run:
    python3.12 case_studies/case_32_tce_level/scripts/run_cascade_analysis.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

CASE_STUDIES = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CASE_STUDIES))

from research_extension_utils import REPO_ROOT, ensure_results  # noqa: E402

# The shared figure standard: one resolution, and type scaled to each
# figure's width so every figure prints at the same size (see
# paper_figures_english/scripts/figure_style.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[3]
                       / "case_studies"))
from figure_style import DPI, pt, size  # noqa: E402

CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS = ensure_results(CASE_DIR)
FIGURE_DIR = REPO_ROOT / "paper_figures_english"

PREDICTIONS = RESULTS / "tce_oof_predictions.csv"
LABELED = RESULTS / "raw" / "dr25_tce_labeled.csv"
EXOMINER_R99 = 0.936
COVERAGE_GRID = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20]


def recall_at_p99(y, scores) -> float:
    precision, recall, _ = precision_recall_curve(y, scores)
    eligible = precision >= 0.99
    return float(recall[eligible].max()) if eligible.any() else 0.0


def threshold_at_p99(y, scores) -> float:
    precision, _, thresholds = precision_recall_curve(y, scores)
    eligible = precision[:-1] >= 0.99
    return float(thresholds[eligible].min()) if eligible.any() else 1.0


def blocker_profile(frame: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """The false positives sitting above the P=0.99 threshold set the ceiling."""
    blockers = frame[(frame["target"] == 0) & (frame["score"] >= threshold)]
    others = frame[frame["target"] == 0]
    rows = []
    for column, label in (
        ("tce_model_snr", "model SNR"),
        ("tce_prad", "planet radius (Re)"),
        ("tce_period", "period (days)"),
        ("tce_dikco_msky_sig", "|centroid offset| / err"),
        ("tce_cap_stat", "ghost CAP statistic"),
        ("tce_bin_oedp_stat", "odd-even depth statistic"),
    ):
        if column not in frame.columns:
            continue
        rows.append(
            {
                "feature": label,
                "blockers_median": round(float(blockers[column].median()), 3),
                "other_negatives_median": round(float(others[column].median()), 3),
            }
        )
    return pd.DataFrame(rows)


def cascade_ceiling(y: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    """Oracle bound: perfect light-curve vetting applied to the top slice only."""
    order = np.argsort(-scores)
    baseline = recall_at_p99(y, scores)
    rows = []
    for fraction in COVERAGE_GRID:
        k = int(round(fraction * len(y)))
        adjusted = scores.copy()
        top = order[:k]
        adjusted[top[y[top] == 0]] = 0.0  # perfect rejection within the slice
        value = recall_at_p99(y, adjusted)
        rows.append(
            {
                "light_curve_coverage": fraction,
                "n_objects_fetched": k,
                "r99_oracle_ceiling": round(value, 4),
                "gain_over_catalog_only": round(value - baseline, 4),
                "lc_download_reduction_vs_full": round(len(y) / max(k, 1), 1),
            }
        )
    return pd.DataFrame(rows)


def make_figure(
    profile: pd.DataFrame, cascade: pd.DataFrame, baseline: float, n_blockers: int
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=size(14, 5.4))

    # (a) blockers look like planets on every catalog diagnostic
    positions = np.arange(len(profile))
    width = 0.38
    left.barh(
        positions - width / 2,
        profile["blockers_median"],
        width,
        color="#c53030",
        label=f"Blocking false positives (n={n_blockers})",
    )
    left.barh(
        positions + width / 2,
        profile["other_negatives_median"],
        width,
        color="#a0aec0",
        label="All other negatives",
    )
    left.set_yticks(positions)
    left.set_yticklabels(profile["feature"], fontsize=pt(9))
    left.invert_yaxis()
    left.set_xscale("symlog", linthresh=0.1)
    left.set_xlabel("Median value (symlog)")
    left.set_title(
        f"(a) The {n_blockers} false positives that set the ceiling\n"
        "on-target centroids, strong signal, planet-sized",
        fontsize=pt(10.5),
    )
    left.legend(frameon=False, fontsize=pt(8.5), loc="lower right")
    left.spines[["top", "right"]].set_visible(False)

    # (b) cascade oracle ceiling vs light-curve coverage
    x = cascade["light_curve_coverage"] * 100
    right.plot(
        x,
        cascade["r99_oracle_ceiling"],
        marker="o",
        color="#2b6cb0",
        linewidth=2,
        label="Cascade ceiling (ORACLE — perfect vetting)",
    )
    right.axhline(
        baseline,
        color="#718096",
        linestyle=":",
        linewidth=1.6,
        label=f"Catalog only, achieved ({baseline:.3f})",
    )
    right.axhline(
        EXOMINER_R99,
        color="#dd6b20",
        linestyle="--",
        linewidth=1.6,
        label=f"ExoMiner ({EXOMINER_R99}), 100% light-curve coverage",
    )
    for xi, yi, n in zip(
        x, cascade["r99_oracle_ceiling"], cascade["n_objects_fetched"]
    ):
        if xi in (5.0, 10.0):
            right.annotate(
                f"{yi:.3f}\n({n:,} objects)",
                xy=(xi, yi),
                xytext=(xi - 3.2, yi - 0.12),
                fontsize=pt(8.5),
                color="#2b6cb0",
            )
    right.set_xlabel("Share of TCEs sent for light-curve vetting (%)")
    right.set_ylabel("Recall @ Precision 0.99")
    right.set_ylim(0.55, 1.06)
    right.set_title(
        "(b) A cascade would need light curves for ~10% of TCEs\n"
        "UPPER BOUND: assumes perfect vetting on the slice",
        fontsize=pt(10.5),
    )
    right.legend(frameon=False, fontsize=pt(8), loc="lower right")
    right.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "Why catalog-only plateaus at P=0.99, and the cascade the ranking makes possible",
        fontsize=pt(12),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    png = FIGURE_DIR / "fig30_cascade_analysis.png"
    fig.savefig(png, dpi=DPI, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "fig30_cascade_analysis.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {png.relative_to(REPO_ROOT)}")
    return png


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()

    if not PREDICTIONS.exists():
        print("run run_tce_level.py first")
        return 1

    predictions = pd.read_csv(PREDICTIONS)
    raw = pd.read_csv(LABELED, low_memory=False)
    frame = predictions.merge(
        raw, on=["kepid", "tce_plnt_num", "label_class", "target"], how="left"
    )
    for prefix in ("tce_dikco_msky", "tce_dicco_msky"):
        if prefix in frame and f"{prefix}_err" in frame:
            frame[f"{prefix}_sig"] = (
                frame[prefix] / frame[f"{prefix}_err"].replace(0, np.nan)
            ).abs()

    y = frame["target"].to_numpy()
    scores = frame["score"].to_numpy()
    baseline = recall_at_p99(y, scores)
    threshold = threshold_at_p99(y, scores)

    print(f"[1/3] Catalog-only R@P0.99 = {baseline:.4f} at threshold {threshold:.4f}")

    missed = frame[(frame["target"] == 1) & (frame["score"] < threshold)]
    caught = frame[(frame["target"] == 1) & (frame["score"] >= threshold)]
    print(f"  missed {len(missed):,} planets, caught {len(caught):,}")
    print(
        f"  median SNR: missed {missed['tce_model_snr'].median():.1f} vs "
        f"caught {caught['tce_model_snr'].median():.1f} "
        "-- the misses are NOT weak signals"
    )

    print("[2/3] Profiling the blockers")
    profile = blocker_profile(frame, threshold)
    n_blockers = int(((frame["target"] == 0) & (frame["score"] >= threshold)).sum())
    profile.to_csv(RESULTS / "blocker_profile.csv", index=False)
    print(profile.to_string(index=False))

    cascade = cascade_ceiling(y, scores)
    cascade.to_csv(RESULTS / "cascade_ceiling.csv", index=False)
    print("\n[3/3] Cascade oracle ceiling")
    print(cascade.to_string(index=False))

    if not args.no_figure:
        make_figure(profile, cascade, baseline, n_blockers)

    at_ten = cascade[cascade["light_curve_coverage"] == 0.10].iloc[0]
    summary = {
        "catalog_only_r99": round(baseline, 4),
        "p99_threshold": round(threshold, 4),
        "n_planets_missed": int(len(missed)),
        "n_blocking_false_positives": n_blockers,
        "missed_median_snr": round(float(missed["tce_model_snr"].median()), 2),
        "caught_median_snr": round(float(caught["tce_model_snr"].median()), 2),
        "misses_are_weak_signals": bool(
            missed["tce_model_snr"].median() < caught["tce_model_snr"].median()
        ),
        "cascade_at_10pct": {
            "r99_oracle_ceiling": float(at_ten["r99_oracle_ceiling"]),
            "n_objects_fetched": int(at_ten["n_objects_fetched"]),
            "lc_reduction_vs_full": float(at_ten["lc_download_reduction_vs_full"]),
            "IS_ORACLE_UPPER_BOUND": True,
            "caveat": (
                "assumes perfect light-curve vetting on the selected slice; "
                "no real vetter achieves this, so the figure bounds the "
                "architecture rather than reporting an achieved result"
            ),
        },
    }
    (RESULTS / "cascade_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n" + json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
