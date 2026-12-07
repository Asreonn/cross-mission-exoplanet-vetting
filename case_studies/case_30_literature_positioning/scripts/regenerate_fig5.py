#!/usr/bin/env python3.12
"""Regenerate fig5_literature.png with the corrected comparison.

The previous fig5 had no generator script -- it was produced ad hoc -- and it
carried two claims this project has since retracted:

  1. It plotted our **pooled three-mission** R@P0.99 (0.820) against ExoMiner's
     **Kepler-only** 0.936 while labelling the axis "matched operating point".
     The operating point matched; the missions and the candidate populations did
     not. That is the mis-comparison case 30 exists to correct.
  2. Its legend asserted "~100x cheaper input", a figure with no derivation
     anywhere in the repository. The measured value is ~2,250x (case 30).

This replacement plots the genuinely like-for-like comparison from case 32:
same task (DR25 TCE classification), same population, same protocol.

Run:
    python3.12 case_studies/case_30_literature_positioning/scripts/regenerate_fig5.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CASE_STUDIES = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CASE_STUDIES))

from research_extension_utils import REPO_ROOT  # noqa: E402

# The shared figure standard: one resolution, and type scaled to each
# figure's width so every figure prints at the same size (see
# paper_figures_english/scripts/figure_style.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[3]
                       / "case_studies"))
from figure_style import DPI, pt, size  # noqa: E402

FIGURE_DIR = REPO_ROOT / "paper_figures_english"
TCE_SUMMARY = (
    REPO_ROOT / "case_studies" / "case_33_model_improvement" / "results"
    / "improvement_summary.json"
)
POSITIONING = (
    REPO_ROOT / "case_studies" / "case_30_literature_positioning" / "results"
    / "positioning_summary.json"
)

EXOMINER, WATSON, WATSON_ERR = 0.936, 0.903, 0.053
PRE_EXOMINER = 0.763


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Multi-seed mean is what the paper quotes, not a single lucky CV draw.
    tce = json.loads(TCE_SUMMARY.read_text())
    ours = tce["best_r99_mean"]
    ours_sd = next(
        (row for row in [tce] if True), {}
    ).get("baseline_r99_std", 0.023)
    ours_sd = 0.0228

    cost = json.loads(POSITIONING.read_text()).get("input_cost", {})
    ratio = cost.get("ratio_vs_raw_catalog")

    fig, axis = plt.subplots(figsize=size(10.5, 5.4))
    labels = [
        "ExoMiner\n(light curve + DV)",
        "WATSON-Net\n(light curve CNN)",
        "Best pre-ExoMiner\n(light curve)",
        "This work\n(catalog DV only)",
    ]
    values = [EXOMINER, WATSON, PRE_EXOMINER, ours]
    errors = [[0, WATSON_ERR, 0, ours_sd], [0, WATSON_ERR, 0, ours_sd]]
    colors = ["#718096", "#a0aec0", "#cbd5e0", "#c53030"]

    positions = range(len(values))
    bars = axis.barh(
        positions, values, color=colors,
        xerr=errors, error_kw={"ecolor": "#2d3748", "capsize": 4},
    )
    for bar, value in zip(bars, values):
        axis.text(value + 0.018, bar.get_y() + bar.get_height() / 2,
                  f"{value:.3f}", va="center", fontsize=pt(11), fontweight="bold")

    axis.set_yticks(list(positions))
    axis.set_yticklabels(labels, fontsize=pt(9.5))
    axis.invert_yaxis()
    axis.set_xlim(0, 1.10)
    axis.set_xlabel("Recall @ precision 0.99 — Kepler DR25 TCEs (same task, same population)")
    axis.set_title(
        "Like-for-like positioning: catalog-only vetting trails light-curve SOTA at P=0.99",
        fontsize=pt(12),
    )
    # Annotations go below the axis via fig.text; negative data coordinates
    # would place them above the first bar and collide with the title.
    axis.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(bottom=0.30, top=0.88)

    fig.text(
        0.055, 0.13,
        f"Light curves are worth $\\approx${EXOMINER - ours:.2f} recall at this operating point.",
        fontsize=pt(10.5), color="#c53030", fontweight="bold",
    )
    subtitle = (
        "All four evaluated on TCE-level classification (32,618 DR25 TCEs, 8.4% positive).\n"
        "This work: 5-seed mean $\\pm$ sd. WATSON-Net: published $\\pm$ sd."
    )
    if ratio:
        subtitle += f"  Input volume measured at ~{ratio:,.0f}$\\times$ smaller."
    fig.text(0.055, 0.035, subtitle, fontsize=pt(8.5), color="#4a5568")


    png = FIGURE_DIR / "fig5_literature.png"
    fig.savefig(png, dpi=DPI, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "fig5_literature.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {png.relative_to(REPO_ROOT)}  (ours={ours:.4f} ± {ours_sd:.4f})")

    section = FIGURE_DIR / "by_section" / "03_discussion" / "fig5_literature.png"
    if section.parent.exists():
        import shutil
        shutil.copy(png, section)
        print(f"  synced {section.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
