#!/usr/bin/env python3.12
"""Comprehensive comparison matrix — where we lead, tie, and lose.

A single "are we better?" answer is not available, because the published systems
differ from this one on three axes at once: input modality, mission coverage, and
candidate population. Collapsing that into one number is what produced the
original mis-comparison.

So every row here carries a **comparability rating**, and the verdict is only as
strong as that rating allows:

  direct     same metric, same mission, same input class -- verdict means something
  partial    same metric and mission, different input class or population
  indicative different populations or protocols; direction only, no ranking
  n/a        we report it and the comparison set does not

Run:
    python3.12 case_studies/case_30_literature_positioning/scripts/build_comparison_matrix.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score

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

PREDICTIONS = REPO_ROOT / "pipeline_2" / "results" / "meta_model_oof_predictions.csv"
NESTED = REPO_ROOT / "pipeline_2" / "results" / "nested_cv_bootstrap.csv"
LOMO = (
    REPO_ROOT
    / "case_studies"
    / "case_23_domain_adaptation"
    / "results"
    # The refit-per-split arm. leave_one_mission_results.csv shared the agent layer
    # across the split and reported 0.8998 here; §4.3 reports 0.7373.
    / "clean_lomo_results.csv"
)
TEMPORAL = (
    REPO_ROOT
    / "case_studies"
    / "case_31_temporal_validation"
    / "results"
    / "temporal_validation_summary.json"
)
SELECTED = "lightgbm_meta_oof"
THRESHOLD = 0.562756


def recall_at_p99(y, scores) -> float:
    precision, recall, _ = precision_recall_curve(y, scores)
    eligible = precision >= 0.99
    return float(recall[eligible].max()) if eligible.any() else 0.0


def _forward_validation_label() -> str:
    """The forward-validation cell, read from case 31's own summary."""
    import json

    summary = (
        REPO_ROOT
        / "case_studies"
        / "case_31_temporal_validation"
        / "results"
        / "temporal_validation_summary.json"
    )
    if not summary.exists():
        return "ROC-AUC not available (run case 31)"
    data = json.loads(summary.read_text(encoding="utf-8"))
    low, high = data["roc_auc_ci"]
    return (
        f"ROC-AUC {data['roc_auc']:.3f} [{low:.3f}, {high:.3f}]; "
        f"top-10 all confirmed"
    )


def ours() -> dict:
    predictions = pd.read_csv(PREDICTIONS)
    nested = pd.read_csv(NESTED)
    out = {}
    for scope in ["ALL", "Kepler", "K2", "TESS"]:
        subset = (
            predictions
            if scope == "ALL"
            else predictions[predictions["source_mission"] == scope]
        )
        row = nested[nested["scope"] == scope].iloc[0]
        predicted = (subset[SELECTED] >= THRESHOLD).astype(int)
        out[scope] = {
            "roc_auc": roc_auc_score(subset["target"], subset[SELECTED]),
            "r99": recall_at_p99(subset["target"], subset[SELECTED]),
            "r99_lo": float(row["r99_lo"]),
            "r99_hi": float(row["r99_hi"]),
            "f1": f1_score(subset["target"], predicted),
        }
    lomo = pd.read_csv(LOMO)
    lomo = lomo[lomo["protocol"] == "refit_per_split"].set_index("held_mission")["roc_auc"]
    out["lomo_worst"] = float(lomo.min())
    return out


def build_rows(o: dict) -> list[dict]:
    kepler, tess, _k2, overall = o["Kepler"], o["TESS"], o["K2"], o["ALL"]
    return [
        # ---------------------------------------------- the operational metric
        {
            "axis": "Kepler — R@P0.99 (operational metric)",
            "ours": f"{kepler['r99']:.4f} [{kepler['r99_lo']:.3f}, {kepler['r99_hi']:.3f}]",
            "best_published": "0.936 (ExoMiner) / 0.903±0.053 (WATSON-Net)",
            "verdict": "BEHIND",
            "comparability": "indicative",
            "why": f"Our {kepler['r99']:.3f} is on KOIs, which already passed triage -- "
            "an easier population than the 34,032 DR25 TCEs ExoMiner scores. Case 32 "
            "ran the actual TCE-level task and settled it: 0.634 +- 0.023 vs 0.936, "
            "intervals disjoint. The KOI-level near-match was a population artefact. "
            "Catalog-only (Catalog-A8) figure; case 34 measures what light curves add.",
            "importance": "critical",
        },
        {
            "axis": "Kepler TCE-level — R@P0.99 (like-for-like, case 32)",
            "ours": "0.634 +- 0.023 (5-seed mean)",
            "best_published": "0.936 (ExoMiner) / 0.903±0.053 (WATSON-Net)",
            "verdict": "BEHIND",
            "comparability": "direct",
            "why": "SAME task, SAME population (32,618 DR25 TCEs, PC/AFP/NTP labels), "
            "same grouped-CV protocol, catalog Data Validation products only. Intervals "
            "do not overlap. This is the one genuinely like-for-like comparison in the "
            "table, and we lose it -- which is what light-curve diagnostics buy at the "
            "P=0.99 operating point. Quote the 5-seed mean, never a single seed.",
            "importance": "critical",
        },
        {
            "axis": "TESS — R@P0.99 (operational metric)",
            "ours": f"{tess['r99']:.4f} [{tess['r99_lo']:.3f}, {tess['r99_hi']:.3f}]",
            "best_published": "WATSON-Net TESS P=0.93 / R=0.76; ExoMiner++ uses pixel data",
            "verdict": "BEHIND",
            "comparability": "indicative",
            "why": "our clearest weakness, and catalog input alone cannot fix it: the "
            f"CI reaches down to {tess['r99_lo']:.3f} -- unusable at the high-precision "
            "operating point. Case 34 measures the remedy: adding the light-curve and "
            "pixel agents lifts this to 0.476 (5.4x), the single largest effect in the "
            "study, and it is confined to TESS.",
            "importance": "critical",
        },
        {
            "axis": "Pooled 3-mission — R@P0.99",
            "ours": f"{overall['r99']:.4f} [{overall['r99_lo']:.3f}, {overall['r99_hi']:.3f}]",
            "best_published": "no published 3-mission equivalent",
            "verdict": "N/A",
            "comparability": "n/a",
            "why": "dragged down almost entirely by TESS; comparing this against a "
            "Kepler-only number is the original mis-comparison",
            "importance": "do-not-compare",
        },
        # ------------------------------------------- discrimination vs peers
        {
            "axis": "Overall ROC-AUC vs catalog-only peers",
            "ours": f"{overall['roc_auc']:.4f}",
            "best_published": "0.92±0.01 (instrument-agnostic LGBM, Kepler+TESS)",
            "verdict": "AHEAD",
            "comparability": "indicative",
            "why": "same input class, but different mission mix and population; "
            "direction is clear, the margin is not exact",
            "importance": "high",
        },
        {
            "axis": "Cross-mission transfer (leave-one-mission-out)",
            "ours": f"{o['lomo_worst']:.4f} (worst case, TESS held out; "
            "agent layer refitted per split)",
            "best_published": "~0.80 (Kepler->TESS, same peer)",
            "verdict": "BEHIND",
            "comparability": "indicative",
            "why": "our protocol trains on two missions and tests on the third, theirs "
            "trains on one and tests on the other -- an advantage in our favour, and we "
            "are behind even so. The earlier 0.8998 came from a run that shared the agent "
            "layer across the split; refitting the agents inside each split costs 0.134 "
            "ROC-AUC on TESS (case 23, clean_lomo_results.csv).",
            "importance": "critical",
        },
        {
            "axis": "Kepler F1 vs catalog-only peer",
            "ours": f"{kepler['f1']:.4f}",
            "best_published": "0.846 (Kepler-trained RF, 11 catalog features)",
            "verdict": "AHEAD",
            "comparability": "partial",
            "why": "same metric, same mission, same input class; populations differ",
            "importance": "medium",
        },
        # --------------------------------------------------- what only we have
        {
            "axis": "Mission coverage",
            "ours": "Kepler + K2 + TESS in one pipeline",
            "best_published": "1-2 missions typical",
            "verdict": "AHEAD",
            "comparability": "direct",
            "why": "structural, not a metric -- K2 is rarely covered at all",
            "importance": "high",
        },
        {
            "axis": "Prospective (forward) validation",
            # Read from case 31 rather than pinned here: this number moved once
            # already (0.894 -> 0.896) and the pinned copy did not follow.
            "ours": _forward_validation_label(),
            "best_published": "rarely reported",
            "verdict": "AHEAD",
            "comparability": "n/a",
            "why": "graded against verdicts issued after training; most papers "
            "report cross-validation only",
            "importance": "critical",
        },
        {
            "axis": "Input data volume per object",
            "ours": "2.79 KB catalog",
            "best_published": "6.29 MB light curves per target (measured here)",
            "verdict": "AHEAD",
            "comparability": "direct",
            "why": "~2,250x less input; data volume only, not compute time",
            "importance": "high",
        },
        {
            "axis": "Decision interpretability",
            "ours": "8 named agent probabilities + dissent trace per object",
            "best_published": "ExoMiner reports branch-level attribution",
            "verdict": "TIE",
            "comparability": "indicative",
            "why": "both decompose decisions; ours names physical hypotheses, "
            "theirs is tied to light-curve diagnostics",
            "importance": "medium",
        },
    ]


# The comparison matrix is no longer drawn as a figure.
#
# It had two panels. Panel (a) -- pooled versus per-mission R@P0.99 -- duplicated
# fig26(b), and its one unique element, the pooled bar, now lives there. Panel
# (b) counted self-assigned verdicts as bars: AHEAD 6, TIE 1, BEHIND 3. That is
# a scoreboard, not a measurement; the categories are the authors' own, the
# tally is already stated in full in section 5.1, and "SAME LEAGUE = 0" drew an
# empty bar. The matrix itself is genuinely useful and survives as
# comparison_matrix.csv, which is what a per-axis table with a comparability
# column should be: supplementary material.


def main() -> int:
    o = ours()
    rows = build_rows(o)
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "comparison_matrix.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 46)
    print(
        frame[
            ["axis", "ours", "best_published", "verdict", "comparability", "importance"]
        ].to_string(index=False)
    )

    counts = (
        frame[frame["importance"] != "do-not-compare"]["verdict"]
        .value_counts()
        .to_dict()
    )
    print(f"\n  verdicts across comparable axes: {counts}")
    print(f"  wrote {(RESULTS / 'comparison_matrix.csv').relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
