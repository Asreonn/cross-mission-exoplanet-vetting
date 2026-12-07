#!/usr/bin/env python3.12
"""Appendix table: the 98 TESS candidates graded in the prospective (temporal) check.

Candidates that TFOPWG had not adjudicated on the 2025-09-28 snapshot were scored as
they stood on that date and later graded against independent TFOPWG verdicts. This
script lists the 98 graded objects (identifier, score at the snapshot, later label).
The table is derived from `temporal_validation_cases.csv`, never written by hand.

    python3.12 case_studies/case_31_temporal_validation/scripts/make_appendix_table.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent))

from research_extension_utils import REPO_ROOT  # noqa: E402

RESULTS = CASE_DIR / "results"
CASES = RESULTS / "temporal_validation_cases.csv"
SUMMARY = RESULTS / "temporal_validation_summary.json"

# Precision-oriented operating point used in the summary table.
HIGH_PRIORITY_THRESHOLD = 0.9


def load() -> tuple[pd.DataFrame, dict]:
    if not CASES.exists():
        raise SystemExit(
            f"{CASES.relative_to(REPO_ROOT)} not found; run run_temporal_validation.py first"
        )
    frame = pd.read_csv(CASES)
    summary = json.loads(SUMMARY.read_text()) if SUMMARY.exists() else {}
    frame = frame.sort_values("planet_score", ascending=False).reset_index(drop=True)
    frame.insert(0, "rank", frame.index + 1)
    return frame, summary


def verdict_label(verdict: str) -> str:
    """Readable labels for TFOPWG verdict codes."""
    return {
        "CP": "CP (confirmed planet)",
        "KP": "KP (known planet)",
        "FP": "FP (false positive)",
        "FA": "FA (false alarm)",
    }.get(str(verdict).strip().upper(), str(verdict))


def build_markdown(frame: pd.DataFrame, summary: dict) -> str:
    n = len(frame)
    n_planet = int(frame["outcome"].sum())
    n_fp = n - n_planet
    ci = summary.get("roc_auc_ci", [float("nan")] * 2)

    lines = [
        "# Appendix: TESS candidates graded in the prospective check",
        "",
        f"**Snapshot:** {summary.get('snapshot_date', '2025-09-28')} · "
        f"**Graded objects:** {n} ({n_planet} planets / {n_fp} false positives) · "
        f"**Base rate:** {100 * n_planet / n:.1f}%",
        "",
        "These objects were not yet adjudicated by TFOPWG on the snapshot date "
        "(`tfopwg_disp == 'PC'`). Being unlabeled, they never entered training "
        "(no host-star and period overlap with the training set, verified) and were "
        "scored as they stood on that date. The `TFOPWG verdict` column holds the "
        "verdict issued after scoring, independently of this work.",
        "",
        "**Scoring model:** deployable configuration (catalog only, 106 features, no "
        "agent layer); see `runs/README.md`.",
        "",
        "| # | TOI | TIC | Score (at snapshot) | TFOPWG verdict (later) | Period (d) | R_p (R⊕) | Correct |",
        "|---:|---|---|---:|---|---:|---:|:---:|",
    ]

    for row in frame.itertuples(index=False):
        correct = (row.planet_score >= HIGH_PRIORITY_THRESHOLD) == bool(row.outcome)
        radius = "–" if pd.isna(row.planet_radius) else f"{row.planet_radius:.2f}"
        period = "–" if pd.isna(row.period) else f"{row.period:.4f}"
        lines.append(
            f"| {row.rank} | TOI-{row.toi} | {int(row.nasa_id)} | "
            f"{row.planet_score:.4f} | {verdict_label(row.verdict)} | "
            f"{period} | {radius} | {'yes' if correct else 'no'} |"
        )

    top10 = frame.head(10)
    lines += [
        "",
        "> **Correct** compares the decision at the score > 0.9 operating point with the "
        "later label. The threshold targets precision; it is not a completeness measure.",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Prospective ROC-AUC | **{summary.get('roc_auc', float('nan')):.3f}** "
        f"[{ci[0]:.3f}–{ci[1]:.3f}] |",
        f"| Average precision | {summary.get('average_precision', float('nan')):.3f} |",
        f"| Precision at score > 0.9 | **{100 * summary.get('precision', float('nan')):.1f}%** |",
        f"| Recall at score > 0.9 | {100 * summary.get('recall', float('nan')):.1f}% |",
        f"| Precision of the top 10 | **{100 * (top10['outcome'].sum() / len(top10)):.0f}%** |",
        f"| Precision of the top 20 | {100 * summary.get('precision_at_top_20', float('nan')):.0f}% |",
        f"| Mean score, later planets | {summary.get('mean_score_became_planet', float('nan')):.3f} |",
        f"| Mean score, later false positives | {summary.get('mean_score_became_false_positive', float('nan')):.3f} |",
        "",
        "## Limitations",
        "",
        "1. **Not a random sample.** TFOPWG chooses which candidates to follow up; these "
        f"{n} objects are not a random sample of the 4,679 unresolved candidates in the "
        "snapshot.",
        f"2. **High base rate.** The graded subset is {100 * n_planet / n:.1f}% planets, far "
        "above the base rate of the full candidate pool.",
        f"3. **Small n.** With n = {n} the confidence interval is wide.",
        "4. **The score > 0.9 threshold targets precision.** Recall at that threshold is "
        f"{100 * summary.get('recall', float('nan')):.1f}% and is not a completeness figure.",
        "5. **Cross-validation is optimistic here.** The nested-CV TESS ROC-AUC is "
        f"{summary.get('cv_comparison', {}).get('cv_tess_roc_auc', float('nan')):.4f}, the "
        f"prospective value {summary.get('roc_auc', float('nan')):.3f}; the CV value lies "
        "outside the prospective interval.",
        "",
        f"> **Source:** `{CASES.relative_to(REPO_ROOT)}` · "
        "**Written by:** `make_appendix_table.py`",
        "",
    ]
    return "\n".join(lines)


def build_latex(frame: pd.DataFrame) -> str:
    rows = []
    for row in frame.itertuples(index=False):
        radius = "--" if pd.isna(row.planet_radius) else f"{row.planet_radius:.2f}"
        period = "--" if pd.isna(row.period) else f"{row.period:.4f}"
        rows.append(
            f"{row.rank} & TOI-{row.toi} & {int(row.nasa_id)} & "
            f"{row.planet_score:.4f} & {row.verdict} & {period} & {radius} \\\\"
        )
    return "\n".join(
        [
            r"\begin{longtable}{rllrlrr}",
            r"\caption{Prospective validation: TESS candidates scored on the "
            r"2025-09-28 snapshot and graded against TFOPWG verdicts issued "
            r"afterwards.}\label{tab:appendix-prospective}\\",
            r"\hline",
            r"\# & TOI & TIC & Score & TFOPWG verdict & Period (d) & $R_p$ ($R_\oplus$) \\",
            r"\hline",
            r"\endfirsthead",
            r"\hline",
            r"\# & TOI & TIC & Score & TFOPWG verdict & Period (d) & $R_p$ ($R_\oplus$) \\",
            r"\hline",
            r"\endhead",
            *rows,
            r"\hline",
            r"\end{longtable}",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-latex", action="store_true")
    args = parser.parse_args()

    frame, summary = load()
    print(f"[1/2] {len(frame)} objects loaded, sorted by score")

    markdown_path = RESULTS / "APPENDIX_A_prospective_candidates.md"
    markdown_path.write_text(build_markdown(frame, summary), encoding="utf-8")
    print(f"  wrote: {markdown_path.relative_to(REPO_ROOT)}")

    csv_path = RESULTS / "APPENDIX_A_prospective_candidates.csv"
    frame.to_csv(csv_path, index=False)
    print(f"  wrote: {csv_path.relative_to(REPO_ROOT)}")

    if not args.no_latex:
        latex_path = RESULTS / "APPENDIX_A_prospective_candidates.tex"
        latex_path.write_text(build_latex(frame), encoding="utf-8")
        print(f"  wrote: {latex_path.relative_to(REPO_ROOT)}")

    n_planet = int(frame["outcome"].sum())
    print(
        f"[2/2] {len(frame)} objects · {n_planet} planets / {len(frame) - n_planet} FP · "
        f"top 10: {int(frame.head(10)['outcome'].sum())}/10 planets"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
