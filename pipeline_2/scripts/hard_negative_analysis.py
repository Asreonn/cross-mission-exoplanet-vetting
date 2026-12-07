#!/usr/bin/env python3.12
"""Analyze hardest false-positives and false-negatives from Pipeline 2 meta-model OOF predictions.

Generates a markdown report with detailed breakdowns of the cases that confuse
the meta-model the most, highlighting patterns and potential new feature ideas.

Usage:
    python3 hard_negative_analysis.py
    python3 hard_negative_analysis.py --top-n 100
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    AGENT_CONFIGS,
    PIPELINE_DISABLED_AGENTS,
    PIPELINE_REPORTS_DIR,
    PIPELINE_RESULTS_DIR,
    PROCESSED_DATA_PATH,
)
from feature_engineering import add_engineered_features, add_system_context_features


def load_data(meta_oof_path: str, meta_dataset_path: str) -> pd.DataFrame:
    """Load and merge meta OOF predictions with raw catalog data."""
    oof = pd.read_csv(meta_oof_path)
    meta_dataset = pd.read_csv(meta_dataset_path)
    raw = pd.read_csv(PROCESSED_DATA_PATH).reset_index(names="row_index")
    raw = add_system_context_features(add_engineered_features(raw))
    merged = oof.merge(meta_dataset, on=["row_index", "target"], how="left", suffixes=("", "_meta"))
    merged = merged.merge(raw, on=["row_index", "target"], how="left", suffixes=("", "_raw"))
    return merged


def select_best_oof_column(df: pd.DataFrame) -> str:
    """Pick the OOF column with the highest ROC AUC."""
    from sklearn.metrics import roc_auc_score

    candidates = [col for col in df.columns if col.endswith("_oof") and "meta" in col]
    if not candidates:
        raise ValueError("No meta OOF columns found")
    best_col = max(candidates, key=lambda c: roc_auc_score(df["target"], df[c]))
    return best_col


def analyze_group(
    df: pd.DataFrame,
    group_name: str,
    oof_col: str,
    agent_oof_cols: list[str],
    feature_cols: list[str],
) -> list[str]:
    """Generate analysis lines for a hard-case group."""
    lines = [f"### {group_name} ({len(df)} cases)\n"]

    # Mission distribution
    if "source_mission" in df.columns:
        mission_dist = df["source_mission"].value_counts()
        lines.append("**Mission distribution:**\n")
        for mission, count in mission_dist.items():
            pct = 100 * count / len(df)
            lines.append(f"- {mission}: {count} ({pct:.1f}%)")
        lines.append("")

    # Multi-planet system stats
    if "sys_sibling_count" in df.columns:
        multi_rate = (df["sys_sibling_count"] > 1).mean() * 100
        lines.append(f"**Multi-planet system rate:** {multi_rate:.1f}%\n")

    # Key feature statistics
    lines.append("**Key feature statistics:**\n")
    lines.append("| Feature | Mean | Median | Std | Min | Max |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for col in feature_cols:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            if s.notna().sum() > 0:
                lines.append(
                    f"| {col} | {s.mean():.4f} | {s.median():.4f} | "
                    f"{s.std():.4f} | {s.min():.4f} | {s.max():.4f} |"
                )
    lines.append("")

    # Agent score distribution
    lines.append("**Agent OOF score distribution:**\n")
    lines.append("| Agent | Mean | Median | Std |")
    lines.append("| --- | --- | --- | --- |")
    for col in agent_oof_cols:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            if s.notna().sum() > 0:
                lines.append(f"| {col} | {s.mean():.4f} | {s.median():.4f} | {s.std():.4f} |")
    lines.append("")

    # Meta score distribution
    lines.append(f"**Meta OOF score ({oof_col}):**\n")
    s = df[oof_col]
    lines.append(f"- Mean: {s.mean():.4f}, Median: {s.median():.4f}, Std: {s.std():.4f}")
    lines.append(f"- Range: [{s.min():.4f}, {s.max():.4f}]")
    lines.append("")

    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--meta-oof",
        default=str(PIPELINE_RESULTS_DIR / "meta_model_oof_predictions.csv"),
    )
    parser.add_argument(
        "--meta-dataset",
        default=str(PIPELINE_RESULTS_DIR / "meta_dataset_oof.csv"),
    )
    parser.add_argument("--top-n", type=int, default=50)
    args = parser.parse_args()

    PIPELINE_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data(args.meta_oof, args.meta_dataset)
    oof_col = select_best_oof_column(df)

    # Agent OOF columns
    agent_oof_cols = [
        f"{agent}_oof_probability"
        for agent in AGENT_CONFIGS
        if agent not in PIPELINE_DISABLED_AGENTS and f"{agent}_oof_probability" in df.columns
    ]

    # Key physical features to analyze
    feature_cols = [
        "period", "depth", "planet_radius", "equilibrium_temp", "snr",
        "star_temp", "star_radius", "star_logg", "num_planets_in_system",
        "sys_sibling_count", "sys_is_multi", "sys_max_snr",
        "transit_duty_cycle", "impact_parameter",
        "fp_flag_co", "fp_flag_ss", "distance",
    ]

    # Identify hard cases
    fp_mask = df["target"] == 0  # actual false positives (not planets)
    tp_mask = df["target"] == 1  # actual confirmed planets

    # Hard FPs: actual FP but model gives high planet probability
    hard_fp = df[fp_mask].nlargest(args.top_n, oof_col)
    # Hard FNs: actual planet but model gives low planet probability
    hard_fn = df[tp_mask].nsmallest(args.top_n, oof_col)

    # Overall stats
    from sklearn.metrics import roc_auc_score

    overall_auc = roc_auc_score(df["target"], df[oof_col])

    lines = [
        "# Pipeline 2 Hard-Negative Mining Report\n",
        f"**Meta model OOF column:** `{oof_col}`",
        f"**Overall OOF ROC AUC:** {overall_auc:.6f}",
        f"**Dataset size:** {len(df):,} rows",
        f"**Top-N analyzed:** {args.top_n}\n",
        "---\n",
        "## 1. Hardest False Positives (Highest-scoring non-planets)\n",
        "These are actual false-positive candidates that the model incorrectly assigns",
        "a high planet probability to. They represent the most confusing impostors.\n",
    ]
    lines.extend(
        analyze_group(hard_fp, "Hard False Positives", oof_col, agent_oof_cols, feature_cols)
    )

    lines.extend([
        "---\n",
        "## 2. Hardest False Negatives (Lowest-scoring confirmed planets)\n",
        "These are actual confirmed planets that the model assigns a low probability to.",
        "They represent unusual or edge-case planets that challenge the model.\n",
    ])
    lines.extend(
        analyze_group(hard_fn, "Hard False Negatives", oof_col, agent_oof_cols, feature_cols)
    )

    # Pattern comparison
    lines.extend([
        "---\n",
        "## 3. Pattern Comparison\n",
    ])

    # Compare period distributions
    lines.append("### Period Range Distribution\n")
    lines.append("| Group | <1d | 1-10d | 10-100d | 100-1000d | >1000d |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for name, grp in [("Hard FP", hard_fp), ("Hard FN", hard_fn), ("All Data", df)]:
        p = pd.to_numeric(grp.get("period", pd.Series(dtype=float)), errors="coerce")
        total = max(p.notna().sum(), 1)
        bins = [
            (p < 1).sum(),
            ((p >= 1) & (p < 10)).sum(),
            ((p >= 10) & (p < 100)).sum(),
            ((p >= 100) & (p < 1000)).sum(),
            (p >= 1000).sum(),
        ]
        pcts = [f"{100*b/total:.0f}%" for b in bins]
        lines.append(f"| {name} | {' | '.join(pcts)} |")
    lines.append("")

    # Compare radius distributions
    lines.append("### Planet Radius Distribution\n")
    lines.append("| Group | <1 R⊕ | 1-4 R⊕ | 4-11 R⊕ | >11 R⊕ |")
    lines.append("| --- | --- | --- | --- | --- |")
    for name, grp in [("Hard FP", hard_fp), ("Hard FN", hard_fn), ("All Data", df)]:
        r = pd.to_numeric(grp.get("planet_radius", pd.Series(dtype=float)), errors="coerce")
        total = max(r.notna().sum(), 1)
        bins = [
            (r < 1).sum(),
            ((r >= 1) & (r < 4)).sum(),
            ((r >= 4) & (r < 11)).sum(),
            (r >= 11).sum(),
        ]
        pcts = [f"{100*b/total:.0f}%" for b in bins]
        lines.append(f"| {name} | {' | '.join(pcts)} |")
    lines.append("")

    # Agent agreement analysis
    lines.extend([
        "---\n",
        "## 4. Agent Disagreement Analysis\n",
        "Which agents are most confused on hard cases?\n",
    ])

    for name, grp in [("Hard FP", hard_fp), ("Hard FN", hard_fn)]:
        lines.append(f"### {name}: Agent Score Summary\n")
        lines.append("| Agent | Mean Score | % Above 0.5 | % Below 0.5 |")
        lines.append("| --- | --- | --- | --- |")
        for col in agent_oof_cols:
            if col in grp.columns:
                s = pd.to_numeric(grp[col], errors="coerce").dropna()
                if len(s) > 0:
                    above = (s > 0.5).mean() * 100
                    below = (s <= 0.5).mean() * 100
                    lines.append(f"| {col.replace('_oof_probability', '')} | {s.mean():.4f} | {above:.0f}% | {below:.0f}% |")
        lines.append("")

    # Suggestions
    lines.extend([
        "---\n",
        "## 5. Potential New Feature Suggestions\n",
        "Based on the hard-case patterns above:\n",
        "1. **Period-depth ratio anomaly**: Cases where depth is unusually high/low for the orbital period",
        "2. **SNR consistency check**: Compare individual SNR to system mean SNR",
        "3. **Stellar temperature-radius consistency**: Flag anomalous HR diagram positions",
        "4. **Multiplicity confidence**: Weight multi-system evidence by system member count",
        "5. **Centroid offset proxy**: Use magnitude differences as contamination indicators",
        "6. **Mission-specific depth correction**: Kepler vs TESS depth calibration differences",
        "",
    ])

    report_path = PIPELINE_REPORTS_DIR / "hard_negative_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Hard-negative report saved: {report_path}")


if __name__ == "__main__":
    main()
