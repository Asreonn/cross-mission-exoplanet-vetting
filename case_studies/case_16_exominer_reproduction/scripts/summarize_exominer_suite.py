#!/usr/bin/env python3.12
"""Create a compact summary for the ExoMiner-style reproduction suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[3]
CASE_DIR = REPO_ROOT / "case_studies" / "case_16_exominer_reproduction"
DEFAULT_RESULTS_DIR = CASE_DIR / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    return parser.parse_args()


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].map(lambda value: f"{value:.6f}")
    headers = [str(col) for col in out.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in out.astype(str).itertuples(index=False, name=None):
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def load_agent9(results_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in sorted(results_dir.glob("agent9_*/agent9_training_metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "experiment": path.parent.name,
                "architecture": payload.get("architecture"),
                "view_transform": payload.get("view_transform"),
                "augment": payload.get("augmentation_enabled"),
                "repeat_count": payload.get("repeat_count"),
                "n_downloaded": payload.get("n_downloaded"),
                "roc_auc": payload.get("oof_roc_auc"),
                "avg_precision": payload.get("oof_avg_precision"),
                "accuracy_at_0_5": payload.get("oof_accuracy_at_0_5"),
                "precision_at_0_5": payload.get("oof_precision_at_0_5"),
                "recall_at_0_5": payload.get("oof_recall_at_0_5"),
                "f1_at_0_5": payload.get("oof_f1_at_0_5"),
            }
        )
    return pd.DataFrame(rows)


def load_agent10(results_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in sorted(results_dir.glob("agent10_*/metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        local = payload.get("local_oof", {})
        all_rows = payload.get("all_rows_oof", {})
        rows.append(
            {
                "experiment": path.parent.name,
                "training_rows": payload.get("training_rows"),
                "neutral_missing_rows": payload.get("neutral_missing_rows"),
                "local_roc_auc": local.get("roc_auc"),
                "local_precision": local.get("precision"),
                "local_recall": local.get("recall"),
                "local_f1": local.get("f1"),
                "all_roc_auc": all_rows.get("roc_auc"),
                "all_precision": all_rows.get("precision"),
                "all_recall": all_rows.get("recall"),
                "all_f1": all_rows.get("f1"),
            }
        )
    return pd.DataFrame(rows)


def copy_if_exists(src: Path, dest: Path) -> None:
    if src.exists():
        dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    agent9 = load_agent9(args.results_dir)
    agent10 = load_agent10(args.results_dir)
    if not agent9.empty:
        agent9.to_csv(args.results_dir / "agent9_experiment_summary.csv", index=False)
    if not agent10.empty:
        agent10.to_csv(args.results_dir / "agent10_experiment_summary.csv", index=False)

    exominer_modes = args.results_dir / "exominer_modes_evaluation.csv"
    tpf_summary = args.results_dir / "tpf_dv_availability_summary.csv"
    mode_table = pd.DataFrame()
    if exominer_modes.exists():
        mode_df = pd.read_csv(exominer_modes)
        mode_table = mode_df[
            mode_df["group_name"].eq("all")
            & mode_df["mode"].isin(["validation_precision_guard", "discovery_f2"])
        ].sort_values(["mode", "constraint_met", "recall"], ascending=[True, False, False])
    tpf_table = pd.read_csv(tpf_summary) if tpf_summary.exists() else pd.DataFrame()

    lines = [
        "# Case 16 ExoMiner-Style Suite Summary",
        "",
        "## Meta Validation/Discovery Modes",
        "",
        markdown_table(
            mode_table[
                [
                    "model",
                    "mode",
                    "constraint_met",
                    "threshold",
                    "precision",
                    "recall",
                    "f1",
                    "roc_auc",
                    "fp",
                    "fn",
                ]
            ].head(16)
            if not mode_table.empty
            else mode_table
        ),
        "",
        "## Agent9 Light-Curve Trials",
        "",
        markdown_table(agent9.sort_values("roc_auc", ascending=False) if not agent9.empty else agent9),
        "",
        "## Agent10 Centroid Trials",
        "",
        markdown_table(agent10.sort_values("local_roc_auc", ascending=False) if not agent10.empty else agent10),
        "",
        "## TPF/DV Availability",
        "",
        markdown_table(tpf_table),
        "",
        "## Decision Notes",
        "",
        "- If TPF/DV coverage is low, true ExoMiner-style difference imaging is data-blocked, not model-blocked.",
        "- Use validation mode when comparing with ExoMiner's high-precision claim.",
        "- Use discovery mode when maximizing recovered candidate count for follow-up triage.",
        "",
    ]
    report_path = args.results_dir / "exominer_style_suite_summary.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved suite summary: {report_path}")


if __name__ == "__main__":
    main()
