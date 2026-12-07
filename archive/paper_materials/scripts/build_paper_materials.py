#!/usr/bin/env python3.12
"""Build raw manuscript input/result tables from local experiment artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_ROOT = REPO_ROOT / "archive" / "paper_materials"
INPUTS = OUT_ROOT / "inputs"
RESULTS = OUT_ROOT / "results"

PHASE3 = REPO_ROOT / "processed_data" / "phase3_final.csv"
META_OOF = REPO_ROOT / "pipeline_2" / "results" / "meta_dataset_oof.csv"
AGENT_SUMMARY = REPO_ROOT / "pipeline_2" / "agents" / "agent_oof_summary.csv"
FINAL_RESULTS = REPO_ROOT / "case_studies" / "case_17_mission_specific_meta" / "results_comprehensive" / "final_comprehensive_results.csv"
FINAL_POINT_METRICS = REPO_ROOT / "case_studies" / "case_18_final_statistical_uncertainty" / "results" / "final_point_metrics.csv"


INPUT_SOURCES = [
    ("raw", "Kepler raw catalog", REPO_ROOT / "raw_data" / "kepler.csv"),
    ("raw", "K2 raw catalog", REPO_ROOT / "raw_data" / "k2.csv"),
    ("raw", "K2 planets/candidates catalog", REPO_ROOT / "raw_data" / "k2pandc.csv"),
    ("raw", "TESS raw catalog", REPO_ROOT / "raw_data" / "tess.csv"),
    ("processed", "Phase 1 merged catalog", REPO_ROOT / "processed_data" / "phase1_merged.csv"),
    ("processed", "Phase 2 cleaned catalog", REPO_ROOT / "processed_data" / "phase2_cleaned.csv"),
    ("processed", "Phase 2 enriched catalog", REPO_ROOT / "processed_data" / "phase2_enriched.csv"),
    ("processed", "Phase 3 final supervised catalog", PHASE3),
    ("model_input", "Pipeline 2 OOF meta dataset", META_OOF),
]

RESULT_SOURCES = [
    ("final_selected_metrics", FINAL_RESULTS),
    ("final_point_metrics", FINAL_POINT_METRICS),
    ("final_eval_predictions", REPO_ROOT / "case_studies" / "case_18_final_statistical_uncertainty" / "results" / "final_eval_predictions.csv"),
    ("bootstrap_metric_ci", REPO_ROOT / "case_studies" / "case_18_final_statistical_uncertainty" / "results" / "bootstrap_metric_ci.csv"),
    ("paired_delta_ci", REPO_ROOT / "case_studies" / "case_18_final_statistical_uncertainty" / "results" / "paired_delta_ci.csv"),
    ("agent_oof_metrics", AGENT_SUMMARY),
    ("mission_specific_metrics", REPO_ROOT / "case_studies" / "case_17_mission_specific_meta" / "results_comprehensive" / "mission_specific_metrics.csv"),
    ("mission_router_metrics", REPO_ROOT / "case_studies" / "case_17_mission_specific_meta" / "results_comprehensive" / "mission_specific_router_metrics.csv"),
    ("dataset_summary_by_mission", REPO_ROOT / "case_studies" / "case_17_mission_specific_meta" / "results_comprehensive" / "dataset_summary.csv"),
    ("calibration_metrics", REPO_ROOT / "case_studies" / "case_19_mission_calibration" / "results" / "calibration_metrics.csv"),
    ("best_calibration_by_label", REPO_ROOT / "case_studies" / "case_19_mission_calibration" / "results" / "best_calibration_by_label.csv"),
    ("reliability_curve", REPO_ROOT / "case_studies" / "case_19_mission_calibration" / "results" / "reliability_curve.csv"),
    ("error_type_summary", REPO_ROOT / "case_studies" / "case_20_error_taxonomy" / "results" / "error_type_summary.csv"),
    ("error_taxonomy_counts", REPO_ROOT / "case_studies" / "case_20_error_taxonomy" / "results" / "error_taxonomy_counts.csv"),
    ("error_risk_factor_rates", REPO_ROOT / "case_studies" / "case_20_error_taxonomy" / "results" / "error_risk_factor_rates.csv"),
    ("kepler_dv_group_benchmark", REPO_ROOT / "case_studies" / "case_21_kepler_dv_boundary" / "results" / "kepler_dv_group_benchmark.csv"),
    ("kepler_dv_feature_boundary", REPO_ROOT / "case_studies" / "case_21_kepler_dv_boundary" / "results" / "kepler_dv_feature_boundary.csv"),
    ("explainability_agent_group_importance", REPO_ROOT / "case_studies" / "case_22_final_explainability" / "results" / "agent_group_importance.csv"),
    ("explainability_surrogate_feature_importance", REPO_ROOT / "case_studies" / "case_22_final_explainability" / "results" / "surrogate_feature_importance.csv"),
    ("domain_adaptation_lomo", REPO_ROOT / "case_studies" / "case_23_domain_adaptation" / "results" / "leave_one_mission_results.csv"),
    ("domain_shift_features", REPO_ROOT / "case_studies" / "case_23_domain_adaptation" / "results" / "top_shift_features_by_mission.csv"),
    ("candidate_scoring_readiness", REPO_ROOT / "case_studies" / "case_24_external_candidate_ranking" / "results" / "candidate_scoring_readiness.csv"),
    ("external_candidate_inventory", REPO_ROOT / "case_studies" / "case_24_external_candidate_ranking" / "results" / "external_candidate_inventory.csv"),
    ("reproducibility_summary", REPO_ROOT / "case_studies" / "case_25_reproducibility_resource_profile" / "results" / "reproducibility_summary.csv"),
]


def ensure_dirs() -> None:
    for path in [OUT_ROOT, INPUTS, RESULTS, OUT_ROOT / "scripts"]:
        path.mkdir(parents=True, exist_ok=True)


def sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def csv_shape(path: Path) -> tuple[int, int]:
    if not path.exists():
        return 0, 0
    try:
        columns = len(pd.read_csv(path, nrows=0).columns)
    except Exception:
        columns = 0
    with path.open("rb") as handle:
        rows = max(0, sum(1 for _ in handle) - 1)
    return rows, columns


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def feature_family(column: str) -> str:
    col = column.lower()
    if col in {"host_star_id", "source_mission", "target", "row_index"}:
        return "id_label"
    if col.endswith("_available"):
        return "availability_indicator"
    if col.startswith("agent_"):
        return "agent_meta_evidence"
    if "fp_flag" in col or "false_positive" in col:
        return "false_positive_flag"
    if col.startswith("sys_") or "num_planets" in col or "ttv" in col:
        return "system_context"
    if any(token in col for token in ["star_", "stellar", "magnitude", "g_minus", "j_minus", "h_minus", "r_minus", "color"]):
        return "stellar_photometric"
    if any(token in col for token in ["period", "semi_major", "eccentricity", "a_rs", "impact"]):
        return "orbital_geometry"
    if any(token in col for token in ["depth", "duration", "snr", "rp_rs", "transit"]):
        return "transit_photometry"
    if any(token in col for token in ["planet_", "radius", "temp", "insolation", "density"]):
        return "planet_physics"
    if any(token in col for token in ["centroid", "crowd", "flfrcsap"]):
        return "centroid_crowding"
    return "other_engineered"


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"wrote {path.relative_to(REPO_ROOT)}")


def markdown_table(df: pd.DataFrame, max_rows: int = 80) -> str:
    if df.empty:
        return "No rows.\n"
    display = df.head(max_rows).copy()
    cols = list(display.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in display.iterrows():
        values = []
        for col in cols:
            value = row[col]
            if isinstance(value, float):
                values.append(f"{value:.6f}")
            else:
                values.append(str(value).replace("\n", " ").replace("|", "/"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def write_md(path: Path, title: str, sections: Iterable[tuple[str, pd.DataFrame, int]]) -> None:
    lines = [f"# {title}", "", "Raw numeric tables for manuscript drafting. No interpretive claims are added here.", ""]
    for section, df, max_rows in sections:
        lines.extend([f"## {section}", "", markdown_table(df, max_rows), ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}")


def build_input_inventory() -> pd.DataFrame:
    rows = []
    for group, name, path in INPUT_SOURCES:
        exists = path.exists()
        row_count, col_count = csv_shape(path) if exists else (0, 0)
        rows.append(
            {
                "group": group,
                "name": name,
                "path": str(path.relative_to(REPO_ROOT)),
                "exists": exists,
                "rows": row_count,
                "columns": col_count,
                "size_bytes": path.stat().st_size if exists else 0,
                "sha256": sha256(path) if exists else "",
            }
        )
    return pd.DataFrame(rows)


def build_phase_summary() -> pd.DataFrame:
    rows = []
    for _, name, path in INPUT_SOURCES:
        if "processed_data" not in path.parts or not path.exists():
            continue
        df = pd.read_csv(path)
        row = {
            "dataset": name,
            "path": str(path.relative_to(REPO_ROOT)),
            "rows": len(df),
            "columns": len(df.columns),
            "missing_cells": int(df.isna().sum().sum()),
            "missing_cell_fraction": float(df.isna().sum().sum() / max(1, df.shape[0] * df.shape[1])),
        }
        if "target" in df.columns:
            row["target_0"] = int((df["target"] == 0).sum())
            row["target_1"] = int((df["target"] == 1).sum())
            row["positive_rate"] = float(pd.to_numeric(df["target"], errors="coerce").mean())
        if "source_mission" in df.columns:
            row["missions"] = ",".join(sorted(map(str, df["source_mission"].dropna().unique())))
        rows.append(row)
    return pd.DataFrame(rows)


def build_feature_schema(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        series = df[col]
        numeric = pd.to_numeric(series, errors="coerce") if pd.api.types.is_numeric_dtype(series) else None
        row = {
            "column": col,
            "family": feature_family(col),
            "dtype": str(series.dtype),
            "non_null": int(series.notna().sum()),
            "missing": int(series.isna().sum()),
            "missing_fraction": float(series.isna().mean()),
            "unique_values": int(series.nunique(dropna=True)),
            "is_numeric": bool(pd.api.types.is_numeric_dtype(series)),
        }
        if numeric is not None:
            row.update(
                {
                    "min": float(numeric.min(skipna=True)) if numeric.notna().any() else np.nan,
                    "max": float(numeric.max(skipna=True)) if numeric.notna().any() else np.nan,
                    "mean": float(numeric.mean(skipna=True)) if numeric.notna().any() else np.nan,
                    "std": float(numeric.std(skipna=True)) if numeric.notna().any() else np.nan,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def build_input_tables() -> dict[str, pd.DataFrame]:
    phase3 = read_csv(PHASE3)
    meta = read_csv(META_OOF)
    tables: dict[str, pd.DataFrame] = {}
    tables["dataset_file_inventory"] = build_input_inventory()
    tables["processed_phase_summary"] = build_phase_summary()
    if not phase3.empty:
        dist = phase3.groupby(["source_mission", "target"]).size().unstack(fill_value=0).reset_index()
        dist = dist.rename(columns={0: "false_positive_rows", 1: "confirmed_rows"})
        dist["total_rows"] = dist.get("false_positive_rows", 0) + dist.get("confirmed_rows", 0)
        dist["confirmed_rate"] = dist.get("confirmed_rows", 0) / dist["total_rows"].replace(0, np.nan)
        tables["mission_class_distribution"] = dist
        schema = build_feature_schema(phase3)
        tables["phase3_feature_schema"] = schema
        tables["phase3_feature_family_summary"] = (
            schema.groupby("family")
            .agg(features=("column", "count"), mean_missing_fraction=("missing_fraction", "mean"), numeric_features=("is_numeric", "sum"))
            .reset_index()
            .sort_values("features", ascending=False)
        )
    if not meta.empty:
        tables["meta_dataset_feature_schema"] = build_feature_schema(meta)
    for name, path in [
        ("lightcurve_coverage_by_mission", REPO_ROOT / "raw_data" / "light_curves" / "lightcurve_coverage_by_mission.csv"),
        ("external_diagnostic_availability_summary", REPO_ROOT / "raw_data" / "light_curves" / "external_diagnostic_availability_summary.csv"),
        ("candidate_scoring_readiness", REPO_ROOT / "case_studies" / "case_24_external_candidate_ranking" / "results" / "candidate_scoring_readiness.csv"),
        ("external_candidate_inventory", REPO_ROOT / "case_studies" / "case_24_external_candidate_ranking" / "results" / "external_candidate_inventory.csv"),
    ]:
        df = read_csv(path)
        if not df.empty:
            tables[name] = df
    return tables


def copy_result_sources() -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    for name, path in RESULT_SOURCES:
        df = read_csv(path)
        if df.empty:
            continue
        tables[name] = df
    return tables


def build_case_study_manifest() -> pd.DataFrame:
    rows = []
    for path in sorted((REPO_ROOT / "case_studies").glob("case_*/results*/*")):
        if not path.is_file() or path.suffix.lower() not in {".csv", ".json", ".md"}:
            continue
        row_count, col_count = csv_shape(path) if path.suffix.lower() == ".csv" else (0, 0)
        rows.append(
            {
                "case_study": path.parts[path.parts.index("case_studies") + 1],
                "result_dir": path.parent.name,
                "file": path.name,
                "path": str(path.relative_to(REPO_ROOT)),
                "suffix": path.suffix.lower(),
                "rows": row_count,
                "columns": col_count,
                "size_bytes": path.stat().st_size,
            }
        )
    return pd.DataFrame(rows)


def build_figure_manifest() -> pd.DataFrame:
    rows = []
    for path in sorted((REPO_ROOT / "paper_figures").glob("*/*")):
        if not path.is_file() or path.suffix.lower() not in {".png", ".pdf"}:
            continue
        rows.append(
            {
                "category": path.parent.name,
                "file": path.name,
                "path": str(path.relative_to(REPO_ROOT)),
                "format": path.suffix.lower().lstrip("."),
                "size_bytes": path.stat().st_size,
            }
        )
    return pd.DataFrame(rows)


def build_result_tables() -> dict[str, pd.DataFrame]:
    tables = copy_result_sources()
    final = tables.get("final_point_metrics", pd.DataFrame())
    if not final.empty:
        cols = [
            "label",
            "scope",
            "selection",
            "model",
            "strategy",
            "threshold",
            "n",
            "positives",
            "negatives",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "avg_precision",
            "brier",
            "ece",
            "tn",
            "fp",
            "fn",
            "tp",
        ]
        tables["final_metrics_compact"] = final[[c for c in cols if c in final.columns]].copy()
    agents = tables.get("agent_oof_metrics", pd.DataFrame())
    if not agents.empty and "auc" in agents.columns:
        tables["agent_metric_ranking"] = agents.sort_values(["auc", "f1"], ascending=False).reset_index(drop=True)
    tables["case_study_output_manifest"] = build_case_study_manifest()
    tables["generated_figure_manifest"] = build_figure_manifest()
    return tables


def write_manifest_readme(folder: Path, title: str, descriptions: dict[str, str]) -> None:
    rows = []
    for path in sorted(folder.glob("*.csv")):
        row_count, col_count = csv_shape(path)
        rows.append(
            {
                "file": path.name,
                "rows": row_count,
                "columns": col_count,
                "description": descriptions.get(path.stem, ""),
            }
        )
    df = pd.DataFrame(rows)
    lines = [f"# {title}", "", "CSV tables generated for manuscript writing.", "", markdown_table(df, max_rows=200)]
    (folder / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {folder.relative_to(REPO_ROOT)}/README.md")


def main() -> None:
    ensure_dirs()
    input_tables = build_input_tables()
    result_tables = build_result_tables()

    input_descriptions = {
        "dataset_file_inventory": "Raw, processed, and model-input file metadata with hashes.",
        "processed_phase_summary": "Phase-level row/column/missingness summary.",
        "mission_class_distribution": "Mission-level supervised class counts.",
        "phase3_feature_schema": "Column-level schema and numeric summaries for phase3_final.csv.",
        "phase3_feature_family_summary": "Feature-family counts and missingness.",
        "meta_dataset_feature_schema": "Column-level schema for pipeline_2 meta dataset.",
        "lightcurve_coverage_by_mission": "Local light-curve coverage by mission.",
        "external_diagnostic_availability_summary": "Local diagnostic product availability by mission.",
        "candidate_scoring_readiness": "Raw candidate-like row readiness for scoring.",
        "external_candidate_inventory": "Raw external catalog disposition counts.",
    }
    result_descriptions = {
        "final_selected_metrics": "Selected final mission/objective metrics from comprehensive run.",
        "final_point_metrics": "Point metrics recomputed from final OOF/routed predictions.",
        "final_metrics_compact": "Compact final metrics table for paper results section.",
        "final_eval_predictions": "Long-form final prediction rows.",
        "bootstrap_metric_ci": "Bootstrap metric confidence intervals.",
        "paired_delta_ci": "Paired bootstrap delta confidence intervals.",
        "agent_oof_metrics": "Specialist-agent OOF metrics.",
        "agent_metric_ranking": "Agents sorted by AUC/F1.",
        "mission_specific_metrics": "Mission-specific meta-model metrics.",
        "mission_router_metrics": "Routed final metrics.",
        "dataset_summary_by_mission": "Mission-level rows and class balance used by final study.",
        "calibration_metrics": "Calibration metric table.",
        "best_calibration_by_label": "Best calibration policy per final operating point.",
        "reliability_curve": "Reliability-curve bin statistics.",
        "error_type_summary": "TP/TN/FP/FN counts by operating point.",
        "error_taxonomy_counts": "Detailed taxonomy counts for final prediction rows.",
        "error_risk_factor_rates": "Risk-factor rates within error groups.",
        "kepler_dv_group_benchmark": "Kepler DV/Robovetter feature-boundary benchmark.",
        "kepler_dv_feature_boundary": "Kepler diagnostic feature groups and runtime/audit policy.",
        "explainability_agent_group_importance": "Grouped surrogate importance for the final routed score.",
        "explainability_surrogate_feature_importance": "Feature-level surrogate importance for the final routed score.",
        "domain_adaptation_lomo": "Leave-one-mission-out domain adaptation metrics.",
        "domain_shift_features": "Top population-shift features by held-out mission.",
        "candidate_scoring_readiness": "External candidate scoring readiness.",
        "external_candidate_inventory": "Raw external candidate disposition inventory.",
        "reproducibility_summary": "Dataset hash, artifact, runtime-log, and size counts.",
        "case_study_output_manifest": "All immediate case-study result artifacts.",
        "generated_figure_manifest": "All generated figure files.",
    }

    for name, df in input_tables.items():
        write_csv(df, INPUTS / f"{name}.csv")
    for name, df in result_tables.items():
        write_csv(df, RESULTS / f"{name}.csv")

    write_manifest_readme(INPUTS, "Paper Inputs", input_descriptions)
    write_manifest_readme(RESULTS, "Paper Results", result_descriptions)
    write_md(
        INPUTS / "inputs_numeric_index.md",
        "Paper Input Numeric Index",
        [
            ("Dataset File Inventory", input_tables.get("dataset_file_inventory", pd.DataFrame()), 40),
            ("Processed Phase Summary", input_tables.get("processed_phase_summary", pd.DataFrame()), 20),
            ("Mission Class Distribution", input_tables.get("mission_class_distribution", pd.DataFrame()), 20),
            ("Phase3 Feature Family Summary", input_tables.get("phase3_feature_family_summary", pd.DataFrame()), 40),
            ("Light-Curve Coverage", input_tables.get("lightcurve_coverage_by_mission", pd.DataFrame()), 20),
            ("External Diagnostic Availability", input_tables.get("external_diagnostic_availability_summary", pd.DataFrame()), 20),
            ("Candidate Scoring Readiness", input_tables.get("candidate_scoring_readiness", pd.DataFrame()), 20),
        ],
    )
    write_md(
        RESULTS / "results_numeric_index.md",
        "Paper Results Numeric Index",
        [
            ("Final Metrics Compact", result_tables.get("final_metrics_compact", pd.DataFrame()), 30),
            ("Agent Metric Ranking", result_tables.get("agent_metric_ranking", pd.DataFrame()), 20),
            ("Bootstrap Metric CI", result_tables.get("bootstrap_metric_ci", pd.DataFrame()), 40),
            ("Paired Delta CI", result_tables.get("paired_delta_ci", pd.DataFrame()), 40),
            ("Error Type Summary", result_tables.get("error_type_summary", pd.DataFrame()), 40),
            ("Domain Adaptation LOMO", result_tables.get("domain_adaptation_lomo", pd.DataFrame()), 20),
        ],
    )

    top = [
        "# Paper Materials",
        "",
        "Generated manuscript support tables.",
        "",
        "- `inputs/`: dataset files, schemas, feature families, diagnostic availability, and candidate inventory.",
        "- `results/`: final metrics, confidence intervals, agent metrics, ablations, diagnostics, and figure manifest.",
        "",
        "Regenerate:",
        "",
        "```bash",
        "python3.12 paper_materials/scripts/build_paper_materials.py",
        "```",
    ]
    (OUT_ROOT / "README.md").write_text("\n".join(top) + "\n", encoding="utf-8")
    print(f"wrote {OUT_ROOT.relative_to(REPO_ROOT)}/README.md")


if __name__ == "__main__":
    main()
