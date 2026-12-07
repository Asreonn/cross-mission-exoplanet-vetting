#!/usr/bin/env python3.12
"""Structured false-positive and false-negative taxonomy for final models."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

CASE_STUDIES = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CASE_STUDIES))

from research_extension_utils import META_DATASET, ensure_results, final_eval_predictions, write_markdown_table  # noqa: E402


CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS = ensure_results(CASE_DIR)


def safe_cut(series: pd.Series, bins: list[float], labels: list[str]) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return pd.cut(values, bins=bins, labels=labels, include_lowest=True).astype("object").fillna("missing")


def add_taxonomy_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["error_type"] = np.select(
        [
            (out["target"] == 0) & (out["prediction"] == 1),
            (out["target"] == 1) & (out["prediction"] == 0),
            (out["target"] == 1) & (out["prediction"] == 1),
            (out["target"] == 0) & (out["prediction"] == 0),
        ],
        ["FP", "FN", "TP", "TN"],
        default="unknown",
    )
    out["period_bin"] = safe_cut(out.get("period", pd.Series(index=out.index)), [0, 1, 10, 100, np.inf], ["<1d", "1-10d", "10-100d", ">=100d"])
    out["radius_bin"] = safe_cut(
        out.get("planet_radius", pd.Series(index=out.index)),
        [0, 1.6, 4, 8, np.inf],
        ["earth/sub-earth", "super-earth/sub-neptune", "neptune", "giant"],
    )
    out["snr_bin"] = safe_cut(out.get("snr", pd.Series(index=out.index)), [0, 10, 20, 50, np.inf], ["<10", "10-20", "20-50", ">=50"])
    out["confidence_margin"] = np.abs(pd.to_numeric(out["score"], errors="coerce") - pd.to_numeric(out["threshold"], errors="coerce").fillna(0.5))

    risk_specs = {
        # was ("fp_any_flag", ...) -- the Robovetter flags are no longer a system input,
        # so the catalog-side false-positive signal is now the physical grazing geometry.
        "catalog_grazing_risk": ("impact_grazing_risk", 0.5, "high"),
        "agent8_veto_risk": ("agent_8_false_positive_oof_veto_risk", 0.5, "high"),
        "agent8_lc_fp_risk": ("agent_8_lc_false_positive_risk", 0.5, "high"),
        "agent10_off_target": ("agent_10_off_target_risk", 0.5, "high"),
        "agent10_pixel_contamination": ("agent_10_pixel_contamination_score", 0.5, "high"),
        "agent9_secondary": ("agent_9_lc_secondary_to_primary", 0.25, "high"),
        "agent9_v_shape": ("agent_9_lc_v_shape_proxy", 1.4, "high"),
        "agent2_high_agent9_low": ("agent_2_9_photometry_transit_catalog_high_lc_low_oof_mismatch_risk", 0.3, "high"),
        "agent9_high_agent2_low": ("agent_2_9_photometry_transit_lc_high_catalog_low_oof_mismatch_risk", 0.3, "high"),
    }
    active = []
    for name, (col, threshold, direction) in risk_specs.items():
        if col not in out.columns:
            continue
        values = pd.to_numeric(out[col], errors="coerce").fillna(0)
        if direction == "high":
            out[name] = values >= threshold
        else:
            out[name] = values <= threshold
        active.append(name)
    out["risk_factor_count"] = out[active].sum(axis=1) if active else 0
    return out


def count_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    return (
        df.groupby(["label", "scope", "selection", "error_type", column], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["label", "error_type", "count"], ascending=[True, True, False])
    )


def main() -> None:
    predictions = final_eval_predictions()
    meta = pd.read_csv(META_DATASET)
    feature_cols = [c for c in meta.columns if c not in {"row_index", "target", "source_mission", "host_star_id"}]
    merged = predictions.merge(meta[["row_index", *feature_cols]], on="row_index", how="left", validate="many_to_one")
    enriched = add_taxonomy_columns(merged)
    enriched.to_csv(RESULTS / "final_predictions_with_error_taxonomy.csv", index=False)

    errors = enriched[enriched["error_type"].isin(["FP", "FN"])].copy()
    errors.to_csv(RESULTS / "final_error_rows.csv", index=False)

    tables = []
    for col in ["source_mission", "period_bin", "radius_bin", "snr_bin", "risk_factor_count"]:
        table = count_table(enriched, col)
        table.insert(0, "taxonomy", col)
        table = table.rename(columns={col: "category"})
        tables.append(table)
    taxonomy_counts = pd.concat(tables, ignore_index=True)
    taxonomy_counts.to_csv(RESULTS / "error_taxonomy_counts.csv", index=False)

    risk_cols = [c for c in enriched.columns if c.startswith("agent") or c == "catalog_grazing_risk"]
    risk_rows = []
    for (label, error_type), part in enriched.groupby(["label", "error_type"], sort=False):
        for col in risk_cols:
            if enriched[col].dropna().isin([True, False, 0, 1]).all():
                risk_rows.append({"label": label, "error_type": error_type, "risk": col, "rate": float(part[col].mean()), "n": int(len(part))})
    risk_summary = pd.DataFrame(risk_rows)
    risk_summary.to_csv(RESULTS / "error_risk_factor_rates.csv", index=False)

    high_conf = errors.sort_values(["label", "confidence_margin"], ascending=[True, False])
    high_conf.groupby("label", group_keys=False).head(25).to_csv(RESULTS / "high_confidence_errors.csv", index=False)

    summary = (
        enriched.groupby(["label", "error_type"], sort=False)
        .size()
        .reset_index(name="count")
        .pivot(index="label", columns="error_type", values="count")
        .fillna(0)
        .reset_index()
    )
    summary.to_csv(RESULTS / "error_type_summary.csv", index=False)
    write_markdown_table(RESULTS / "error_taxonomy_summary.md", "Case 20 Error Taxonomy", summary)
    print(f"Saved Case 20 results to {RESULTS}")


if __name__ == "__main__":
    main()
