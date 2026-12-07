#!/usr/bin/env python3.12
"""Offline audit for label-proximity, mission bias, and shortcut features."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import OrdinalEncoder


RISK_TERMS = {
    "high": ["target", "disposition", "confirmed", "false_positive"],
    "moderate": ["fp_flag", "available", "source_mission", "mission"],
}


def find_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "processed_data" / "phase3_final.csv").is_file():
            return parent
    raise RuntimeError("Repository root could not be located.")


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    text_df = df.copy()
    for col in text_df.columns:
        if pd.api.types.is_float_dtype(text_df[col]):
            text_df[col] = text_df[col].map(lambda value: f"{value:.4f}")
    headers = [str(col) for col in text_df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in text_df.astype(str).itertuples(index=False, name=None):
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def feature_family(feature: str) -> str:
    lowered = feature.lower()
    for term in RISK_TERMS["high"]:
        if term in lowered:
            return "excluded_label_proxy"
    for term in RISK_TERMS["moderate"]:
        if term in lowered:
            return "audit_sensitive"
    if any(term in lowered for term in ["radius", "temp", "mass", "density", "period", "depth", "snr"]):
        return "physical_or_observational"
    return "catalog_feature"


def single_feature_auc(series: pd.Series, y: pd.Series) -> float:
    valid = series.notna() & y.notna()
    if valid.sum() < 20:
        return np.nan
    x = series.loc[valid]
    y_valid = y.loc[valid]
    if y_valid.nunique() < 2 or x.nunique(dropna=True) < 2:
        return np.nan

    if x.dtype == "object":
        encoded = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit_transform(
            x.astype(str).to_frame()
        )[:, 0]
    else:
        encoded = pd.to_numeric(x, errors="coerce").to_numpy()
        fill_value = np.nanmedian(encoded)
        encoded = np.nan_to_num(encoded, nan=fill_value)

    auc = roc_auc_score(y_valid, encoded)
    return float(max(auc, 1.0 - auc))


def write_summary(
    feature_audit: pd.DataFrame,
    mission_distribution: pd.DataFrame,
    output_path: Path,
) -> None:
    high_risk = feature_audit[
        (feature_audit["label_proximity_auc"] >= 0.90)
        | (feature_audit["feature_family"].isin(["excluded_label_proxy", "audit_sensitive"]))
    ].head(30)
    lines = [
        "# Case 05 No-Leakage Audit Summary",
        "",
        "This is an offline scientific audit. These scores must not be used as runtime decision-agent outputs.",
        "",
        "## Highest-Risk Features",
        "",
        markdown_table(
            high_risk[
                [
                    "feature",
                    "feature_family",
                    "label_proximity_auc",
                    "mutual_information",
                    "missing_rate",
                    "unique_values",
                ]
            ]
        ),
        "",
        "## Mission Target Distribution",
        "",
        markdown_table(mission_distribution),
        "",
        "## Interpretation",
        "",
        "- `label_proximity_auc` near 1.0 means a single feature almost separates confirmed and false-positive labels.",
        "- `fp_flag_*`, `source_mission`, and availability flags require careful treatment in scientific claims.",
        "- Leakage audit is evidence for methodological rigor, not an inference branch for unlabeled candidates.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    repo_root = find_repo_root()
    results_dir = repo_root / "case_studies" / "case_05_no_leakage_audit" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(repo_root / "processed_data" / "phase3_final.csv", low_memory=False)
    if "target" not in df.columns:
        raise ValueError("processed_data/phase3_final.csv must contain a target column.")

    y = df["target"].astype(int)
    feature_cols = [col for col in df.columns if col not in {"target", "host_star_id"}]

    encoded = df[feature_cols].copy()
    for col in encoded.columns:
        if encoded[col].dtype == "object":
            encoded[col] = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit_transform(
                encoded[col].astype(str).to_frame()
            )[:, 0]
        else:
            encoded[col] = pd.to_numeric(encoded[col], errors="coerce")
            encoded[col] = encoded[col].fillna(encoded[col].median())
    mi = mutual_info_classif(encoded, y, discrete_features="auto", random_state=42)
    mi_lookup = dict(zip(feature_cols, mi))

    rows = []
    for feature in feature_cols:
        rows.append(
            {
                "feature": feature,
                "feature_family": feature_family(feature),
                "label_proximity_auc": single_feature_auc(df[feature], y),
                "mutual_information": float(mi_lookup.get(feature, np.nan)),
                "missing_rate": float(df[feature].isna().mean()),
                "unique_values": int(df[feature].nunique(dropna=True)),
            }
        )
    feature_audit = pd.DataFrame(rows).sort_values(
        ["label_proximity_auc", "mutual_information"],
        ascending=[False, False],
    )

    mission_distribution = (
        df.groupby("source_mission")["target"]
        .agg(total="count", confirmed="sum", confirmed_rate="mean")
        .reset_index()
    )
    mission_distribution["false_positive"] = mission_distribution["total"] - mission_distribution["confirmed"]
    mission_distribution = mission_distribution[
        ["source_mission", "total", "confirmed", "false_positive", "confirmed_rate"]
    ]

    feature_path = results_dir / "feature_label_proximity.csv"
    mission_path = results_dir / "mission_target_distribution.csv"
    summary_path = results_dir / "leakage_audit_summary.md"
    config_path = results_dir / "leakage_audit_config.json"

    feature_audit.to_csv(feature_path, index=False)
    mission_distribution.to_csv(mission_path, index=False)
    write_summary(feature_audit, mission_distribution, summary_path)
    config_path.write_text(
        json.dumps(
            {
                "python": "python3.12",
                "runtime_agent": False,
                "purpose": "offline scientific audit only",
                "input": "processed_data/phase3_final.csv",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Saved feature audit: {feature_path}")
    print(f"Saved mission distribution: {mission_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
