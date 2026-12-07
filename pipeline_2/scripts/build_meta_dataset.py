#!/usr/bin/env python3.12
"""Build Pipeline 2 meta datasets from OOF and full agent predictions."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from config import (
    AGENT_CONFIGS,
    EXCLUDED_LABEL_ADJACENT_FEATURES,
    PIPELINE_AGENTS_DIR,
    PIPELINE_DISABLED_AGENTS,
    PIPELINE_RESULTS_DIR,
    PROCESSED_DATA_PATH,
    RAW_CATALOG_META_FEATURES,
)
from feature_engineering import (
    AGENT_DOMAIN_EVIDENCE_FEATURES,
    META_ENGINEERED_FEATURES,
    PREDICTION_EVIDENCE_SUFFIXES,
    SYSTEM_CONTEXT_FEATURES,
    add_agent_domain_evidence_features,
    add_engineered_features,
    add_prediction_evidence_features,
    add_system_context_features,
)


def is_external_prediction_agent(agent_name: str) -> bool:
    return bool(AGENT_CONFIGS[agent_name].get("external_predictions", False))


def load_prediction(agent_name: str, prediction_kind: str) -> pd.DataFrame | None:
    filename = "oof_predictions.csv" if prediction_kind == "oof" else "full_model_predictions.csv"
    suffix = "oof_probability" if prediction_kind == "oof" else "full_probability"
    path = PIPELINE_AGENTS_DIR / agent_name / "results" / filename
    if not path.exists():
        if is_external_prediction_agent(agent_name):
            print(
                f"Skipping optional external {prediction_kind} predictions for {agent_name}: {path}",
                flush=True,
            )
            return None
        raise FileNotFoundError(f"Missing {prediction_kind} predictions for {agent_name}: {path}")
    df = pd.read_csv(path)
    expected_col = f"{agent_name}_{suffix}"
    if expected_col not in df.columns:
        raise ValueError(f"Missing expected prediction column {expected_col} in {path}")
    if is_external_prediction_agent(agent_name):
        expected_rows = len(pd.read_csv(PROCESSED_DATA_PATH, usecols=["target"]))
        actual_rows = df["row_index"].nunique()
        if actual_rows < expected_rows:
            print(
                f"Skipping incomplete external {prediction_kind} predictions for {agent_name}: "
                f"{actual_rows}/{expected_rows} rows in {path}",
                flush=True,
            )
            return None
    extra_cols = [
        col
        for col in AGENT_CONFIGS[agent_name].get("extra_prediction_features", [])
        if col in df.columns
    ]
    return df[["row_index", expected_col, *extra_cols]].copy()


def build_dataset(prediction_kind: str, selected_agents: list[str]) -> tuple[pd.DataFrame, list[str], list[str]]:
    base = pd.read_csv(PROCESSED_DATA_PATH).reset_index(names="row_index")
    base = add_system_context_features(
        add_agent_domain_evidence_features(add_engineered_features(base))
    )

    # The meta-model sees the raw catalog measurements as well as the agent scores and the
    # engineered derivatives. That makes its input a strict superset of the flat baseline's,
    # so the baseline cannot win by reading a column the stack never gets -- the comparison in
    # section 4.2 is then about what the agent decomposition adds, not about feature access.
    base_feature_cols = [
        col
        for col in [
            *RAW_CATALOG_META_FEATURES,
            *META_ENGINEERED_FEATURES,
            *SYSTEM_CONTEXT_FEATURES,
            *AGENT_DOMAIN_EVIDENCE_FEATURES,
        ]
        if col in base.columns
    ]
    banned = set(EXCLUDED_LABEL_ADJACENT_FEATURES) & set(base_feature_cols)
    if banned:
        raise ValueError(f"Label-adjacent features reached the meta input: {sorted(banned)}")
    output = base[["row_index", "host_star_id", "source_mission", "target", *base_feature_cols]].copy()
    included_agents: list[str] = []
    skipped_agents: list[str] = []
    for agent_name in selected_agents:
        preds = load_prediction(agent_name, prediction_kind)
        if preds is None:
            skipped_agents.append(agent_name)
            continue
        output = output.merge(preds, on="row_index", how="left", validate="one_to_one")
        included_agents.append(agent_name)

    output = add_prediction_evidence_features(output)
    non_numeric_columns = {"row_index", "host_star_id", "source_mission", "target"}
    for column in output.columns:
        if column not in non_numeric_columns:
            output[column] = (
                pd.to_numeric(output[column], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .fillna(-1.0)
            )

    missing_counts = output.isna().sum()
    if missing_counts.any():
        raise ValueError(f"Meta dataset contains missing values: {missing_counts[missing_counts > 0].to_dict()}")
    return output, included_agents, skipped_agents


def parse_agents(raw_value: str | None) -> list[str]:
    if not raw_value or raw_value == "all":
        return [agent for agent in AGENT_CONFIGS if agent not in PIPELINE_DISABLED_AGENTS]
    requested = [item.strip() for item in raw_value.split(",") if item.strip()]
    unknown = sorted(set(requested) - set(AGENT_CONFIGS))
    if unknown:
        raise ValueError(f"Unknown agents: {unknown}")
    disabled = sorted(set(requested) & PIPELINE_DISABLED_AGENTS)
    if disabled:
        raise ValueError(f"Disabled Pipeline 2 agents requested: {disabled}")
    return requested


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", default="all")
    args = parser.parse_args()

    selected_agents = parse_agents(args.agents)
    PIPELINE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    oof_df, oof_agents, oof_skipped = build_dataset("oof", selected_agents)
    full_df, full_agents, full_skipped = build_dataset("full", selected_agents)
    included_agents = [agent for agent in selected_agents if agent in set(oof_agents) & set(full_agents)]
    skipped_agents = sorted(set(oof_skipped + full_skipped))
    oof_path = PIPELINE_RESULTS_DIR / "meta_dataset_oof.csv"
    full_path = PIPELINE_RESULTS_DIR / "meta_dataset_full_predictions.csv"
    schema_path = PIPELINE_RESULTS_DIR / "meta_dataset_schema.json"

    oof_df.to_csv(oof_path, index=False)
    full_df.to_csv(full_path, index=False)

    schema = {
        "training_dataset": str(oof_path),
        "runtime_prediction_dataset": str(full_path),
        "requested_agents": selected_agents,
        "agents": included_agents,
        "disabled_agents": sorted(PIPELINE_DISABLED_AGENTS),
        "skipped_optional_agents": skipped_agents,
        "oof_prediction_columns": [f"{agent}_oof_probability" for agent in included_agents],
        "full_prediction_columns": [f"{agent}_full_probability" for agent in included_agents],
        "engineered_feature_columns": [col for col in META_ENGINEERED_FEATURES if col in oof_df.columns],
        "system_context_columns": [col for col in SYSTEM_CONTEXT_FEATURES if col in oof_df.columns],
        "domain_evidence_columns": [col for col in AGENT_DOMAIN_EVIDENCE_FEATURES if col in oof_df.columns],
        "external_prediction_feature_columns": [
            col
            for agent in included_agents
            for col in AGENT_CONFIGS[agent].get("extra_prediction_features", [])
            if col in oof_df.columns
        ],
        "oof_prediction_evidence_columns": [
            col
            for col in oof_df.columns
            if any(col.endswith(suffix) for suffix in PREDICTION_EVIDENCE_SUFFIXES)
        ],
        "non_model_columns": ["row_index", "host_star_id", "source_mission", "target"],
        "raw_catalog_columns": RAW_CATALOG_META_FEATURES,
        "label_adjacent_excluded": EXCLUDED_LABEL_ADJACENT_FEATURES,
        "density_feature": "planet_density_plausible",
        "warning": (
            "Use OOF dataset for validation metrics; full predictions are runtime-style only. "
            "Optional external agents are included only when both OOF and full prediction CSVs exist."
        ),
    }
    schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")

    print(f"Saved OOF meta dataset: {oof_path}")
    print(f"Saved full-prediction meta dataset: {full_path}")
    print(f"Saved schema: {schema_path}")


if __name__ == "__main__":
    main()
