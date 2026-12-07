#!/usr/bin/env python3
"""Main Model Dataset Builder.

Generates a training-ready dataset for the meta (main) model by combining:
  • Identifiers and labels from processed_data/phase3_final.csv
  • Probability outputs from all trained specialist agents
  • A binary density-plausibility flag derived from planet radius

The resulting CSV contains only these stacking features alongside the target label.
"""
from __future__ import annotations

import argparse
import importlib.util
import pickle
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
AGENTS_DIR = BASE_DIR / "agents"
PROCESSED_DATA_PATH = BASE_DIR / "processed_data" / "phase3_final.csv"
DEFAULT_OUTPUT_PATH = BASE_DIR / "mainModel" / "main_model_dataset.csv"

EARTH_DENSITY_G_CM3 = 5.514
MIN_PHYSICAL_DENSITY_G_CM3 = 0.1
MAX_PHYSICAL_DENSITY_G_CM3 = 30.0


def load_agent_configs() -> Dict[str, Dict[str, object]]:
    """Dynamically load AGENT_CONFIGS from agentTrain/train_agents.py."""
    config_path = BASE_DIR / "agentTrain" / "train_agents.py"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing training script: {config_path}")

    spec = importlib.util.spec_from_file_location("agent_train_config", config_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module spec from {config_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("agent_train_config", module)
    spec.loader.exec_module(module)

    if not hasattr(module, "AGENT_CONFIGS"):
        raise AttributeError("train_agents.py does not define AGENT_CONFIGS")

    return getattr(module, "AGENT_CONFIGS")


AGENT_CONFIGS = load_agent_configs()


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Build the main-model dataset for stacking with agent probabilities "
            "and a derived density plausibility flag."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output CSV path (default: mainModel/main_model_dataset.csv).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output file if present.",
    )
    return parser.parse_args()


def validate_repo_state() -> None:
    """Ensure required files and directories are present before processing."""
    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(f"Missing base dataset: {PROCESSED_DATA_PATH}")
    if not AGENTS_DIR.exists():
        raise FileNotFoundError(f"Missing agents directory: {AGENTS_DIR}")
    for agent_name in AGENT_CONFIGS:
        agent_dir = AGENTS_DIR / agent_name
        data_path = agent_dir / f"{agent_name}_data.csv"
        model_path = agent_dir / "models" / "lightgbm_model.pkl"
        if not data_path.exists():
            raise FileNotFoundError(f"Agent dataset not found: {data_path}")
        if not model_path.exists():
            raise FileNotFoundError(f"Agent model not found: {model_path}")


def estimate_mass_earth_radii(radius_re: float) -> float:
    """Approximate planet mass in Earth masses using Chen & Kipping 2016 relation."""
    if pd.isna(radius_re) or radius_re <= 0:
        return np.nan
    radius = float(radius_re)
    if radius < 1.23:
        return 0.9718 * radius ** 3.58  # Terran regime
    if radius < 14.26:
        return 1.436 * radius ** 1.70  # Neptunian regime
    if radius < 27.0:
        return 0.486 * radius ** 1.01  # Jovian regime
    return np.nan  # Outside calibrated range


def append_density_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute density estimates and plausibility flags from radius-derived mass."""
    mass_est = df["planet_radius"].apply(estimate_mass_earth_radii)
    radius_pow3 = df["planet_radius"].pow(3)
    density = (mass_est / radius_pow3) * EARTH_DENSITY_G_CM3
    density = density.replace([np.inf, -np.inf], np.nan)

    plausibility = pd.Series(pd.NA, index=df.index, dtype="Int64")
    valid_mask = density.notna()
    plausibility.loc[valid_mask] = (
        (
            (density[valid_mask] >= MIN_PHYSICAL_DENSITY_G_CM3)
            & (density[valid_mask] <= MAX_PHYSICAL_DENSITY_G_CM3)
        )
        .astype("int64")
    )

    df["planet_density_plausible"] = plausibility
    return df


def load_agent_prediction(agent_name: str, config: Dict[str, object]) -> pd.Series:
    """Load agent dataset and model, returning probability predictions."""
    agent_dir = AGENTS_DIR / agent_name
    data_path = agent_dir / f"{agent_name}_data.csv"
    model_path = agent_dir / "models" / "lightgbm_model.pkl"

    agent_df = pd.read_csv(data_path)
    features = config.get("features")
    if not isinstance(features, list):
        raise ValueError(f"Agent {agent_name} features are not defined correctly")

    missing = [col for col in features if col not in agent_df.columns]
    if missing:
        raise KeyError(f"Agent {agent_name} dataset missing columns: {missing}")

    with open(model_path, "rb") as handle:
        model = pickle.load(handle)

    feature_frame = agent_df[features].copy()
    if 'source_mission' in feature_frame.columns:
        feature_frame['source_mission'] = feature_frame['source_mission'].astype('category').cat.codes

    probabilities = model.predict_proba(feature_frame)[:, 1]

    return pd.Series(probabilities, name=f"{agent_name}_probability")


def add_agent_outputs(meta_df: pd.DataFrame) -> pd.DataFrame:
    """Augment meta_df with probability predictions from all agents."""
    for agent_name, config in AGENT_CONFIGS.items():
        print(f"Computing predictions for {agent_name}...")
        agent_probs = load_agent_prediction(agent_name, config)
        if len(agent_probs) != len(meta_df):
            raise ValueError(
                f"Agent {agent_name} predictions ({len(agent_probs)}) do not match base data ({len(meta_df)})"
            )
        meta_df[f"{agent_name}_probability"] = agent_probs.to_numpy()
    return meta_df


def reconcile_row_order(base_df: pd.DataFrame) -> None:
    """Ensure that agent datasets align row-wise with the base dataset."""
    for agent_name in AGENT_CONFIGS:
        agent_path = AGENTS_DIR / agent_name / f"{agent_name}_data.csv"
        agent_df = pd.read_csv(agent_path, usecols=["host_star_id"])
        if not base_df["host_star_id"].equals(agent_df["host_star_id"]):
            raise ValueError(
                f"Mismatch detected between base data and {agent_name} ordering; rerun manage_agents.py"
            )


def main() -> None:
    args = parse_args()
    output_path = args.output if args.output.is_absolute() else (BASE_DIR / args.output)

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists at {output_path}. Use --overwrite to replace it."
        )

    print("Validating repository state...")
    validate_repo_state()

    print("Loading base dataset...")
    base_df = pd.read_csv(
        PROCESSED_DATA_PATH,
        usecols=['host_star_id', 'planet_radius', 'target']
    )
    reconcile_row_order(base_df)

    print("Appending agent outputs...")
    meta_df = add_agent_outputs(base_df.copy())

    print("Deriving density-based features...")
    meta_df = append_density_features(meta_df)

    probability_columns = [
        f"{agent_name}_probability"
        for agent_name in AGENT_CONFIGS
    ]

    final_columns = ['host_star_id', 'target', *probability_columns, 'planet_density_plausible']
    meta_df = meta_df[final_columns].copy()
    meta_df['planet_density_plausible'] = meta_df['planet_density_plausible'].astype('Int8')

    meta_df.to_csv(output_path, index=False)

    print("\n✅ Main model dataset written to:")
    print(f"   {output_path}")
    print("Columns included:")
    for col in final_columns:
        print(f"   • {col}")


if __name__ == "__main__":
    main()
