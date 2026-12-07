#!/usr/bin/env python3
"""Refit the selected rank blend and score the frozen, unlabeled TESS cohort."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments"))
import nested_v3_rank_blend as nested  # noqa: E402
from run_temporal_validation import (  # noqa: E402
    RESULTS,
    attach_later_verdicts,
    bootstrap_auc,
    enrich,
    load_snapshot_candidates,
    standardize,
)

GROUP = "physical_host_group_id"


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    return nested.add_system_context_features(
        nested.add_agent_domain_evidence_features(nested.add_engineered_features(frame))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    training = pd.read_csv(nested.PROCESSED_DATA_PATH, dtype={"host_star_id": str})
    groups = pd.read_csv(nested.PHYSICAL_HOST_CSV, dtype={"host_star_id": str})
    training = training.merge(
        groups[["source_mission", "host_star_id", GROUP]],
        on=["source_mission", "host_star_id"], how="left", validate="many_to_one",
    )
    if training[GROUP].isna().any():
        raise ValueError("Missing physical host IDs in training")

    snapshot = load_snapshot_candidates()
    if snapshot["toi"].duplicated().any() or snapshot["tid"].isna().any():
        raise ValueError("Unlabeled TESS snapshot has ambiguous candidate identities")
    candidate_rows = enrich(standardize({"TESS": snapshot}))
    if len(candidate_rows) != len(snapshot):
        raise ValueError("Standardization changed the candidate alignment")
    candidates = candidate_rows.reindex(columns=training.columns)
    candidates["host_star_id"] = candidates["host_star_id"].astype(str)

    # Compute within-host context independently for the labeled and unlabeled cohorts.
    features = pd.concat([add_features(training), add_features(candidates)], ignore_index=True)
    features.index.name = "row_index"
    features = features.reset_index()

    schema = json.loads(nested.SCHEMA_PATH.read_text())
    reused = [
        column
        for key in ("raw_catalog_columns", "engineered_feature_columns", "system_context_columns",
                    "domain_evidence_columns")
        for column in schema[key]
    ]
    train_idx = np.arange(len(training))
    test_idx = np.arange(len(training), len(features))
    archived = pd.read_csv(nested.META_PATH, dtype={"host_star_id": str})
    np.testing.assert_array_equal(training["target"], archived["target"])
    np.testing.assert_array_equal(training["host_star_id"], archived["host_star_id"])
    np.testing.assert_allclose(nested._as_model_frame(features.loc[train_idx, reused]).to_numpy(float),
                               archived[reused].to_numpy(float), rtol=1e-9, atol=1e-9,
                               equal_nan=True)
    meta = features[["row_index", "host_star_id", "source_mission"]].join(
        nested._as_model_frame(features[reused])
    )

    y_train = training["target"].to_numpy(dtype=int)
    group_ids = training[GROUP].astype(str).to_numpy()
    train_probs, test_probs = nested.nested_agent_probabilities(
        nested.AGENT_CONFIGS, features, train_idx, test_idx, args.seed, group_col=GROUP,
    )
    x_train, x_test, depth_train, depth_test = (
        nested._as_model_frame(frame)
        for frame in nested.prepare_matrices(meta, reused, train_idx, test_idx, train_probs, test_probs)
    )
    branch_a = nested.fit_predict_branch_a(args.seed, x_train, y_train, x_test)
    branch_b = nested.fit_predict_branch_b(args.seed, x_train, depth_train, y_train, group_ids, depth_test)
    scores = 0.5 * (nested.percentile_rank(branch_a) + nested.percentile_rank(branch_b))

    scored = snapshot[["toi", "tid"]].reset_index(drop=True).copy()
    scored["planet_score"] = scores
    known_tics = training.loc[training["source_mission"] == "TESS", "host_star_id"]
    scored["training_tic_overlap"] = candidates["host_star_id"].isin(known_tics).to_numpy()
    graded = attach_later_verdicts(scored)
    if graded["toi"].duplicated().any():
        raise ValueError("Later verdict file contains duplicate adjudications")
    metrics = {
        "seed": args.seed,
        "n_labeled_training": len(training),
        "n_snapshot_candidates_scored": len(scored),
        "adjudicated": summarize(graded),
        "adjudicated_new_tic": summarize(graded.loc[~graded["training_tic_overlap"]]),
        "interpretation": (
            "Single-seed temporal transfer check on a selectively adjudicated subset. "
            "Scores are ranked within the entire frozen PC batch before attaching later verdicts. "
            "The new-TIC subset excludes TESS catalog overlaps with training. Cross-mission "
            "physical-host separation was not tested for this subset."
        ),
    }
    graded.to_csv(RESULTS / "nested_rank_blend_temporal_scores.csv", index=False)
    rendered = json.dumps(metrics, indent=2) + "\n"
    (RESULTS / "nested_rank_blend_temporal_summary.json").write_text(rendered)
    print(rendered)


def summarize(graded: pd.DataFrame) -> dict:
    from sklearn.metrics import average_precision_score

    y = graded["outcome"].to_numpy()
    score = graded["planet_score"].to_numpy()
    auc, low, high = bootstrap_auc(y, score)
    return {
        "n": len(y),
        "planets": int(y.sum()),
        "false_positives": int((y == 0).sum()),
        "roc_auc": auc,
        "roc_auc_ci_row_bootstrap": [low, high],
        "average_precision": float(average_precision_score(y, score)),
    }


if __name__ == "__main__":
    main()
