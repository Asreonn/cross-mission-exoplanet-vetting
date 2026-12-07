#!/usr/bin/env python3.12
"""Data integrity manifest.

Records sha256, size and shape for every input and canonical-result CSV, so a
reproduction attempt can prove it started from the same bytes rather than
assuming it did.

Run:
    python3.12 scripts/build_data_manifest.py           # write data_manifest.csv
    python3.12 scripts/build_data_manifest.py --check   # verify against it
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "data_manifest.csv"

# Every file the headline numbers depend on, grouped by role.
TRACKED = {
    "raw": [
        "raw_data/kepler.csv",
        "raw_data/k2pandc.csv",
        "raw_data/tess.csv",
    ],
    "processed": [
        "processed_data/phase1_merged.csv",
        "processed_data/phase1_all_candidates.csv",
        "processed_data/phase2_cleaned.csv",
        "processed_data/phase2_enriched.csv",
        "processed_data/phase3_final.csv",
    ],
    "results": [
        "pipeline_2/results/meta_dataset_oof.csv",
        "pipeline_2/results/meta_model_oof_predictions.csv",
        "pipeline_2/results/meta_model_metrics.csv",
        "pipeline_2/results/meta_model_metrics_by_mission.csv",
        "pipeline_2/results/nested_cv_bootstrap.csv",
        "pipeline_2/results/holdout_split.csv",
        "pipeline_2/agents/agent_oof_summary.csv",
    ],
    "prospective": [
        "case_studies/case_27_prospective_triage/results/prospective_candidate_triage.csv",
        "case_studies/case_27_prospective_triage/results/label_staleness_check.csv",
    ],
    "decision_traces": [
        "case_studies/case_28_decision_traces/results/decision_traces_extended.csv",
        "case_studies/case_28_decision_traces/results/dissent_error_profile.csv",
        "case_studies/case_28_decision_traces/results/triage_signal_comparison.csv",
    ],
    "positioning": [
        "case_studies/case_30_literature_positioning/results/literature_reference.csv",
        "case_studies/case_30_literature_positioning/results/positioning_checks.csv",
        "case_studies/case_31_temporal_validation/results/temporal_validation_cases.csv",
    ],
    "tce_level": [
        "case_studies/case_32_tce_level/results/tce_oof_predictions.csv",
        "case_studies/case_32_tce_level/results/cascade_measured.csv",
        "case_studies/case_33_model_improvement/results/variant_comparison.csv",
        "case_studies/case_30_literature_positioning/results/comparison_matrix.csv",
    ],
    "mission_threshold": [
        "case_studies/case_29_mission_aware_threshold/results/threshold_policy_metrics.csv",
        "case_studies/case_29_mission_aware_threshold/results/gap_decomposition.csv",
        "case_studies/case_29_mission_aware_threshold/results/bootstrap_delta_f1.csv",
    ],
}


def sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe(relative: str, role: str) -> dict[str, object] | None:
    path = REPO_ROOT / relative
    if not path.exists():
        print(f"  ! missing {relative}")
        return None

    # A file that does not parse is recorded as unreadable rather than skipped:
    # a manifest that quietly omits a broken input is worse than no manifest.
    try:
        # The raw NASA exports carry a '#'-prefixed provenance header.
        frame = pd.read_csv(path, low_memory=False, comment="#")
        rows, cols, readable = len(frame), frame.shape[1], True
    except Exception as error:
        rows, cols, readable = -1, -1, False
        print(f"  ! UNREADABLE {relative}: {type(error).__name__}")

    return {
        "role": role,
        "path": relative,
        "readable": readable,
        "rows": rows,
        "cols": cols,
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def build() -> pd.DataFrame:
    rows = [
        entry
        for role, paths in TRACKED.items()
        for relative in paths
        if (entry := describe(relative, role)) is not None
    ]
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="verify files against the stored manifest"
    )
    args = parser.parse_args()

    current = build()

    if not args.check:
        current.to_csv(MANIFEST, index=False)
        print(f"\nwrote {MANIFEST.relative_to(REPO_ROOT)} ({len(current)} files)")
        return 0

    if not MANIFEST.exists():
        print(
            f"no manifest at {MANIFEST.relative_to(REPO_ROOT)} -- run without --check"
        )
        return 1

    stored = pd.read_csv(MANIFEST)
    merged = stored.merge(current, on="path", how="outer", suffixes=("_stored", "_now"))

    drifted = merged[merged["sha256_stored"] != merged["sha256_now"]]
    for _, row in drifted.iterrows():
        if pd.isna(row["sha256_now"]):
            print(f"  MISSING  {row['path']}")
        elif pd.isna(row["sha256_stored"]):
            print(f"  NEW      {row['path']}")
        else:
            print(
                f"  CHANGED  {row['path']}  "
                f"rows {row['rows_stored']:.0f} -> {row['rows_now']:.0f}"
            )

    if drifted.empty:
        print(f"\nOK: all {len(stored)} files match the manifest")
        return 0
    print(f"\nFAILED: {len(drifted)} file(s) differ from the manifest")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
