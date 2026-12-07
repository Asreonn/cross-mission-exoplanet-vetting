#!/usr/bin/env python3.12
"""Repository reproducibility and resource profile."""

from __future__ import annotations

import os
import platform
import re
import sys
from pathlib import Path

import pandas as pd

CASE_STUDIES = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CASE_STUDIES))

from research_extension_utils import REPO_ROOT, ensure_results, file_sha256, write_markdown_table  # noqa: E402


CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS = ensure_results(CASE_DIR)


def file_manifest(paths: list[Path]) -> pd.DataFrame:
    rows = []
    for path in paths:
        if not path.exists():
            continue
        rows.append(
            {
                "path": str(path.relative_to(REPO_ROOT)),
                "bytes": int(path.stat().st_size),
                "sha256": file_sha256(path),
            }
        )
    return pd.DataFrame(rows).sort_values("path")


def artifact_manifest() -> pd.DataFrame:
    patterns = ["case_studies/case_*/*/*.csv", "case_studies/case_*/*/*.json", "pipeline_2/**/*.csv", "paper_figures/**/*.png", "paper_figures/**/*.pdf"]
    rows = []
    for pattern in patterns:
        for path in REPO_ROOT.glob(pattern):
            if path.is_file():
                rows.append(
                    {
                        "path": str(path.relative_to(REPO_ROOT)),
                        "suffix": path.suffix,
                        "bytes": int(path.stat().st_size),
                        "mtime": pd.Timestamp(path.stat().st_mtime, unit="s").isoformat(),
                    }
                )
    return pd.DataFrame(rows).sort_values(["suffix", "path"])


def parse_runtime_logs() -> pd.DataFrame:
    rows = []
    for path in (REPO_ROOT / "case_studies").glob("*.log"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        starts = re.findall(r"\[(.*?)\] START.*?: (.*?) ->", text)
        oks = re.findall(r"\[(.*?)\] OK: (.*)", text)
        fails = re.findall(r"\[(.*?)\] FAIL: (.*)", text)
        rows.append(
            {
                "log": str(path.relative_to(REPO_ROOT)),
                "starts": len(starts),
                "oks": len(oks),
                "fails": len(fails),
                "bytes": path.stat().st_size,
            }
        )
    return pd.DataFrame(rows).sort_values("log") if rows else pd.DataFrame()


def main() -> None:
    dataset_paths = [
        REPO_ROOT / "processed_data" / "phase1_merged.csv",
        REPO_ROOT / "processed_data" / "phase2_cleaned.csv",
        REPO_ROOT / "processed_data" / "phase2_enriched.csv",
        REPO_ROOT / "processed_data" / "phase3_final.csv",
        REPO_ROOT / "pipeline_2" / "results" / "meta_dataset_oof.csv",
        REPO_ROOT / "case_studies" / "case_17_mission_specific_meta" / "results_comprehensive" / "final_comprehensive_results.csv",
    ]
    hashes = file_manifest(dataset_paths)
    hashes.to_csv(RESULTS / "dataset_hashes.csv", index=False)

    artifacts = artifact_manifest()
    artifacts.to_csv(RESULTS / "artifact_manifest.csv", index=False)

    runtimes = parse_runtime_logs()
    runtimes.to_csv(RESULTS / "case_runtime_log_summary.csv", index=False)

    env = pd.DataFrame(
        [
            {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "processor": platform.processor(),
                "cpu_count": os.cpu_count(),
                "cwd": str(REPO_ROOT),
            }
        ]
    )
    env.to_csv(RESULTS / "environment_summary.csv", index=False)

    summary = pd.DataFrame(
        [
            {"item": "dataset_hash_rows", "value": len(hashes)},
            {"item": "artifact_rows", "value": len(artifacts)},
            {"item": "runtime_log_rows", "value": len(runtimes)},
            {"item": "total_artifact_bytes", "value": int(artifacts["bytes"].sum()) if not artifacts.empty else 0},
        ]
    )
    summary.to_csv(RESULTS / "reproducibility_summary.csv", index=False)
    write_markdown_table(RESULTS / "reproducibility_resource_profile.md", "Case 25 Reproducibility Resource Profile", summary)
    print(f"Saved Case 25 results to {RESULTS}")


if __name__ == "__main__":
    main()
