#!/usr/bin/env python3.12
"""External candidate inventory and scoring-readiness audit."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

CASE_STUDIES = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CASE_STUDIES))

from research_extension_utils import PHASE3, REPO_ROOT, ensure_results, write_markdown_table  # noqa: E402


CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS = ensure_results(CASE_DIR)

CATALOGS = {
    "Kepler": REPO_ROOT / "raw_data" / "kepler.csv",
    "K2": REPO_ROOT / "raw_data" / "k2pandc.csv",
    "TESS": REPO_ROOT / "raw_data" / "tess.csv",
}


def read_catalog(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, comment="#", low_memory=False)
    except Exception:
        return pd.DataFrame()


def find_col(df: pd.DataFrame, names: list[str]) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lower:
            return lower[name.lower()]
    for c in df.columns:
        cl = c.lower()
        if any(name.lower() in cl for name in names):
            return c
    return None


def candidate_mask(values: pd.Series) -> pd.Series:
    text = values.astype(str).str.upper()
    return text.str.contains("CANDIDATE|PC|PLANET CANDIDATE|UNCONFIRMED", regex=True, na=False)


def main() -> None:
    phase3 = pd.read_csv(PHASE3)
    inventory_rows = []
    sample_rows = []
    readiness_rows = []

    for mission, path in CATALOGS.items():
        df = read_catalog(path)
        if df.empty:
            readiness_rows.append({"mission": mission, "catalog_path": str(path), "status": "unreadable_or_missing"})
            continue
        disp_col = find_col(df, ["disposition", "koi_disposition", "tfopwg_disp", "toi_disposition"])
        id_col = find_col(df, ["kepid", "tic_id", "tid", "epic_hostname", "hostname", "pl_name"])
        period_col = find_col(df, ["period", "koi_period", "pl_orbper"])
        radius_col = find_col(df, ["planet_radius", "koi_prad", "pl_rade"])
        depth_col = find_col(df, ["depth", "koi_depth", "pl_trandep"])

        if disp_col is None:
            counts = pd.DataFrame({"disposition": ["unknown"], "count": [len(df)]})
            candidates = df.iloc[0:0].copy()
        else:
            counts = df[disp_col].astype(str).value_counts(dropna=False).rename_axis("disposition").reset_index(name="count")
            candidates = df[candidate_mask(df[disp_col])].copy()
        counts.insert(0, "mission", mission)
        inventory_rows.append(counts)

        if not candidates.empty:
            keep = [c for c in [id_col, disp_col, period_col, radius_col, depth_col] if c is not None]
            sample = candidates[keep].head(100).copy()
            sample.insert(0, "mission", mission)
            sample_rows.append(sample)

        current_rows = int((phase3["source_mission"] == mission).sum())
        readiness_rows.append(
            {
                "mission": mission,
                "catalog_path": str(path.relative_to(REPO_ROOT)),
                "raw_rows": int(len(df)),
                "current_supervised_rows": current_rows,
                "candidate_like_rows": int(len(candidates)),
                "disposition_column": disp_col or "",
                "id_column": id_col or "",
                "period_column": period_col or "",
                "radius_column": radius_col or "",
                "depth_column": depth_col or "",
                "can_score_without_feature_rebuild": False,
                "reason": "Raw candidate rows must pass the same phase1/phase2/phase3 feature builder before final model scoring.",
            }
        )

    inventory = pd.concat(inventory_rows, ignore_index=True) if inventory_rows else pd.DataFrame()
    inventory.to_csv(RESULTS / "external_candidate_inventory.csv", index=False)
    if sample_rows:
        pd.concat(sample_rows, ignore_index=True, sort=False).to_csv(RESULTS / "external_candidate_samples.csv", index=False)
    readiness = pd.DataFrame(readiness_rows)
    readiness.to_csv(RESULTS / "candidate_scoring_readiness.csv", index=False)
    write_markdown_table(RESULTS / "external_candidate_ranking_summary.md", "Case 24 External Candidate Ranking Readiness", readiness)
    print(f"Saved Case 24 results to {RESULTS}")


if __name__ == "__main__":
    main()
