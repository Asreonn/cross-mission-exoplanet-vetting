#!/usr/bin/env python3.12
"""Verify and document Agent 9 rows without CNN-ready light-curve views."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from download_agent9_light_curves import prefer_supported_products, require_lightkurve


def find_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "processed_data").is_dir() and (parent / "raw_data").is_dir():
            return parent
    raise RuntimeError("Repository root could not be located.")


def load_missing(repo_root: Path) -> pd.DataFrame:
    missing_path = repo_root / "raw_data" / "light_curves" / "phase3_rows_missing_agent9_view.csv"
    manifest_path = repo_root / "case_studies" / "case_08_transit_diagnostic_agent" / "results" / "agent9_manifest.csv"
    if not missing_path.exists():
        raise FileNotFoundError(f"Missing readiness file: {missing_path}")
    missing = pd.read_csv(missing_path)
    manifest = pd.read_csv(manifest_path)
    keep_cols = [
        "row_index",
        "candidate_name",
        "download_target",
        "period_days",
        "duration_hours",
        "epoch_time",
        "epoch_format",
        "campaign",
        "has_agent9_seed",
    ]
    merged = missing.merge(manifest[keep_cols], on="row_index", how="left", validate="one_to_one")
    return merged


def missing_seed_fields(row: pd.Series) -> list[str]:
    fields = []
    for column in ("download_target", "period_days", "duration_hours", "epoch_time"):
        value = row.get(column)
        if pd.isna(value) or str(value).strip() == "":
            fields.append(column)
    return fields


def classify_reason(row: pd.Series) -> str:
    fields = missing_seed_fields(row)
    if fields:
        return "missing_ephemeris_seed"
    return "no_supported_lightcurve_product"


def check_mast(row: pd.Series, lk) -> tuple[int | None, int | None, str]:
    target = str(row.get("download_target") or f"{row['source_mission']} {row['host_star_id']}").strip()
    mission = str(row["source_mission"])
    if mission == "K2" and not target.startswith("EPIC"):
        target = f"EPIC {row['host_star_id']}"
    if mission == "TESS" and not target.startswith("TIC"):
        target = f"TIC {row['host_star_id']}"
    if mission == "Kepler" and not target.startswith("KIC"):
        target = f"KIC {row['host_star_id']}"
    try:
        search = lk.search_lightcurve(target, mission=mission)
        supported = prefer_supported_products(search, mission, None)
        products: list[str] = []
        if len(search) and hasattr(search, "table"):
            table = search.table
            names = set(getattr(table, "colnames", []))
            for item in table[:5]:
                provenance = str(item["provenance_name"]) if "provenance_name" in names else "unknown"
                filename = str(item["productFilename"]) if "productFilename" in names else "unknown"
                products.append(f"{provenance}:{filename}")
        return len(search), len(supported), "; ".join(products)
    except Exception as exc:  # network/API diagnostics should not hide local reasons
        return None, None, f"{type(exc).__name__}: {exc}"


def write_markdown(path: Path, df: pd.DataFrame, check_mast: bool) -> None:
    total_rows = int(pd.read_csv(find_repo_root() / "processed_data" / "phase3_final.csv", usecols=["target"]).shape[0])
    downloaded = total_rows - len(df)
    lines = [
        "# Important Note: Agent 9 Light-Curve Dataset Exclusions",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Summary",
        "",
        f"- Phase 3 candidates: `{total_rows}`",
        f"- CNN-ready Agent 9 light-curve views: `{downloaded}`",
        f"- Excluded rows: `{len(df)}`",
        f"- Effective Agent 9 view coverage: `{downloaded / total_rows:.4%}`",
        "",
        "## Scientific Handling",
        "",
        "Agent 9 is trained only on candidates with a valid CNN-ready phase-folded light-curve view.",
        "Rows below are excluded from the Agent 9 light-curve training subset, not from the tabular catalog dataset.",
        "This avoids fabricating transit morphology evidence where the raw product or transit ephemeris is unavailable.",
        "",
        "## Excluded Rows",
        "",
        "| row_index | mission | host_star_id | target | candidate | reason | missing_seed_fields | MAST results | supported |",
        "|---:|---|---:|---:|---|---|---|---:|---:|",
    ]
    for row in df.itertuples(index=False):
        lines.append(
            "| "
            f"{row.row_index} | {row.source_mission} | {row.host_star_id} | {row.target} | "
            f"{getattr(row, 'candidate_name', '')} | {row.exclusion_reason} | "
            f"{getattr(row, 'missing_seed_fields', '')} | "
            f"{'' if pd.isna(getattr(row, 'mast_search_results', '')) else getattr(row, 'mast_search_results', '')} | "
            f"{'' if pd.isna(getattr(row, 'mast_supported_results', '')) else getattr(row, 'mast_supported_results', '')} |"
        )
    lines.extend(
        [
            "",
            "## Note For Paper",
            "",
            "The raw light-curve branch uses real downloaded light-curve products only when a reliable transit ephemeris ",
            "(period, duration, and epoch) is available to construct phase-folded global/local views. Five K2 rows were ",
            "excluded from Agent 9 training: four have light-curve products but incomplete ephemeris fields in the catalog ",
            "used here, and one has no supported MAST/Lightkurve product for the target lookup. These rows remain in the ",
            "catalog-level experiments but receive missing Agent 9 evidence when exported to Pipeline 2.",
        ]
    )
    if not check_mast:
        lines.extend(
            [
                "",
                "MAST verification was not run for this note. Re-run with `--check-mast` to refresh online availability.",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="case_studies/case_08_transit_diagnostic_agent/important_note")
    parser.add_argument("--check-mast", action="store_true")
    args = parser.parse_args()

    repo_root = find_repo_root()
    out_dir = repo_root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_missing(repo_root)
    df["missing_seed_fields"] = [",".join(missing_seed_fields(row)) for _, row in df.iterrows()]
    df["exclusion_reason"] = [classify_reason(row) for _, row in df.iterrows()]
    df["mast_search_results"] = pd.NA
    df["mast_supported_results"] = pd.NA
    df["mast_product_examples"] = ""

    if args.check_mast:
        lk = require_lightkurve()
        for idx, row in df.iterrows():
            total, supported, examples = check_mast(row, lk)
            df.loc[idx, "mast_search_results"] = total
            df.loc[idx, "mast_supported_results"] = supported
            df.loc[idx, "mast_product_examples"] = examples
            if total == 0 and df.loc[idx, "exclusion_reason"] == "no_supported_lightcurve_product":
                df.loc[idx, "exclusion_reason"] = "no_mast_lightcurve_search_result"

    csv_path = out_dir / "agent9_dataset_exclusions.csv"
    md_path = out_dir / "IMPORTANT_NOTE.md"
    df.to_csv(csv_path, index=False)
    write_markdown(md_path, df, args.check_mast)
    print(f"Saved exclusions: {csv_path}")
    print(f"Saved note: {md_path}")
    print(df[["row_index", "source_mission", "host_star_id", "exclusion_reason", "missing_seed_fields", "mast_search_results", "mast_supported_results"]].to_string(index=False))


if __name__ == "__main__":
    main()
