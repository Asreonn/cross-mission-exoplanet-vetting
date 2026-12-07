#!/usr/bin/env python3.12
"""Cross-mission physical-host audit via sky coordinates.

Matches Kepler / K2 / TESS hosts on (ra, dec) within a fixed angular radius
(default 3 arcsec). Uses mission-native IDs only as labels; the match itself is
coordinate-based so shared physical stars with different catalog IDs are visible.

Writes experiments/reports/cross_mission_host_audit.md|.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "raw_data"
PHASE = REPO / "processed_data" / "phase2_enriched.csv"
OUT_JSON = REPO / "experiments" / "reports" / "cross_mission_host_audit.json"
OUT_MD = REPO / "experiments" / "reports" / "cross_mission_host_audit.md"

ARCSEC = 3.0


def read_csv(path: Path) -> pd.DataFrame:
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            return pd.read_csv(path, comment="#", encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(path)


def load_mission_coords() -> pd.DataFrame:
    kep = read_csv(RAW / "kepler.csv")
    k2 = read_csv(RAW / "k2pandc.csv")
    tess = read_csv(RAW / "tess.csv")

    kep_out = pd.DataFrame(
        {
            "mission": "Kepler",
            "catalog_id": kep["kepid"].astype(str),
            "ra": pd.to_numeric(kep["ra"], errors="coerce"),
            "dec": pd.to_numeric(kep["dec"], errors="coerce"),
            "tic_id": pd.NA,
            "gaia_id": pd.NA,
        }
    ).dropna(subset=["ra", "dec"]).drop_duplicates("catalog_id")

    k2_id = (
        k2["epic_hostname"]
        .astype(str)
        .str.extract(r"(\d+)", expand=False)
    )
    k2_out = pd.DataFrame(
        {
            "mission": "K2",
            "catalog_id": k2_id,
            "ra": pd.to_numeric(k2["ra"], errors="coerce"),
            "dec": pd.to_numeric(k2["dec"], errors="coerce"),
            "tic_id": k2["tic_id"].astype(str).str.extract(r"(\d+)", expand=False)
            if "tic_id" in k2.columns
            else pd.NA,
            "gaia_id": k2["gaia_dr3_id"].astype(str).str.extract(r"DR3\s+(\d+)", expand=False)
            if "gaia_dr3_id" in k2.columns
            else pd.NA,
        }
    ).dropna(subset=["ra", "dec", "catalog_id"]).drop_duplicates("catalog_id")

    tess_out = pd.DataFrame(
        {
            "mission": "TESS",
            "catalog_id": tess["tid"].astype(str),
            "ra": pd.to_numeric(tess["ra"], errors="coerce"),
            "dec": pd.to_numeric(tess["dec"], errors="coerce"),
            "tic_id": tess["tid"].astype(str),
            "gaia_id": pd.NA,
        }
    ).dropna(subset=["ra", "dec"]).drop_duplicates("catalog_id")

    return pd.concat([kep_out, k2_out, tess_out], ignore_index=True)


def angular_sep_deg(ra1, dec1, ra2, dec2) -> np.ndarray:
    """Approximate small-angle separation in degrees (good for few-arcsec matches)."""
    ra1 = np.deg2rad(ra1)
    dec1 = np.deg2rad(dec1)
    ra2 = np.deg2rad(ra2)
    dec2 = np.deg2rad(dec2)
    dra = ra1 - ra2
    # haversine
    a = (
        np.sin((dec1 - dec2) / 2) ** 2
        + np.cos(dec1) * np.cos(dec2) * np.sin(dra / 2) ** 2
    )
    return np.rad2deg(2 * np.arcsin(np.minimum(1.0, np.sqrt(a))))


def pair_matches(a: pd.DataFrame, b: pd.DataFrame, limit_arcsec: float) -> pd.DataFrame:
    """Brute-force within RA windows; catalogs are small enough (~10k)."""
    limit_deg = limit_arcsec / 3600.0
    # Dec window then RA
    rows = []
    a = a.reset_index(drop=True)
    b = b.reset_index(drop=True)
    # sort by dec for block
    b_sorted = b.sort_values("dec").reset_index(drop=True)
    decs = b_sorted["dec"].to_numpy()
    for _, row in a.iterrows():
        lo = np.searchsorted(decs, row["dec"] - limit_deg, side="left")
        hi = np.searchsorted(decs, row["dec"] + limit_deg, side="right")
        if hi <= lo:
            continue
        block = b_sorted.iloc[lo:hi]
        # also RA wrap is rare at 3"; ignore wrap for speed
        sep = angular_sep_deg(
            row["ra"], row["dec"], block["ra"].to_numpy(), block["dec"].to_numpy()
        )
        hit = sep <= limit_deg
        if not hit.any():
            continue
        for j in np.flatnonzero(hit):
            rows.append(
                {
                    "mission_a": row["mission"],
                    "id_a": row["catalog_id"],
                    "mission_b": block.iloc[j]["mission"],
                    "id_b": block.iloc[j]["catalog_id"],
                    "sep_arcsec": float(sep[j] * 3600.0),
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    coords = load_mission_coords()
    print(coords.groupby("mission").size().to_dict(), flush=True)

    pairs = []
    missions = ["Kepler", "K2", "TESS"]
    for i in range(len(missions)):
        for j in range(i + 1, len(missions)):
            a = coords[coords.mission == missions[i]]
            b = coords[coords.mission == missions[j]]
            print(f"matching {missions[i]} ({len(a)}) x {missions[j]} ({len(b)})", flush=True)
            m = pair_matches(a, b, ARCSEC)
            pairs.append(m)
            print(f"  hits {len(m)}", flush=True)

    matches = pd.concat(pairs, ignore_index=True) if pairs else pd.DataFrame()

    # TIC-based K2–TESS identity (stronger than coordinates when present)
    k2 = coords[coords.mission == "K2"].dropna(subset=["tic_id"])
    tess = coords[coords.mission == "TESS"].dropna(subset=["tic_id"])
    tic_hits = k2.merge(tess, on="tic_id", suffixes=("_k2", "_tess"))
    tic_hits = tic_hits[tic_hits["catalog_id_k2"] != tic_hits["catalog_id_tess"]]

    n_unique_pairs = len(matches)
    n_tic = int(len(tic_hits))

    hosts = set()
    if len(matches):
        for _, r in matches.iterrows():
            hosts.add((r["mission_a"], r["id_a"]))
            hosts.add((r["mission_b"], r["id_b"]))

    phase = pd.read_csv(PHASE, usecols=["host_star_id", "source_mission"])
    phase["host_star_id"] = phase["host_star_id"].astype(str)
    phase_ids = set(zip(phase["source_mission"], phase["host_star_id"]))

    def in_phase(mission: str, cid: str) -> bool:
        return (mission, str(cid)) in phase_ids

    pairs_in_phase = 0
    if len(matches):
        for _, r in matches.iterrows():
            if in_phase(r["mission_a"], r["id_a"]) and in_phase(r["mission_b"], r["id_b"]):
                pairs_in_phase += 1

    tic_in_phase = 0
    for _, r in tic_hits.iterrows():
        if in_phase("K2", r["catalog_id_k2"]) and in_phase("TESS", r["catalog_id_tess"]):
            tic_in_phase += 1

    payload = {
        "radius_arcsec": ARCSEC,
        "n_hosts_by_mission": coords.groupby("mission").size().astype(int).to_dict(),
        "n_cross_mission_coord_pairs": int(n_unique_pairs),
        "n_k2_tess_tic_id_matches": n_tic,
        "n_coord_pairs_both_in_phase2": int(pairs_in_phase),
        "n_tic_pairs_both_in_phase2": int(tic_in_phase),
        "n_hosts_in_any_coord_pair": len(hosts),
        "matches_head": matches.nsmallest(50, "sep_arcsec").to_dict(orient="records")
        if len(matches)
        else [],
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if len(matches):
        matches.to_csv(OUT_JSON.with_suffix(".csv"), index=False)

    lines = [
        f"# Cross-mission host audit ({ARCSEC:g} arcsec + TIC overlap)",
        "",
        f"Hosts with coordinates: {payload['n_hosts_by_mission']}",
        f"Coordinate pairs within {ARCSEC:g}\": **{n_unique_pairs}** "
        f"(both in phase2 labeled sample: {pairs_in_phase})",
        f"K2–TESS shared TIC ID: **{n_tic}** (both in phase2: {tic_in_phase})",
        "",
    ]
    if n_unique_pairs == 0 and n_tic == 0:
        lines.append(
            "No coordinate or TIC duplicates across missions at 3 arcsec. "
            "Mission-native ID non-overlap is not hiding shared physical hosts "
            "at this tolerance in the downloaded catalogs."
        )
    else:
        lines.append(
            "Some cross-mission identities exist in the archive tables; see CSV. "
            "For the labeled phase2 sample, report the phase2 counts above."
        )
        if len(matches):
            lines.append("")
            lines.append(matches.nsmallest(15, "sep_arcsec").to_string(index=False))
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:15]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
