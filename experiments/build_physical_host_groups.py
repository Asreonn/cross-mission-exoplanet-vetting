#!/usr/bin/env python3.12
"""Build physical_host_group_id via Gaia / TIC / coordinate union-find.

Mission-native host_star_id (kepid, EPIC, TIC) strings do not overlap across
missions, so GroupKFold on those IDs can still place the same physical star in
train and test. This script merges hosts that share Gaia DR3, TIC identity, or
sky position within 3 arcsec into one physical_host_group_id.

Writes:
  processed_data/physical_host_groups.csv
  experiments/reports/physical_host_groups_summary.{json,md}
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "raw_data"
PHASE = REPO / "processed_data" / "phase2_enriched.csv"
OUT_CSV = REPO / "processed_data" / "physical_host_groups.csv"
OUT_JSON = REPO / "experiments" / "reports" / "physical_host_groups_summary.json"
OUT_MD = REPO / "experiments" / "reports" / "physical_host_groups_summary.md"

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

    k2_id = k2["epic_hostname"].astype(str).str.extract(r"(\d+)", expand=False)
    k2_out = pd.DataFrame(
        {
            "mission": "K2",
            "catalog_id": k2_id,
            "ra": pd.to_numeric(k2["ra"], errors="coerce"),
            "dec": pd.to_numeric(k2["dec"], errors="coerce"),
            "tic_id": (
                k2["tic_id"].astype(str).str.extract(r"(\d+)", expand=False)
                if "tic_id" in k2.columns
                else pd.NA
            ),
            "gaia_id": (
                k2["gaia_dr3_id"].astype(str).str.extract(r"DR3\s+(\d+)", expand=False)
                if "gaia_dr3_id" in k2.columns
                else pd.NA
            ),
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
    ra1 = np.deg2rad(ra1)
    dec1 = np.deg2rad(dec1)
    ra2 = np.deg2rad(ra2)
    dec2 = np.deg2rad(dec2)
    dra = ra1 - ra2
    a = (
        np.sin((dec1 - dec2) / 2) ** 2
        + np.cos(dec1) * np.cos(dec2) * np.sin(dra / 2) ** 2
    )
    return np.rad2deg(2 * np.arcsin(np.minimum(1.0, np.sqrt(a))))


def coord_edges(a: pd.DataFrame, b: pd.DataFrame, limit_arcsec: float) -> list[tuple]:
    limit_deg = limit_arcsec / 3600.0
    rows = []
    a = a.reset_index(drop=True)
    b_sorted = b.sort_values("dec").reset_index(drop=True)
    decs = b_sorted["dec"].to_numpy()
    for _, row in a.iterrows():
        lo = np.searchsorted(decs, row["dec"] - limit_deg, side="left")
        hi = np.searchsorted(decs, row["dec"] + limit_deg, side="right")
        if hi <= lo:
            continue
        block = b_sorted.iloc[lo:hi]
        sep = angular_sep_deg(
            row["ra"], row["dec"], block["ra"].to_numpy(), block["dec"].to_numpy()
        )
        for j in np.flatnonzero(sep <= limit_deg):
            rows.append(
                (
                    (row["mission"], str(row["catalog_id"])),
                    (block.iloc[j]["mission"], str(block.iloc[j]["catalog_id"])),
                    "coord",
                )
            )
    return rows


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[tuple[str, str], tuple[str, str]] = {}
        self.rank: dict[tuple[str, str], int] = {}

    def add(self, x: tuple[str, str]) -> None:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0

    def find(self, x: tuple[str, str]) -> tuple[str, str]:
        self.add(x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: tuple[str, str], b: tuple[str, str]) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def main() -> int:
    coords = load_mission_coords()
    print(coords.groupby("mission").size().to_dict(), flush=True)

    edges: list[tuple] = []
    missions = ["Kepler", "K2", "TESS"]
    for i in range(len(missions)):
        for j in range(i + 1, len(missions)):
            a = coords[coords.mission == missions[i]]
            b = coords[coords.mission == missions[j]]
            print(f"coord-match {missions[i]} x {missions[j]}", flush=True)
            edges.extend(coord_edges(a, b, ARCSEC))
    n_coord = sum(1 for e in edges if e[2] == "coord")

    # TIC identity (K2–TESS)
    k2 = coords[coords.mission == "K2"].dropna(subset=["tic_id"])
    tess = coords[coords.mission == "TESS"].dropna(subset=["tic_id"])
    tic = k2.merge(tess, on="tic_id", suffixes=("_k2", "_tess"))
    tic = tic[tic["catalog_id_k2"].astype(str) != tic["catalog_id_tess"].astype(str)]
    for _, r in tic.iterrows():
        edges.append(
            (
                ("K2", str(r["catalog_id_k2"])),
                ("TESS", str(r["catalog_id_tess"])),
                "tic",
            )
        )
    n_tic = int(len(tic))

    # Gaia DR3: merge any hosts sharing the same Gaia id (within available rows)
    gaia = coords.dropna(subset=["gaia_id"]).copy()
    gaia["gaia_id"] = gaia["gaia_id"].astype(str)
    n_gaia = 0
    for gid, g in gaia.groupby("gaia_id"):
        if len(g) < 2:
            continue
        keys = [(row.mission, str(row.catalog_id)) for row in g.itertuples()]
        root = keys[0]
        for other in keys[1:]:
            edges.append((root, other, "gaia"))
            n_gaia += 1

    uf = UnionFind()
    for _, row in coords.iterrows():
        uf.add((row["mission"], str(row["catalog_id"])))
    for a, b, _basis in edges:
        uf.union(a, b)

    # Assign stable physical ids to archive hosts
    roots = {k: uf.find(k) for k in uf.parent}
    unique_roots = sorted(set(roots.values()), key=lambda x: (x[0], x[1]))
    root_to_phg = {r: f"phg_{i:06d}" for i, r in enumerate(unique_roots)}

    archive_map = []
    for (mission, cid), root in roots.items():
        archive_map.append(
            {
                "source_mission": mission,
                "host_star_id": cid,
                "physical_host_group_id": root_to_phg[root],
            }
        )
    archive_df = pd.DataFrame(archive_map)

    # Match-basis labels for merged groups only
    edge_basis: dict[frozenset, set[str]] = {}
    for a, b, basis in edges:
        key = frozenset({a, b})
        edge_basis.setdefault(key, set()).add(basis)

    # Labeled sample mapping
    phase = pd.read_csv(PHASE, usecols=["host_star_id", "source_mission"])
    phase["host_star_id"] = phase["host_star_id"].astype(str)
    phase_keys = phase.drop_duplicates(["source_mission", "host_star_id"])

    # Any phase host missing from archive coords gets a singleton phg
    merged = phase_keys.merge(
        archive_df, on=["source_mission", "host_star_id"], how="left"
    )
    missing = merged["physical_host_group_id"].isna()
    next_i = len(root_to_phg)
    for idx in merged.index[missing]:
        merged.at[idx, "physical_host_group_id"] = f"phg_{next_i:06d}"
        next_i += 1

    # match_basis: for each physical group, union of edge bases among its natives
    phg_to_natives: dict[str, list[tuple[str, str]]] = {}
    for _, r in merged.iterrows():
        phg_to_natives.setdefault(r["physical_host_group_id"], []).append(
            (r["source_mission"], r["host_star_id"])
        )

    match_basis_rows = []
    for phg, natives in phg_to_natives.items():
        bases: set[str] = set()
        if len(natives) == 1:
            bases.add("singleton")
        else:
            for i in range(len(natives)):
                for j in range(i + 1, len(natives)):
                    key = frozenset({natives[i], natives[j]})
                    bases |= edge_basis.get(key, set())
            # also check transitive: any edge involving any member of this component
            # in archive (broader than pairwise phase natives)
            if not bases:
                bases.add("component")
        match_basis_rows.append(
            {
                "physical_host_group_id": phg,
                "match_basis": "+".join(sorted(bases)),
                "n_native_hosts": len(natives),
            }
        )
    basis_df = pd.DataFrame(match_basis_rows)
    out = merged.merge(basis_df, on="physical_host_group_id", how="left")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)

    n_native = int(len(out))
    n_phg = int(out["physical_host_group_id"].nunique())
    n_merged = int((basis_df["n_native_hosts"] > 1).sum())
    n_rows_phase = int(len(phase))
    # rows in phase that belong to a merged physical group
    merged_phgs = set(basis_df.loc[basis_df["n_native_hosts"] > 1, "physical_host_group_id"])
    phase_with = phase.merge(out[["source_mission", "host_star_id", "physical_host_group_id"]],
                             on=["source_mission", "host_star_id"], how="left")
    n_rows_affected = int(phase_with["physical_host_group_id"].isin(merged_phgs).sum())

    # How many cross-mission native pairs share a physical group in the labeled sample
    collision_pairs = 0
    for phg, g in out.groupby("physical_host_group_id"):
        if len(g) < 2:
            continue
        missions_in = g["source_mission"].nunique()
        if missions_in >= 2:
            collision_pairs += int(len(g) * (len(g) - 1) // 2)

    summary = {
        "radius_arcsec": ARCSEC,
        "n_archive_hosts": int(len(archive_df)),
        "n_mission_native_hosts_labeled": n_native,
        "n_physical_groups_labeled": n_phg,
        "n_merged_groups": n_merged,
        "n_labeled_rows": n_rows_phase,
        "n_labeled_rows_in_merged_groups": n_rows_affected,
        "n_coord_edges": n_coord,
        "n_tic_edges": n_tic,
        "n_gaia_edges": n_gaia,
        "n_cross_mission_native_pair_slots_in_merged_groups": collision_pairs,
        "delta_groups": n_native - n_phg,
        "output_csv": str(OUT_CSV.relative_to(REPO)),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    OUT_MD.write_text(
        "\n".join(
            [
                "# Physical host groups",
                "",
                f"- Mission-native labeled hosts: **{n_native}**",
                f"- Physical groups: **{n_phg}** (Δ = {n_native - n_phg})",
                f"- Merged groups (>1 native ID): **{n_merged}**",
                f"- Labeled rows in merged groups: **{n_rows_affected}** / {n_rows_phase}",
                f"- Edges: coord={n_coord}, tic={n_tic}, gaia={n_gaia}",
                f"- Cross-mission native pair slots inside merged groups: {collision_pairs}",
                "",
                "Grouping keys: Gaia DR3 (when present), shared TIC, 3\" sky match; "
                "connected components → physical_host_group_id.",
                f"Wrote `{OUT_CSV.relative_to(REPO)}`.",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
