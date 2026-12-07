#!/usr/bin/env python3
"""W6 step 1 -- baseline OOF vector and empirical error groups.

Fits the canonical baseline on the fixed folds/seeds, caches its strict-OOF
vectors, then partitions rows with allowed catalog columns and reports each
group's size, composition and recall at the pooled P>=0.99 operating point.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "harness"))
from harness import (  # noqa: E402
    Harness, lgbm_factory, evaluate, threshold_at_precision, MISSIONS,
)

SEEDS = (42, 1337, 2023)
CACHE = REPO / "experiments" / "w6_baseline_oof.npz"
OUT = REPO / "experiments" / "w6_groups.json"


def get_vectors(h: Harness) -> np.ndarray:
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        if list(z["seeds"]) == list(SEEDS) and z["vectors"].shape[1] == len(h.y):
            print("loaded cached baseline OOF vectors", flush=True)
            return z["vectors"].reshape(len(SEEDS), -1)
    t0 = time.time()
    vecs = np.vstack([h.oof(lgbm_factory(), s) for s in SEEDS])
    np.savez(CACHE, seeds=np.array(SEEDS), vectors=vecs)
    print(f"fitted baseline OOF in {time.time() - t0:.0f}s", flush=True)
    return vecs


def native_missing(df: pd.DataFrame) -> pd.Series:
    cols = ["period", "planet_radius", "snr", "star_temp", "depth", "distance",
            "semi_major_axis", "impact_parameter", "eccentricity", "star_mass",
            "star_metallicity", "star_density", "rp_rs_ratio", "a_rs_ratio"]
    return df[cols].apply(pd.to_numeric, errors="coerce").eq(-1).sum(axis=1)


def main() -> None:
    h = Harness()
    vecs = get_vectors(h)
    mean_v = vecs.mean(axis=0)
    y = h.y
    df = h.frame
    thr = threshold_at_precision(y, mean_v, 0.99)
    pred = (mean_v >= thr).astype(int)
    fn = (y == 1) & (pred == 0)
    fp = (y == 0) & (pred == 1)
    print(f"pooled threshold={thr:.5f}  TP={int((y==1).sum()-fn.sum())} FN={int(fn.sum())} "
          f"FP={int(fp.sum())} TN={int((y==0).sum()-fp.sum())}", flush=True)

    rows = []

    def add_group(name: str, mask: pd.Series, family: str) -> None:
        m = mask.to_numpy()
        n = int(m.sum())
        if n == 0:
            return
        pos = int((y[m] == 1).sum())
        tp = int(((y == 1) & pred.astype(bool) & m).sum())
        rows.append({
            "family": family, "group": name, "n": n,
            "n_planet": pos, "n_fp": int((y[m] == 0).sum()),
            "fn": int((fn & m).sum()), "fp": int((fp & m).sum()),
            "recall_at_p99": (tp / pos) if pos else float("nan"),
            "planet_rate": pos / n,
        })

    num = lambda c: pd.to_numeric(df[c], errors="coerce")

    # missingness / availability
    avail = [c for c in df.columns if c.endswith("_available")]
    n_avail = df[avail].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    n_missing = native_missing(df)

    # mission (control)
    for mis in MISSIONS:
        add_group(mis, df["source_mission"] == mis, "mission")

    # radius
    r = num("planet_radius")
    for t in (2.0, 4.0, 8.0):
        add_group(f"radius>{t}", (r > t), "radius")
        add_group(f"radius<={t}", (r <= t) & (r > 0), "radius")
    add_group("radius_missing", r <= 0, "radius")

    # period (use log_period engineered, in log days)
    lp = num("log_period")
    med_lp = lp.median()
    add_group(f"period_short(log<{med_lp:.2f})", lp <= med_lp, "period")
    add_group(f"period_long(log>{med_lp:.2f})", lp > med_lp, "period")
    add_group("period_missing", num("period") <= 0, "period")

    # SNR
    snr = num("snr")
    avail_snr = num("snr_available") > 0
    med_snr = snr[avail_snr].median()
    add_group("snr_missing", ~avail_snr, "snr")
    add_group(f"snr_low(<= {med_snr:.1f})", avail_snr & (snr <= med_snr), "snr")
    add_group(f"snr_high(> {med_snr:.1f})", avail_snr & (snr > med_snr), "snr")
    add_group("snr_verylow(<5)", avail_snr & (snr < 5), "snr")

    # system multiplicity
    multi = num("sys_is_multi") > 0
    add_group("sys_multi", multi, "multiplicity")
    add_group("sys_single", ~multi, "multiplicity")

    # host temperature
    st = num("star_temp")
    hot = st > 0
    med_st = st[hot].median()
    add_group("star_cool", hot & (st <= med_st), "host_temp")
    add_group("star_hot", hot & (st > med_st), "host_temp")
    add_group("star_temp_missing", ~hot, "host_temp")

    # missingness
    add_group("high_missingness(n>=6)", n_missing >= 6, "missingness")
    add_group("low_missingness(n<=1)", n_missing <= 1, "missingness")
    add_group("no_availability_flags", n_avail == 0, "missingness")
    add_group("all_availability_flags", n_avail == len(avail), "missingness")

    # mission x snr_missing (TESS-like domination check)
    add_group("Kepler_lowsnr", (df["source_mission"] == "Kepler") & (~avail_snr), "combo")
    add_group("TESS_lowsnr", (df["source_mission"] == "TESS") & (~avail_snr), "combo")
    add_group("TESS_highsnr", (df["source_mission"] == "TESS") & avail_snr, "combo")
    add_group("Kepler_highsnr", (df["source_mission"] == "Kepler") & avail_snr, "combo")
    add_group("K2_lowsnr", (df["source_mission"] == "K2") & (~avail_snr), "combo")

    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False), flush=True)

    base = evaluate(h.frame, mean_v, with_ci=True)
    OUT.write_text(json.dumps({
        "seeds": list(SEEDS),
        "pooled_threshold_p99": float(thr),
        "pooled_p99": {k: v for k, v in next(r for r in base if r["scope"] == "ALL").items()},
        "groups": rows,
        "n_missing_distribution": n_missing.value_counts().sort_index().to_dict(),
    }, indent=2, default=float))
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()