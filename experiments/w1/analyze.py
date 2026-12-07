#!/usr/bin/env python3
"""W1 step 1-3: baseline OOF vector, hard-negative / hard-false-negative characterisation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "harness"))
from harness import Harness, evaluate, lgbm_factory, threshold_at_precision  # noqa: E402

OUT = REPO / "experiments" / "w1"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = (42, 1337, 2023)

CHAR_FEATURES = [
    "period", "log_period", "depth", "log_depth", "snr", "log_snr", "duration",
    "log_transit_duty_cycle", "planet_radius", "star_radius", "star_mass",
    "num_planets_in_system", "sys_sibling_count", "star_temp", "star_logg",
    "distance", "equilibrium_temp", "insolation_flux", "impact_parameter",
    "rp_rs_ratio", "a_rs_ratio", "eccentricity", "period_error", "relative_period_error_log",
    "impact_parameter_available", "eccentricity_available", "star_mass_available",
    "star_metallicity_available", "ttv_flag_available", "snr_available",
    "semi_major_axis_available", "rp_rs_ratio_available", "a_rs_ratio_available",
    "star_density_available",
]


def smd(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    va, vb = a.var(ddof=1), b.var(ddof=1)
    pooled = np.sqrt((va + vb) / 2.0)
    if pooled == 0:
        return 0.0
    return float((a.mean() - b.mean()) / pooled)


def main() -> None:
    h = Harness()
    frame = h.frame
    y = h.y

    vectors = {}
    for seed in SEEDS:
        v = h.oof(lgbm_factory(), seed)
        vectors[seed] = v
        np.save(OUT / f"baseline_oof_seed{seed}.npy", v)
        rows = evaluate(frame, v, with_ci=False)
        pooled = next(r for r in rows if r["scope"] == "ALL")
        print(f"seed {seed}: AUC={pooled['roc_auc']:.4f} PR={pooled['pr_auc']:.4f} "
              f"R@P99={pooled['recall_at_p990']:.4f}", flush=True)

    score = vectors[42]
    thr = threshold_at_precision(y, score, 0.99)
    print(f"P0.99 threshold (seed42) = {thr:.5f}", flush=True)

    neg = y == 0
    pos = y == 1
    hard_neg_thr = neg & (score >= thr)
    neg_scores = score[neg]
    top5_cut = np.quantile(neg_scores, 0.95)
    hard_neg_top5 = neg & (score >= top5_cut)
    hard_fn_thr = pos & (score < thr)
    pos_scores = score[pos]
    bot5_cut = np.quantile(pos_scores, 0.05)
    hard_fn_bot5 = pos & (score <= bot5_cut)

    missions = frame["source_mission"].to_numpy()

    def mission_mix(mask):
        s = pd.Series(missions[mask]).value_counts()
        return {k: int(v) for k, v in s.items()}

    groups = {
        "hard_neg_p99": hard_neg_thr,
        "easy_neg": neg & ~hard_neg_thr,
        "hard_neg_top5": hard_neg_top5,
        "easy_neg_top5": neg & ~hard_neg_top5,
        "hard_fn_p99": hard_fn_thr,
        "easy_pos": pos & ~hard_fn_thr,
        "hard_fn_bot5": hard_fn_bot5,
        "easy_pos_bot5": pos & ~hard_fn_bot5,
    }
    summary = {k: {"n": int(m.sum()), "mission_mix": mission_mix(m)} for k, m in groups.items()}
    print(json.dumps(summary, indent=2), flush=True)

    X = h.X
    feature_names = h.feature_names
    separation = {}
    for hard_key, easy_key in [
        ("hard_neg_p99", "easy_neg"),
        ("hard_neg_top5", "easy_neg_top5"),
        ("hard_fn_p99", "easy_pos"),
        ("hard_fn_bot5", "easy_pos_bot5"),
    ]:
        hm, em = groups[hard_key], groups[easy_key]
        smds = []
        for f in feature_names:
            vals = X[f].to_numpy(dtype=float)
            s = smd(vals[hm], vals[em])
            smds.append((f, s))
        smds_sorted = sorted(smds, key=lambda t: abs(t[1]), reverse=True)
        separation[hard_key] = {
            "vs": easy_key,
            "top": [{"feature": f, "smd": s} for f, s in smds_sorted[:15]],
        }
        print(f"\n{hard_key} vs {easy_key}: top SMD")
        for f, s in smds_sorted[:10]:
            print(f"   {f:45s} {s:+.3f}")

    # per-feature medians for the headline regions
    med = {}
    for key in ("hard_neg_p99", "easy_neg", "hard_fn_p99", "easy_pos"):
        m = groups[key]
        med[key] = {f: float(np.nanmedian(X[f].to_numpy(dtype=float)[m]))
                    for f in CHAR_FEATURES}
    print("\nmedians:", json.dumps(med, indent=2))

    result = {
        "threshold_p99_seed42": float(thr),
        "top5_cut_neg": float(top5_cut),
        "bot5_cut_pos": float(bot5_cut),
        "groups": summary,
        "separation": separation,
        "medians": med,
        "seed_metrics": {
            str(s): next(r for r in evaluate(frame, vectors[s], with_ci=False)
                         if r["scope"] == "ALL") for s in SEEDS
        },
    }
    (OUT / "analysis.json").write_text(json.dumps(result, indent=2, default=float))
    print("\nwrote analysis.json")


if __name__ == "__main__":
    main()
