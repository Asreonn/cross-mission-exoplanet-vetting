#!/usr/bin/env python3.12
"""Write manuscript/numbers.json from the physical-host nested evaluation.

Every number the manuscript quotes for Sections 4.1-4.4, Tables 7-10 and Figures 6-11 is
copied from ``runs/<REPORTED_RUN>/results`` (``summary.json``, ``leakage_audit.csv``),
written by ``experiments/physical_host_full.py`` and
``experiments/leakage_audit_physical.py``. Nothing is recomputed here except the sample
counts of Table 1, which are counted from the processed table.

The key names (``baseline_v2``, ``rank_blend_v3``, ``w9_variants`` ...) are kept from the
earlier schema so the table and figure builders read one stable structure.

    python manuscript/build_numbers.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "scripts"))
from run_registry import REPORTED_RUN, reported_results  # noqa: E402

RESULTS = reported_results()
OUT = HERE / "numbers.json"
SCOPES = ("ALL", "Kepler", "K2", "TESS")
VARIANT_NOTES = {
    "C0_base": "Single LightGBM meta-model on the nested 110-column matrix (baseline).",
    "C1_hardfn": "LightGBM, 110 columns, 5x weight on planets below the inner-OOF P>=0.99 "
                 "threshold (inner GroupKFold(3) on outer-train physical hosts).",
    "C2_posw": "LightGBM, 110 columns, class weight {0: 1, 1: 1.5}.",
    "C3_depth": "LightGBM on 110 + 5 depth-derived columns.",
    "C4_blend": "Branch A: mean of LightGBM(31 leaves), XGBoost, CatBoost, ExtraTrees on 110.",
    "C5_tuned": "Optuna-tuned LightGBM (W7 parameters, frozen) on 110.",
    "C3C5": "Tuned LightGBM on 115.",
    "C3C1": "Branch B: LightGBM on 115 with 5x hard-FN weights.",
    "C1C5": "Tuned LightGBM on 110 with 5x hard-FN weights.",
}


def paired_block(p: dict) -> dict:
    return {"n": p["n"], "paired_mean": p["mean"], "paired_std": p["std"],
            "paired_se": p["se"], "two_se": p["two_se"], "t": p["t"],
            "passes_2se": p["passes_2se"]}


def seed_block(per_seed: dict) -> dict:
    return {k: per_seed[k] for k in ("mean", "std", "min", "max")}


def main() -> int:
    s = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    mv = s["mean_vector_metrics"]
    pv = s["paired_vs_baseline"]
    processed = REPO / "processed_data" / "phase2_enriched.csv"
    # the evaluated sample: the run's prediction rows (labeled transit candidates)
    df = pd.read_csv(RESULTS / "meta_model_oof_predictions.csv",
                     usecols=["host_star_id", "source_mission", "target"])

    sample = {
        "n": int(len(df)), "n_positive": int(df.target.sum()),
        "n_negative": int((1 - df.target).sum()), "positive_rate": float(df.target.mean()),
        "n_hosts": int((df.source_mission + ":" + df.host_star_id.astype(str)).nunique()),
        "n_physical_host_groups": s["protocol"]["n_groups"],
        "missions": {m: {"n": int((df.source_mission == m).sum()),
                         "n_positive": int(df.loc[df.source_mission == m, "target"].sum())}
                     for m in ("K2", "Kepler", "TESS")},
        "n_excluded_non_transit": s.get("n_excluded_non_transit"),
        "phase2_sha256_prefix": hashlib.sha256(processed.read_bytes()).hexdigest()[:12],
    }
    features = {
        "layers": {"raw_catalog": 40, "engineered": 33, "system_context": 18,
                   "domain_evidence": 3, "agent_oof_evidence": 8, "agent_probabilities": 8,
                   "label_adjacent_excluded": 12, "meta_input_total": 110},
        "depth_branch_extra": ["w4_d_depth_rprs_signed", "w4_d_radius_rprs_signed",
                               "w4_d_snr_over_depth", "w4_d_depth_times_dur",
                               "w4_d_depth_over_rprs_sq"],
        "depth_branch_total": 115,
    }

    def scope_rows(name: str) -> dict:
        return {sc: mv[name][sc] for sc in SCOPES}

    variants = {}
    for key, note in VARIANT_NOTES.items():
        src = {"C4_blend": "branch_a"}.get(key, key)
        if key == "C0_base":
            continue
        p = pv[src]
        variants[key] = {
            "note": note,
            "mean_vector": scope_rows(src),
            "paired_r99": {sc: paired_block(p[sc]["recall_at_p990"]) for sc in SCOPES},
            "paired_r98": {sc: paired_block(p[sc]["recall_at_p980"]) for sc in SCOPES},
            "paired_pr": paired_block(p["ALL"]["pr_auc"]),
            "paired_roc": paired_block(p["ALL"]["roc_auc"]),
            "selection3_r99": s["paired_vs_baseline_selection_seeds"][src]["ALL"]["recall_at_p990"]["mean"],
            "unseen5_r99": s["paired_vs_baseline_confirmation_seeds"][src]["ALL"]["recall_at_p990"]["mean"],
        }
    variants["C0_base"] = {"note": VARIANT_NOTES["C0_base"], "mean_vector": scope_rows("C0_base")}

    sel = s["rank_blend_selection_vs_confirmation_r99"]
    feature_ablations = {}
    for name in ("no_agent", "no_masks", "common_feats"):
        feature_ablations[name] = {
            "n_features": s["protocol"]["n_features"][name],
            "mean_vector": scope_rows(name),
            "paired_vs_rank_blend": {
                sc: {m: paired_block(s["paired_vs_rank_blend"][name][sc][m])
                     for m in ("roc_auc", "pr_auc", "recall_at_p980", "recall_at_p990")}
                for sc in SCOPES},
        }

    leak = pd.read_csv(RESULTS / "leakage_audit.csv")
    flag_rows = []
    for _, r in leak.iterrows():
        arch = {"flat_lightgbm": "flat_baseline", "agent_stack": "agent_stack"}[r["architecture"]]
        arm = {"excluded": "without_flags", "included": "with_flags"}[r["flags"]]
        for sc in SCOPES:
            prefix = "pooled" if sc == "ALL" else sc
            flag_rows.append({"scope": sc, "architecture": arch, "arm": arm,
                              "n_features": int(r["n_features"]),
                              "roc_auc": float(r[f"{prefix}_roc_auc"]),
                              "recall_at_p99": float(r[f"{prefix}_recall_at_p990"])})

    loo = s["leave_one_agent"]
    loo_rows = []
    if loo:
        loo_rows.append({"removed_agent": "none (full rank blend)", "seed": loo["seed"],
                         "roc_auc": loo["full"]["roc_auc"],
                         "recall_at_p99": loo["full"]["recall_at_p990"],
                         "delta_roc_auc": 0.0, "delta_recall_at_p99": 0.0})
        for agent, r in loo["agents"].items():
            loo_rows.append({"removed_agent": agent, "seed": loo["seed"],
                             "roc_auc": r["roc_auc"], "recall_at_p99": r["recall_at_p990"],
                             "delta_roc_auc": r["delta_roc_auc"],
                             "delta_recall_at_p99": r["delta_recall_at_p990"]})

    search = None
    search_path = RESULTS / "search_summary.json"
    if search_path.exists():
        src = json.loads(search_path.read_text(encoding="utf-8"))["variants"]
        search = {}
        for k, e in src.items():
            row = {"pooled_r99": e["mean_vector"]["ALL"]["recall_at_p990"],
                   "pooled_roc": e["mean_vector"]["ALL"]["roc_auc"],
                   "pooled_pr": e["mean_vector"]["ALL"]["pr_auc"],
                   "tess_r99": e["mean_vector"]["TESS"]["recall_at_p990"],
                   "ece": {sc: e["calibration"][sc]["ece"] for sc in SCOPES},
                   "brier": {sc: e["calibration"][sc]["brier"] for sc in SCOPES}}
            if "paired_vs_base" in e:
                pa = e["paired_vs_base"]
                row["paired_r99"] = paired_block(pa["ALL"]["recall_at_p990"])
                row["paired_pr"] = paired_block(pa["ALL"]["pr_auc"])
                row["paired_roc"] = paired_block(pa["ALL"]["roc_auc"])
                row["paired_tess_r99"] = paired_block(pa["TESS"]["recall_at_p990"])
                row["selection3_r99"] = e["paired_vs_base_selection"]["ALL"]["recall_at_p990"]["mean"]
                row["unseen5_r99"] = e["paired_vs_base_confirmation"]["ALL"]["recall_at_p990"]["mean"]
            search[k] = row

    controls = None
    controls_path = RESULTS / "controls_summary.json"
    if controls_path.exists():
        c = json.loads(controls_path.read_text(encoding="utf-8"))
        controls = {
            "variants": c["variants"],
            "mean_vector": {nm: {sc: {k: c["mean_vector_metrics"][nm][sc][k]
                                      for k in ("roc_auc", "pr_auc", "recall_at_p980",
                                                "recall_at_p990", "p99_tp", "p99_fp")}
                                 for sc in SCOPES}
                            for nm in c["mean_vector_metrics"]},
            "paired": {k: {sc: {m: paired_block(v[sc][m])
                                for m in ("roc_auc", "pr_auc", "recall_at_p980", "recall_at_p990")}
                           for sc in SCOPES}
                       for k, v in c["paired"].items()},
            "comparisons": c["comparisons"],
            "host_blocked_delta_ci": c["host_blocked_delta_ci"],
        }

    numbers = {
        "protocol": {
            "run": REPORTED_RUN,
            "status": "reported evaluation",
            "folds": "GroupKFold(5) on physical_host_group_id",
            "agents": s["protocol"]["agents"],
            "hard_fn": s["protocol"]["hard_fn"],
            "seeds": s["protocol"]["seeds"],
            "selection_seeds": s["protocol"]["selection_seeds"],
            "unseen_seeds": s["protocol"]["confirmation_seeds"],
            "headline_aggregation": "mean of 8 per-seed OOF score vectors, then metrics on "
                                    "the mean vector",
            "bootstrap": "400 resamples of whole physical host groups, 2.5-97.5 percentiles",
            "shuffled_label_roc_auc": (s["shuffle_control"] or {}).get("roc_auc_vs_permuted_labels"),
            "shuffle_seed": (s["shuffle_control"] or {}).get("seed"),
        },
        "sample": sample,
        "features": features,
        "mean_vector": {"baseline_v2": scope_rows("C0_base"), "C4_blend": scope_rows("branch_a"),
                        "C3C1": scope_rows("branch_b"), "rank_blend_v3": scope_rows("rank_blend")},
        "seed_summary": {"rank_blend_v3": s["rank_blend_seed_summary"]},
        "paired_v3_vs_v2": pv["rank_blend"],
        "rank_blend_host_blocked_delta_ci": s["rank_blend_host_blocked_delta_ci_vs_baseline"],
        "rank_blend_host_blocked_delta_ci_vs_branch_a": s.get("rank_blend_host_blocked_delta_ci_vs_branch_a"),
        "kepler_tess": s.get("kepler_tess"),
        "selection_optimism_r99": {
            "rank_blend_v3": {"all8": s["rank_blend_seed_summary"]["ALL"]["recall_at_p990"]["mean"],
                              "selection3": sel["selection"]["mean"],
                              "unseen5": sel["confirmation"]["mean"]},
        },
        "tess_p99_fp_counts": {"baseline_v2": mv["C0_base"]["TESS"]["p99_fp"],
                               "rank_blend_v3": mv["rank_blend"]["TESS"]["p99_fp"]},
        "w9_variants": variants,
        "feature_set_ablations": feature_ablations,
        "agents_outer_oof_auc": s["agent_outer_oof_auc_seed_mean"],
        "agent_spearman_mean_offdiag": s["agent_spearman_mean_offdiag"],
        "flag_ablation": flag_rows,
        "leave_one_agent": loo_rows,
        "fold_composition": s["fold_composition"],
        "development_families": search,
        "controls": controls,
    }
    OUT.write_text(json.dumps(numbers, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(REPO)} from {RESULTS.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
