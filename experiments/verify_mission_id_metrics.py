#!/usr/bin/env python3
"""Recompute the development-stage (mission-ID) Catalog-v3 metrics from archived OOF scores.

Model-selection record only. These numbers use GroupKFold(5) on mission-native host IDs and
full-sample agent OOF columns (runs/2026-09-17_catalog_v2, experiments/w9_cache/oof.npz).
The manuscript reports the physical-host nested evaluation instead
(manuscript/build_numbers.py -> manuscript/numbers.json).

Writes experiments/reports/mission_id_numbers.json. Reads archived predictions only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "harness"))
from harness import Harness, evaluate, recall_at_precision  # noqa: E402

OUT = Path(__file__).resolve().parent / "reports"
SEEDS = [7, 42, 101, 314, 555, 1337, 2023, 2024]
OLD_SEEDS = [42, 1337, 2023]
NEW_SEEDS = [7, 314, 101, 2024, 555]
SCOPES = ("ALL", "Kepler", "K2", "TESS")
METRICS = ("roc_auc", "pr_auc", "recall_at_p980", "recall_at_p990", "recall_at_p995")


def percentile_rank(scores: np.ndarray) -> np.ndarray:
    return pd.Series(scores).rank(method="average", pct=True).to_numpy(dtype=float)


def load_cache() -> dict[str, np.ndarray]:
    z = np.load(REPO / "experiments" / "w9_cache" / "oof.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def combine(cache: dict, members: list[str], seed: int) -> np.ndarray:
    return np.mean([cache[f"{m}::{seed}"] for m in members], axis=0)


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    d = b - a
    n = len(d)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else float("nan")
    t = mean / se if se and not np.isnan(se) else float("nan")
    return {
        "n": n,
        "mean": mean,
        "std": sd,
        "se": se,
        "two_se": 2.0 * se if not np.isnan(se) else float("nan"),
        "t": t,
        "passes_2se": bool(mean > 2 * se) if se and not np.isnan(se) else False,
        "values": [float(x) for x in d],
    }


def row_by_scope(rows: list[dict]) -> dict:
    return {r["scope"]: r for r in rows}


def compact(row: dict) -> dict:
    keep = [
        "scope", "n", "n_positive", "roc_auc", "pr_auc", "best_f1",
        "recall_at_p980", "recall_at_p990", "recall_at_p995",
        "p99_threshold", "p99_tp", "p99_fp", "p99_fn", "p99_tn",
        "roc_auc_ci", "pr_auc_ci", "recall_at_p990_ci",
    ]
    return {k: row[k] for k in keep if k in row}


def overlay_boot(model: str, rows: list[dict], boot: pd.DataFrame) -> dict:
    """Prefer archived CSV point estimates and CIs; keep sklearn counts."""
    out = {}
    for row in rows:
        packed = compact(row)
        src = boot[(boot["model"] == model) & (boot["scope"] == row["scope"])].iloc[0]
        packed["roc_auc"] = float(src["roc_auc"])
        packed["pr_auc"] = float(src["pr_auc"])
        packed["best_f1"] = float(src["best_f1"])
        packed["recall_at_p980"] = float(src["recall_at_p980"])
        packed["recall_at_p990"] = float(src["recall_at_p990"])
        packed["recall_at_p995"] = float(src["recall_at_p995"])
        packed["p99_threshold"] = float(src["p99_threshold"])
        packed["p99_tp"] = int(src["p99_tp"])
        packed["p99_fp"] = int(src["p99_fp"])
        packed["p99_fn"] = int(src["p99_fn"])
        packed["p99_tn"] = int(src["p99_tn"])
        packed["roc_auc_ci"] = json.loads(src["roc_auc_ci"])
        packed["pr_auc_ci"] = json.loads(src["pr_auc_ci"])
        packed["recall_at_p990_ci"] = json.loads(src["recall_at_p990_ci"])
        out[row["scope"]] = packed
    return out


def main() -> None:
    h = Harness()
    frame = h.frame
    y = frame["target"].to_numpy()
    n_hosts = int(frame["host_star_id"].nunique())
    cache = load_cache()

    # --- reconstruct per-seed vectors ---
    c4_members = ["C4_lgbm31", "C4_xgb", "C4_cat", "C4_et"]
    base, c4, c3c1, blend = {}, {}, {}, {}
    for seed in SEEDS:
        base[seed] = cache[f"C0_base::{seed}"]
        c4[seed] = combine(cache, c4_members, seed)
        c3c1[seed] = cache[f"C3C1::{seed}"]
        blend[seed] = 0.5 * (
            percentile_rank(c4[seed]) + percentile_rank(c3c1[seed])
        )

    mean_base = np.mean([base[s] for s in SEEDS], axis=0)
    mean_c4 = np.mean([c4[s] for s in SEEDS], axis=0)
    mean_c3c1 = np.mean([c3c1[s] for s in SEEDS], axis=0)
    mean_blend = np.mean([blend[s] for s in SEEDS], axis=0)

    saved_npy = np.load(REPO / "experiments" / "final_rank_blend_oof.npy")
    saved_csv = pd.read_csv(
        REPO / "runs" / "2026-09-18_catalog_v3_rankblend" / "results"
        / "meta_model_oof_predictions.csv"
    )
    csv_scores = saved_csv["rank_blend_oof"].to_numpy()
    npy_max = float(np.max(np.abs(mean_blend - saved_npy)))
    csv_max = float(np.max(np.abs(mean_blend - csv_scores)))
    if npy_max > 1e-12 or csv_max > 1e-12:
        raise SystemExit(
            f"rank-blend reconstruction mismatch: npy={npy_max:.3e} csv={csv_max:.3e}"
        )

    boot = pd.read_csv(
        REPO / "runs" / "2026-09-18_catalog_v3_rankblend" / "results"
        / "nested_cv_bootstrap.csv"
    )

    eval_base = evaluate(frame, mean_base, with_ci=True)
    eval_c4 = evaluate(frame, mean_c4, with_ci=False)
    eval_c3c1 = evaluate(frame, mean_c3c1, with_ci=False)
    eval_v3 = evaluate(frame, mean_blend, with_ci=True)
    eval_saved = evaluate(frame, csv_scores, with_ci=False)

    # Canonical mean-vector numbers are the archived bootstrap CSV.
    # Reconstruction is required to match the saved score file; sklearn
    # point estimates may differ from that CSV in the last few ulps because
    # the CSV was written by a separate evaluation path.
    mismatches = []
    for rows, model in ((eval_base, "baseline_v2"), (eval_v3, "rank_blend_v3")):
        for row in rows:
            src = boot[(boot["model"] == model) & (boot["scope"] == row["scope"])].iloc[0]
            for col in ("roc_auc", "pr_auc", "recall_at_p980", "recall_at_p990"):
                delta = abs(float(src[col]) - row[col])
                if delta > 1e-6:
                    mismatches.append(
                        f"{model} {row['scope']} {col}: csv={src[col]} recon={row[col]} d={delta:.3e}"
                    )
    if mismatches:
        raise SystemExit("mean-vector mismatch beyond 1e-6:\n" + "\n".join(mismatches))

    saved_vs_recon = max(
        abs(eval_saved[0][k] - eval_v3[0][k])
        for k in ("roc_auc", "pr_auc", "recall_at_p980", "recall_at_p990")
    )

    def per_seed_table(vecs: dict) -> dict:
        out = {scope: {m: [] for m in METRICS} for scope in SCOPES}
        for seed in SEEDS:
            by = row_by_scope(evaluate(frame, vecs[seed], with_ci=False))
            for scope in SCOPES:
                for m in METRICS:
                    out[scope][m].append(float(by[scope][m]))
        summary = {}
        for scope in SCOPES:
            summary[scope] = {}
            for m in METRICS:
                v = np.array(out[scope][m], float)
                summary[scope][m] = {
                    "mean": float(v.mean()),
                    "std": float(v.std(ddof=1)),
                    "min": float(v.min()),
                    "max": float(v.max()),
                    "values": [float(x) for x in v],
                }
        return summary

    seed_base = per_seed_table(base)
    seed_c4 = per_seed_table(c4)
    seed_c3c1 = per_seed_table(c3c1)
    seed_v3 = per_seed_table(blend)

    paired_all = {}
    for scope in SCOPES:
        paired_all[scope] = {}
        for m in METRICS:
            a = np.array(seed_base[scope][m]["values"])
            b = np.array(seed_v3[scope][m]["values"])
            paired_all[scope][m] = paired(a, b)

    # selection optimism on C4 / C3C1 / rank-blend, pooled R@P0.99
    def subset_mean(table, seeds, scope="ALL", metric="recall_at_p990"):
        idx = [SEEDS.index(s) for s in seeds]
        vals = np.array(table[scope][metric]["values"])[idx]
        return float(vals.mean())

    optimism = {}
    for name, table in (("C4_blend", seed_c4), ("C3C1", seed_c3c1), ("rank_blend_v3", seed_v3),
                        ("C0_base", seed_base)):
        optimism[name] = {
            "all8": subset_mean(table, SEEDS),
            "selection3": subset_mean(table, OLD_SEEDS),
            "unseen5": subset_mean(table, NEW_SEEDS),
        }

    # W9 JSON: pull the 8-seed per-seed-mean table the report used
    w9 = json.loads((REPO / "experiments" / "reports" / "w9_verify_combine.json").read_text())
    w9_rows = {}
    for rec in w9["results"]:
        name = rec.get("variant")
        if not name or name.startswith("_"):
            continue
        mean_vec = {r["scope"]: r for r in rec["metrics_mean_vector"]}
        paired_vs = rec.get("paired_vs_base", {})
        spread = rec.get("seed_spread", {})
        w9_rows[name] = {
            "note": rec.get("note", ""),
            "mean_vector": {s: compact(mean_vec[s]) for s in SCOPES if s in mean_vec},
            "seed_mean_r99": {s: spread.get(f"{s}.recall_at_p990") for s in SCOPES},
            "seed_mean_roc": spread.get("ALL.roc_auc"),
            "seed_mean_pr": spread.get("ALL.pr_auc"),
            "paired_r99": {
                s: paired_vs.get(f"{s}.recall_at_p990") for s in SCOPES
            },
            "paired_pr": paired_vs.get("ALL.pr_auc"),
            "paired_roc": paired_vs.get("ALL.roc_auc"),
        }

    # TESS P=0.99 FP count is tiny — record it explicitly
    tess_v2 = row_by_scope(eval_base)["TESS"]
    tess_v3 = row_by_scope(eval_v3)["TESS"]

    # sample composition
    mission_counts = (
        frame.groupby("source_mission")
        .agg(n=("target", "size"), n_positive=("target", "sum"))
        .astype(int)
        .to_dict("index")
    )

    # feature schema counts
    schema = json.loads(
        (REPO / "runs" / "2026-09-17_catalog_v2" / "results" / "meta_dataset_schema.json")
        .read_text()
    )
    layers = {
        "raw_catalog": len(schema["raw_catalog_columns"]),
        "engineered": len(schema["engineered_feature_columns"]),
        "system_context": len(schema["system_context_columns"]),
        "domain_evidence": len(schema["domain_evidence_columns"]),
        "agent_oof_evidence": len(schema["oof_prediction_evidence_columns"]),
        "agent_probabilities": len(schema["oof_prediction_columns"]),
        "label_adjacent_excluded": len(schema["label_adjacent_excluded"]),
    }
    layers["meta_input_total"] = (
        layers["raw_catalog"] + layers["engineered"] + layers["system_context"]
        + layers["domain_evidence"] + layers["agent_oof_evidence"]
        + layers["agent_probabilities"]
    )
    if layers["meta_input_total"] != 110:
        raise SystemExit(f"feature-layer sum {layers['meta_input_total']} != 110")

    depth_features = [
        "w4_d_depth_rprs_signed",
        "w4_d_radius_rprs_signed",
        "w4_d_snr_over_depth",
        "w4_d_depth_times_dur",
        "w4_d_depth_over_rprs",
    ]

    # nested-CV catalog-v2 (different protocol — keep labelled)
    nested = pd.read_csv(
        REPO / "runs" / "2026-09-17_catalog_v2" / "results" / "nested_cv_bootstrap.csv"
    )
    nested_rows = {}
    for _, r in nested.iterrows():
        nested_rows[r["scope"]] = {
            "n": int(r["n"]),
            "roc_auc": float(r["roc_auc"]),
            "roc_auc_ci": [float(r["roc_auc_lo"]), float(r["roc_auc_hi"])],
            "f1": float(r["f1"]),
            "f1_ci": [float(r["f1_lo"]), float(r["f1_hi"])],
            "recall_at_p99": float(r["recall_at_p99"]),
            "r99_ci": [float(r["r99_lo"]), float(r["r99_hi"])],
            "threshold": float(r["threshold"]),
            "precision": float(r["precision"]),
            "recall": float(r["recall"]),
            "avg_precision": float(r["avg_precision"]),
            "brier": float(r["brier"]),
            "tn": int(r["tn"]), "fp": int(r["fp"]), "fn": int(r["fn"]), "tp": int(r["tp"]),
        }

    agents = pd.read_csv(
        REPO / "runs" / "2026-09-17_catalog_v2" / "results" / "agent_oof_summary.csv"
    )
    flags = pd.read_csv(
        REPO / "runs" / "2026-09-17_catalog_v2" / "results" / "label_adjacent_flag_ablation.csv"
    )
    loo = pd.read_csv(
        REPO / "runs" / "2026-09-17_catalog_v2" / "results" / "agent_leave_one_out.csv"
    )
    folds = pd.read_csv(
        REPO / "runs" / "2026-09-17_catalog_v2" / "results" / "fold_composition.csv"
    )

    reported_run = json.loads(
        (REPO / "runs" / "2026-09-18_catalog_v3_rankblend" / "results" / "run_config.json")
        .read_text(encoding="utf-8")
    )
    numbers = {
        "protocol": {
            "v3_run": reported_run["run"],
            "v3_status": reported_run["status"],
            "canonical_parent": reported_run["canonical_parent"],
            "folds": reported_run["folds"],
            "seeds": SEEDS,
            "selection_seeds": OLD_SEEDS,
            "unseen_seeds": NEW_SEEDS,
            "headline_aggregation": (
                "mean of 8 per-seed meta-level OOF score vectors, then metrics on the mean vector"
            ),
            "fair_comparison": (
                "The delta table compares the Catalog-v2 baseline and the Catalog-v3 rank blend "
                "using the same mission-ID folds and 8-seed mean-vector protocol."
            ),
            "reconstruction_max_abs_error": {
                "npy": npy_max,
                "csv_scores": csv_max,
                "sklearn_vs_bootstrap_csv": float(saved_vs_recon),
            },
            # Recorded for the mission-ID run. The linked control uses physical-host folds.
            "shuffled_label_roc_auc": 0.4946,
            "physical_host_shuffle_control": reported_run["physical_host_shuffle_control"],
        },
        "sample": {
            "n": int(len(frame)),
            "n_positive": int(y.sum()),
            "n_negative": int((1 - y).sum()),
            "positive_rate": float(y.mean()),
            "n_hosts": n_hosts,
            "missions": {
                m: {"n": int(v["n"]), "n_positive": int(v["n_positive"])}
                for m, v in mission_counts.items()
            },
            "phase3_sha256_prefix": "e9941367cbf9",
        },
        "features": {
            "layers": layers,
            "depth_branch_extra": depth_features,
            "depth_branch_total": 115,
        },
        "mean_vector": {
            "baseline_v2": overlay_boot("baseline_v2", eval_base, boot),
            "C4_blend": {r["scope"]: compact(r) for r in eval_c4},
            "C3C1": {r["scope"]: compact(r) for r in eval_c3c1},
            "rank_blend_v3": overlay_boot("rank_blend_v3", eval_v3, boot),
        },
        "seed_summary": {
            "baseline_v2": seed_base,
            "C4_blend": seed_c4,
            "C3C1": seed_c3c1,
            "rank_blend_v3": seed_v3,
        },
        "paired_v3_vs_v2": paired_all,
        "selection_optimism_r99": optimism,
        "tess_p99_fp_counts": {
            "baseline_v2": int(tess_v2["p99_fp"]),
            "rank_blend_v3": int(tess_v3["p99_fp"]),
            "note": (
                "TESS R@P0.99 is evaluated at a point with only three false positives; "
                "the metric is reported but is not used as a primary TESS claim."
            ),
        },
        "catalog_v2_nested_cv": nested_rows,
        "w9_variants": w9_rows,
        "agents": agents.to_dict("records"),
        "flag_ablation": flags.to_dict("records"),
        "leave_one_agent": loo.to_dict("records"),
        "fold_composition": folds.to_dict("records"),
    }

    out_path = OUT / "mission_id_numbers.json"
    out_path.write_text(json.dumps(numbers, indent=2, default=float))
    print("wrote", out_path)

    # console sanity
    v2 = numbers["mean_vector"]["baseline_v2"]["ALL"]
    v3 = numbers["mean_vector"]["rank_blend_v3"]["ALL"]
    p = paired_all["ALL"]["recall_at_p990"]
    print(
        f"pooled mean-vector  R99 {v2['recall_at_p990']:.4f} -> {v3['recall_at_p990']:.4f}  "
        f"PR {v2['pr_auc']:.4f} -> {v3['pr_auc']:.4f}  "
        f"ROC {v2['roc_auc']:.4f} -> {v3['roc_auc']:.4f}"
    )
    print(
        f"paired 8-seed R99  mean={p['mean']:+.4f}  2SE={p['two_se']:.4f}  "
        f"t={p['t']:.2f}  pass={p['passes_2se']}"
    )
    print(
        "TESS R@P0.98",
        f"{numbers['mean_vector']['baseline_v2']['TESS']['recall_at_p980']:.4f} ->",
        f"{numbers['mean_vector']['rank_blend_v3']['TESS']['recall_at_p980']:.4f}",
    )
    print("hosts", n_hosts, "n", len(frame), "pos", int(y.sum()))


if __name__ == "__main__":
    main()
