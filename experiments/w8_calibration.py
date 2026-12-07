#!/usr/bin/env python3
"""W8 -- calibration and mission-specific thresholds.

Quantifies how much of the achievable pooled gain is available from calibration and
thresholding alone (no ranking improvement is claimed).  Reuses the cached strict-OOF
baseline vectors (seeds 42/1337/2023, `w6_baseline_oof.npz`) so no model is refit.

Sections:
  1. per-scope threshold invariance of R@P0.99 (the metric already optimises the threshold)
  2. one global threshold vs three per-mission thresholds at pooled precision >= 0.99
  3. strictly out-of-fold Platt / isotonic calibration (global and per-mission)
  4. per-mission Brier and ECE before/after
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "harness"))
from harness import (  # noqa: E402
    Harness,
    MISSIONS,
    evaluate,
    recall_at_precision,
    threshold_at_precision,
)

SEEDS = (42, 1337, 2023)
CACHE = REPO / "experiments" / "w6_baseline_oof.npz"
OUT = REPO / "experiments" / "reports" / "w8_calibration.json"
P_FLOOR = 0.99
EPS = 1e-6


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def scope_mask(mission: np.ndarray, scope: str) -> np.ndarray:
    return np.ones(len(mission), dtype=bool) if scope == "ALL" else mission == scope


def brute_force_recall(y: np.ndarray, s: np.ndarray, floor: float = P_FLOOR) -> float:
    """Explicit per-scope threshold sweep: max recall over thresholds with precision>=floor."""
    best = 0.0
    for t in np.unique(s):
        pred = s >= t
        tp = int(((pred) & (y == 1)).sum())
        fp = int(((pred) & (y == 0)).sum())
        if tp + fp == 0:
            continue
        if tp / (tp + fp) >= floor:
            best = max(best, tp / int((y == 1).sum()))
    return best


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error, equal-width bins on [0,1]."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, EPS, 1 - EPS)
    return np.log(q / (1 - q))


def prefix_tp_fp(s: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.concatenate([[0], np.cumsum(ys == 1)])
    fp = np.concatenate([[0], np.cumsum(ys == 0)])
    return tp, fp


def thresholds_from_k(ks: dict[str, int], s: np.ndarray, mission: np.ndarray) -> dict:
    """Score threshold per mission corresponding to selecting the top-k rows."""
    out = {}
    for m, k in ks.items():
        sm = s[mission == m]
        if k <= 0:
            out[m] = float("inf")
        else:
            out[m] = float(np.sort(sm)[::-1][k - 1])
    return out


def apply_mission_thresholds(s: np.ndarray, mission: np.ndarray, thr: dict) -> np.ndarray:
    pred = np.zeros(len(s), dtype=bool)
    for m in MISSIONS:
        pred |= (mission == m) & (s >= thr[m])
    return pred


def precision_recall(y: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    pos = int((y == 1).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / pos if pos else float("nan")
    return prec, rec


def joint_mission_optimizer(s: np.ndarray, y: np.ndarray, mission: np.ndarray,
                            target: float = P_FLOOR) -> dict:
    """Exact optimum of three per-mission thresholds at a fixed pooled precision target.

    Max pooled recall s.t. pooled precision >= target.  With the constraint written as
    TP >= r*FP (r = target/(1-target)) the problem is separable: for a fixed per-mission FP
    the best per-mission TP is its staircase frontier, so enumerating the (small) frontier
    combinations is exact.  Verified against a Lagrangian sweep and multi-start local search.
    """
    r = target / (1.0 - target)
    frontier = {}
    for m in MISSIONS:
        sm, ym = s[mission == m], y[mission == m]
        order = np.argsort(-sm, kind="mergesort")
        ys = ym[order]
        tp = np.concatenate([[0], np.cumsum(ys == 1)])
        fp = np.concatenate([[0], np.cumsum(ys == 0)])
        best_at_fp: dict[int, tuple[int, int]] = {}
        for k, (f, t) in enumerate(zip(fp, tp)):
            if f not in best_at_fp or t > best_at_fp[f][0]:
                best_at_fp[f] = (int(t), k)
        xs = sorted(best_at_fp)
        fx, tx, kx, run = [], [], [], -1
        for f in xs:
            t, k = best_at_fp[f]
            if t > run:
                fx.append(f); tx.append(t); kx.append(k); run = t
        frontier[m] = (np.array(fx, dtype=float), np.array(tx, dtype=float),
                       np.array(kx, dtype=int))

    fk, tk, kk = frontier["Kepler"]
    f2, t2, k2 = frontier["K2"]
    ft, tt, kt = frontier["TESS"]
    best = None
    for i in range(len(f2)):
        for j in range(len(ft)):
            tp2, fp2 = t2[i] + tt[j], f2[i] + ft[j]
            eligible = (tk - r * fk) >= (r * fp2 - tp2)
            if not eligible.any():
                continue
            a = int(np.argmax(np.where(eligible, tk, -1.0)))
            tp, fp = tp2 + tk[a], fp2 + fk[a]
            if best is None or tp > best[0]:
                best = (tp, fp, {"Kepler": int(kk[a]), "K2": int(k2[i]), "TESS": int(kt[j])})
    tp, fp, ks = best
    return {"ks": ks, "thresholds": thresholds_from_k(ks, s, mission),
            "exact": True, "tp": int(tp), "fp": int(fp),
            "pooled_recall": float(tp / y.sum()),
            "pooled_precision": float(tp / (tp + fp))}



def single_map_calibrate(s: np.ndarray, y: np.ndarray, mission: np.ndarray,
                         kind: str, per_mission: bool) -> np.ndarray:
    """One monotone map per scope fitted on ALL rows (not OOF).  Used only to demonstrate
    the theoretical monotonicity of the metrics, never to report a performance number."""
    z = logit(s)
    out = np.empty_like(s)

    def fit_predict(x_tr, y_tr, x_te):
        if kind == "platt":
            lr = LogisticRegression(solver="lbfgs", max_iter=2000)
            lr.fit(x_tr.reshape(-1, 1), y_tr)
            return lr.predict_proba(x_te.reshape(-1, 1))[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(x_tr, y_tr)
        return iso.predict(x_te)

    if not per_mission:
        out[:] = fit_predict(z, y, z)
    else:
        for m in MISSIONS:
            mask = mission == m
            out[mask] = fit_predict(z[mask], y[mask], z[mask])
    return out


def oof_calibrate(s: np.ndarray, y: np.ndarray, mission: np.ndarray, folds,
                  kind: str, per_mission: bool) -> np.ndarray:
    """Strictly out-of-fold calibration: the calibrator for an evaluation fold is fitted only
    on rows outside that fold (and, when per_mission, only on that mission's rows)."""
    out = np.full(len(s), np.nan)
    z = logit(s)

    def fit_predict(kind_: str, x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray):
        if kind_ == "platt":
            lr = LogisticRegression(solver="lbfgs", max_iter=2000)
            lr.fit(x_tr.reshape(-1, 1), y_tr)
            return lr.predict_proba(x_te.reshape(-1, 1))[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(x_tr, y_tr)
        return iso.predict(x_te)

    for tr, te in folds:
        if not per_mission:
            out[te] = fit_predict(kind, z[tr], y[tr], z[te])
        else:
            for m in MISSIONS:
                trm = tr[mission[tr] == m]
                tem = te[mission[te] == m]
                if len(tem) == 0:
                    continue
                out[tem] = fit_predict(kind, z[trm], y[trm], z[tem])
    assert not np.isnan(out).any(), "calibration left rows unscored"
    return out


def cross_mission_flip_rate(raw: np.ndarray, cal: np.ndarray,
                            mission: np.ndarray) -> float:
    """Fraction of cross-mission row pairs whose relative order is reversed."""
    flips, total = 0, 0
    for i, a in enumerate(MISSIONS):
        for b in MISSIONS[i + 1:]:
            ma, mb = mission == a, mission == b
            sa, sb = raw[ma][:, None], raw[mb][None, :]
            ca, cb = cal[ma][:, None], cal[mb][None, :]
            before = np.sign(sa - sb)
            after = np.sign(ca - cb)
            flips += int((before != after).sum())
            total += before.size
    return flips / total


def scope_metrics_for(y: np.ndarray, s: np.ndarray, mission: np.ndarray) -> dict:
    rows = evaluate_from_arrays(y, s, mission)
    return {r["scope"]: r for r in rows}


def evaluate_from_arrays(y: np.ndarray, s: np.ndarray, mission: np.ndarray) -> list[dict]:
    out = []
    for scope in ("ALL", *MISSIONS):
        m = scope_mask(mission, scope)
        if m.sum() == 0 or len(np.unique(y[m])) < 2:
            continue
        out.append({
            "scope": scope,
            "n": int(m.sum()),
            "n_positive": int(y[m].sum()),
            "roc_auc": float(roc_auc_score(y[m], s[m])),
            "pr_auc": float(average_precision_score(y[m], s[m])),
            "recall_at_p990": float(recall_at_precision(y[m], s[m], P_FLOOR)),
        })
    return out


def calib_report(y: np.ndarray, s: np.ndarray, mission: np.ndarray) -> dict:
    rows = evaluate_from_arrays(y, s, mission)
    briers, eces = {}, {}
    for m in MISSIONS:
        mask = mission == m
        briers[m] = brier(y[mask], s[mask])
        eces[m] = ece(y[mask], s[mask])
    mask = np.ones(len(y), dtype=bool)
    briers["ALL"] = brier(y[mask], s[mask])
    eces["ALL"] = ece(y[mask], s[mask])
    return {"metrics": rows, "brier": briers, "ece": eces}


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main() -> None:
    h = Harness()
    y = h.y
    mission = h.frame["source_mission"].to_numpy()
    groups = h.groups.to_numpy()

    z = np.load(CACHE, allow_pickle=True)
    assert list(z["seeds"]) == list(SEEDS) and z["vectors"].shape[1] == len(y)
    V = z["vectors"].reshape(len(SEEDS), -1)
    mean_v = V.mean(axis=0)
    print(f"loaded baseline OOF vectors {V.shape} from {CACHE.name}", flush=True)

    payload: dict = {"meta": {
        "baseline_source": CACHE.name,
        "seeds": list(SEEDS),
        "primary_vector": "mean of the three per-seed strict-OOF vectors",
        "precision_floor": P_FLOOR,
        "note": ("calibration/threshold study only; no ranking improvement is claimed"),
    }}

    # ------------------------------------------------------------------
    # 1. per-scope threshold invariance of R@P0.99
    # ------------------------------------------------------------------
    inv = {}
    for scope in ("ALL", *MISSIONS):
        m = scope_mask(mission, scope)
        harness_val = float(recall_at_precision(y[m], mean_v[m], P_FLOOR))
        brute = brute_force_recall(y[m], mean_v[m], P_FLOOR)
        # any strictly monotone transform must leave it unchanged
        mono = float(recall_at_precision(y[m], np.exp(mean_v[m]), P_FLOOR))
        inv[scope] = {
            "harness_recall_at_p990": harness_val,
            "explicit_threshold_sweep": brute,
            "monotone_transform": mono,
            "max_abs_diff": max(abs(harness_val - brute), abs(harness_val - mono)),
        }
    payload["threshold_invariance"] = inv
    print("1. threshold invariance max diff:",
          max(v["max_abs_diff"] for v in inv.values()), flush=True)

    # 1b. monotone-map invariance, demonstrated with a single map per scope (the guarantee
    # only holds when one map is shared; strict OOF forces a different map per fold, which
    # is measured separately in section 3).
    single = {}
    for kind, pm, label in (("platt", False, "platt_global_single_map"),
                            ("isotonic", False, "isotonic_global_single_map"),
                            ("platt", True, "platt_per_mission_single_map"),
                            ("isotonic", True, "isotonic_per_mission_single_map")):
        cal = single_map_calibrate(mean_v, y, mission, kind, pm)
        after = {r["scope"]: r for r in evaluate_from_arrays(y, cal, mission)}
        before = {r["scope"]: r for r in evaluate_from_arrays(y, mean_v, mission)}
        single[label] = {
            "max_abs_diff": {sc: {
                "roc_auc": abs(after[sc]["roc_auc"] - before[sc]["roc_auc"]),
                "pr_auc": abs(after[sc]["pr_auc"] - before[sc]["pr_auc"]),
                "recall_at_p990": abs(after[sc]["recall_at_p990"] - before[sc]["recall_at_p990"]),
            } for sc in after},
            "cross_mission_flip_rate": cross_mission_flip_rate(mean_v, cal, mission),
        }
    payload["monotone_single_map_invariance"] = single
    print("1b. single-map invariance:",
          {k: round(max(v["max_abs_diff"][sc]["recall_at_p990"] for sc in v["max_abs_diff"]), 6)
           for k, v in single.items()}, flush=True)

    # baseline seed spread on the primary metric, for the acceptance comparison
    base_seed_metrics = [evaluate_from_arrays(y, V[i], mission) for i in range(len(SEEDS))]
    payload["baseline_seed_spread"] = {
        sc: {
            "recall_at_p990": [next(r for r in rows if r["scope"] == sc)["recall_at_p990"]
                               for rows in base_seed_metrics],
            "roc_auc": [next(r for r in rows if r["scope"] == sc)["roc_auc"]
                        for rows in base_seed_metrics],
        } for sc in ("ALL", *MISSIONS)
    }

    # ------------------------------------------------------------------
    # 2. global threshold vs three per-mission thresholds at pooled P>=0.99
    # ------------------------------------------------------------------
    thr_global = threshold_at_precision(y, mean_v, P_FLOOR)
    pred_global = mean_v >= thr_global
    g_prec, g_rec = precision_recall(y, pred_global)

    thr_marginal = {m: threshold_at_precision(y[mission == m], mean_v[mission == m], P_FLOOR)
                    for m in MISSIONS}
    pred_marginal = apply_mission_thresholds(mean_v, mission, thr_marginal)
    m_prec, m_rec = precision_recall(y, pred_marginal)

    joint = joint_mission_optimizer(mean_v, y, mission, P_FLOOR)
    pred_joint = apply_mission_thresholds(mean_v, mission, joint["thresholds"])
    j_prec, j_rec = precision_recall(y, pred_joint)

    def per_mission_recall(pred):
        return {m: precision_recall(y[mission == m], pred[mission == m])[1] for m in MISSIONS}

    def per_mission_precision(pred):
        return {m: precision_recall(y[mission == m], pred[mission == m])[0] for m in MISSIONS}

    g_pm, m_pm, j_pm = per_mission_recall(pred_global), per_mission_recall(pred_marginal), per_mission_recall(pred_joint)
    payload["threshold_schemes"] = {
        "global": {
            "threshold": float(thr_global), "pooled_precision": g_prec, "pooled_recall": g_rec,
            "per_mission_recall": g_pm, "per_mission_precision": per_mission_precision(pred_global),
        },
        "per_mission_marginal": {
            "thresholds": {k: float(v) for k, v in thr_marginal.items()},
            "pooled_precision": m_prec, "pooled_recall": m_rec,
            "per_mission_recall": m_pm, "per_mission_precision": per_mission_precision(pred_marginal),
        },
        "per_mission_joint_pooled_p099": {
            "thresholds": {k: float(v) for k, v in joint["thresholds"].items()},
            "pooled_precision": j_prec, "pooled_recall": j_rec,
            "exact_tp": joint["tp"], "exact_fp": joint["fp"],
            "per_mission_recall": j_pm, "per_mission_precision": per_mission_precision(pred_joint),
        },
        "recall_lost_by_global_vs_joint": {m: g_pm[m] - j_pm[m] for m in MISSIONS},
        "recall_lost_by_global_vs_marginal": {m: g_pm[m] - m_pm[m] for m in MISSIONS},
    }
    print("2. global pooled prec/rec %.4f/%.4f  joint %.4f/%.4f"
          % (g_prec, g_rec, j_prec, j_rec), flush=True)

    # ------------------------------------------------------------------
    # 3+4. calibration (Platt / isotonic, global / per-mission), OOF
    # ------------------------------------------------------------------
    base_report = calib_report(y, mean_v, mission)
    payload["baseline_calibration"] = base_report

    variants = {
        "platt_global": ("platt", False),
        "isotonic_global": ("isotonic", False),
        "platt_per_mission": ("platt", True),
        "isotonic_per_mission": ("isotonic", True),
    }

    calib_results = {}
    per_seed_rows = []
    for name, (kind, pm) in variants.items():
        # multi-seed: calibrate each seed vector and the mean vector
        vecs = [V[i] for i in range(len(SEEDS))] + [mean_v]
        reports, flips, deltas = [], [], []
        for s in vecs:
            cal = oof_calibrate(s, y, mission, h.folds, kind, pm)
            reports.append(calib_report(y, cal, mission))
            flips.append(cross_mission_flip_rate(s, cal, mission))
            # pooled delta vs the same vector before calibration
            before = evaluate_from_arrays(y, s, mission)[0]
            after = reports[-1]["metrics"][0]
            deltas.append({k: after[k] - before[k] for k in ("roc_auc", "pr_auc", "recall_at_p990")})
        mean_rep = reports[-1]
        calib_results[name] = {
            "kind": kind,
            "per_mission": pm,
            "pooled_before": {k: evaluate_from_arrays(y, mean_v, mission)[0][k]
                              for k in ("roc_auc", "pr_auc", "recall_at_p990")},
            "pooled_after": {r["scope"]: r for r in mean_rep["metrics"]}["ALL"],
            "per_mission_after": {r["scope"]: r for r in mean_rep["metrics"] if r["scope"] != "ALL"},
            "brier": mean_rep["brier"],
            "ece": mean_rep["ece"],
            "cross_mission_flip_rate": {"mean": float(np.mean(flips)),
                                        "per_seed": [float(x) for x in flips[:-1]],
                                        "mean_vector": float(flips[-1])},
            "pooled_metric_delta_vs_uncalibrated": {
                "mean": {k: float(np.mean([d[k] for d in deltas])) for k in deltas[0]},
                "per_seed": [{k: float(d[k]) for k in d} for d in deltas[:-1]],
                "mean_vector": {k: float(deltas[-1][k]) for k in deltas[-1]},
            },
        }
        per_seed_rows.append({"variant": name, **calib_results[name]})
        print(f"3. {name}: pooled R@P99 {calib_results[name]['pooled_before']['recall_at_p990']:.4f}"
              f" -> {calib_results[name]['pooled_after']['recall_at_p990']:.4f}"
              f"  flip={flips[-1]:.4f}", flush=True)

    payload["calibration"] = calib_results

    # ------------------------------------------------------------------
    # assemble harness-compatible records and save
    # ------------------------------------------------------------------
    def record(variant: str, note: str, metrics_rows: list[dict], extra: dict) -> dict:
        return {
            "variant": variant,
            "note": note,
            "n_features": len(h.feature_names),
            "seeds": list(SEEDS),
            "metrics_mean_vector": metrics_rows,
            "per_seed": [],
            "seed_spread": {},
            "w8_extra": extra,
        }

    h.results.append(record(
        "w8_baseline_reference",
        "cached strict-OOF LightGBM baseline, mean of seeds 42/1337/2023",
        base_report["metrics"],
        {"brier": base_report["brier"], "ece": base_report["ece"]},
    ))
    for name in variants:
        cr = calib_results[name]
        metrics_rows = [cr["pooled_after"]] + list(cr["per_mission_after"].values())
        h.results.append(record(
            f"w8_{name}",
            f"strictly OOF {cr['kind']} calibration, per_mission={cr['per_mission']}",
            metrics_rows,
            {
                "pooled_before": cr["pooled_before"],
                "brier": cr["brier"],
                "ece": cr["ece"],
                "cross_mission_flip_rate": cr["cross_mission_flip_rate"],
                "pooled_metric_delta_vs_uncalibrated": cr["pooled_metric_delta_vs_uncalibrated"],
            },
        ))

    h.save(OUT)
    # h.save writes the harness skeleton; merge in the full calibration payload
    saved = json.loads(OUT.read_text())
    saved.update(payload)
    OUT.write_text(json.dumps(saved, indent=2, default=float))
    print("wrote", OUT, flush=True)
    print(h.table().to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
