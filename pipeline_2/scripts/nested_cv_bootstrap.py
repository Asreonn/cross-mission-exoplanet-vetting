#!/usr/bin/env python3.12
"""nested_cv_bootstrap.py -- nested CV with host-blocked bootstrap intervals.

A locked held-out set leaves only n = 139 K2 rows for testing, so mission-level K2
intervals are wide. Nested cross-validation keeps every row and still removes the
optimism of choosing the best of several models on the same OOF vector:

    outer GroupKFold(K)                        <- evaluation
      within each outer training partition:
        inner GroupKFold(K)                    <- model and threshold selection
        best model / threshold chosen
        refit on the whole outer training partition
      outer test fold scored once

Each outer fold selects its own winner; the selected models are reported, since a
winner that changes across folds is direct evidence of selection noise. 95% intervals
come from a host-blocked bootstrap of the outer-fold OOF predictions (host_star_id
blocks are resampled, not rows).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    DEFAULT_EXCLUDED_META_AGENTS,
    N_FOLDS,
    PIPELINE_RESULTS_DIR,
    RANDOM_STATE,
)
from train_meta_model import build_model, feature_columns  # noqa: E402

META_OOF = PIPELINE_RESULTS_DIR / "meta_dataset_oof.csv"
OUT = PIPELINE_RESULTS_DIR / "nested_cv_bootstrap.csv"
# This stage is the paper's single source of truth for the headline number and for the one
# operating point every section reports at, so the vector and the choices behind it are
# persisted rather than only printed.
OUT_OOF = PIPELINE_RESULTS_DIR / "nested_cv_oof.csv"
OUT_SELECTION = PIPELINE_RESULTS_DIR / "nested_cv_selection.csv"
OUT_SUMMARY = PIPELINE_RESULTS_DIR / "nested_cv_summary.json"
CANDIDATES = ["logistic_meta", "lightgbm_meta", "extra_trees_meta"]


def best_f1_threshold(y: np.ndarray, s: np.ndarray) -> float:
    p, r, t = precision_recall_curve(y, s)
    f1 = np.divide(
        2 * p[:-1] * r[:-1],
        p[:-1] + r[:-1],
        out=np.zeros_like(p[:-1]),
        where=(p[:-1] + r[:-1]) > 0,
    )
    return float(t[int(np.argmax(f1))])


def recall_at_p99(y: np.ndarray, s: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    p, r, _ = precision_recall_curve(y, s)
    ok = p[:-1] >= 0.99
    return float(np.max(r[:-1] * ok)) if ok.any() else float("nan")


def group_bootstrap_ci(
    y: np.ndarray, s: np.ndarray, groups: np.ndarray, thr: float, n_boot: int, seed: int
) -> dict[str, tuple[float, float]]:
    """Host-blocked bootstrap: host_star_id blocks are resampled, not rows."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_group = {g: np.flatnonzero(groups == g) for g in uniq}
    aucs, f1s, r99s = [], [], []
    for _ in range(n_boot):
        picked = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_group[g] for g in picked])
        yb, sb = y[idx], s[idx]
        if len(np.unique(yb)) < 2:
            continue
        aucs.append(roc_auc_score(yb, sb))
        f1s.append(f1_score(yb, (sb >= thr).astype(int), zero_division=0))
        r99s.append(recall_at_p99(yb, sb))

    def ci(v: list[float]) -> tuple[float, float]:
        a = np.asarray([x for x in v if np.isfinite(x)])
        return (
            (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
            if len(a)
            else (np.nan, np.nan)
        )

    return {"roc_auc": ci(aucs), "f1": ci(f1s), "recall_at_p99": ci(r99s)}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Nested-CV with winner's-curse-corrected bootstrap CIs."
    )
    ap.add_argument("--outer-folds", type=int, default=N_FOLDS)
    ap.add_argument(
        "--inner-folds", type=int, default=3, help="inner selection folds"
    )
    ap.add_argument("--n-boot", type=int, default=400)
    ap.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = ap.parse_args()

    if not META_OOF.exists():
        print(f"ERROR: {META_OOF} not found.", file=sys.stderr)
        return 1

    df = pd.read_csv(META_OOF)
    feats = feature_columns(df, list(DEFAULT_EXCLUDED_META_AGENTS))
    y = df["target"].to_numpy()
    groups = df["host_star_id"].astype(str).to_numpy()

    print("=" * 78)
    print("NESTED CV + HOST-BLOCKED BOOTSTRAP")
    print("=" * 78)
    print(
        f"\n  n={len(df):,}  features={len(feats)}  outer={args.outer_folds} inner={args.inner_folds}  bootstrap={args.n_boot}"
    )
    print(
        "  Each outer fold selects its own model and threshold, so selection is inside the evaluation.\n"
    )

    nested_oof = np.zeros(len(df))
    nested_thr = np.zeros(len(df))
    picks: list[str] = []
    selection_rows: list[dict] = []

    outer = GroupKFold(n_splits=args.outer_folds)
    for k, (tr, te) in enumerate(outer.split(df[feats], y, groups), start=1):
        Xtr, ytr, gtr = df[feats].iloc[tr], y[tr], groups[tr]

        # --- inner: model and threshold selection (outer test unseen) ---
        inner_scores: dict[str, np.ndarray] = {}
        for name in CANDIDATES:
            o = np.zeros(len(tr))
            for itr, ite in GroupKFold(n_splits=args.inner_folds).split(Xtr, ytr, gtr):
                m = build_model(name, feats)
                m.fit(Xtr.iloc[itr], ytr[itr])
                o[ite] = m.predict_proba(Xtr.iloc[ite])[:, 1]
            inner_scores[name] = o

        win = max(CANDIDATES, key=lambda n: roc_auc_score(ytr, inner_scores[n]))
        thr = best_f1_threshold(ytr, inner_scores[win])
        picks.append(win)

        # --- outer test: refit the selected model on outer-train, score once ---
        final = build_model(win, feats)
        final.fit(Xtr, ytr)
        nested_oof[te] = final.predict_proba(df[feats].iloc[te])[:, 1]
        nested_thr[te] = thr
        ranked = sorted(CANDIDATES, key=lambda n: roc_auc_score(ytr, inner_scores[n]),
                        reverse=True)
        selection_rows.append({
            "outer_fold": k,
            "chosen_model": win,
            "chosen_threshold": thr,
            "inner_roc_auc": float(roc_auc_score(ytr, inner_scores[win])),
            "runner_up": ranked[1],
            "runner_up_inner_roc_auc": float(roc_auc_score(ytr, inner_scores[ranked[1]])),
            "margin_over_runner_up": float(
                roc_auc_score(ytr, inner_scores[win])
                - roc_auc_score(ytr, inner_scores[ranked[1]])
            ),
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
        })
        print(
            f"   outer fold {k}/{args.outer_folds}: selected={win:18s} threshold={thr:.4f}  outer-test n={len(te)}"
        )

    pooled_thr = float(np.median(nested_thr))
    print(f"\n  selected model per fold: {picks}")
    unstable = len(set(picks)) > 1
    print(
        f"  selection stability: {'unstable (the winner changes across folds)' if unstable else 'stable (same winner in every fold)'}"
    )

    rows = []
    for scope in ["ALL", *sorted(df["source_mission"].unique())]:
        m = (
            np.ones(len(df), dtype=bool)
            if scope == "ALL"
            else (df["source_mission"] == scope).to_numpy()
        )
        if len(np.unique(y[m])) < 2:
            continue
        auc = roc_auc_score(y[m], nested_oof[m])
        pred = (nested_oof[m] >= pooled_thr).astype(int)
        f1 = f1_score(y[m], pred, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y[m], pred, labels=[0, 1]).ravel()
        r99 = recall_at_p99(y[m], nested_oof[m])
        # Fully nested variant: score each row at the threshold its own outer fold chose,
        # which no row in that fold influenced. This carries no selection optimism at all,
        # so the gap between it and `f1` is the exact cost of quoting one deployable
        # threshold instead of five.
        pred_nested = (nested_oof[m] >= nested_thr[m]).astype(int)
        f1_nested = f1_score(y[m], pred_nested, zero_division=0)
        ci = group_bootstrap_ci(
            y[m], nested_oof[m], groups[m], pooled_thr, args.n_boot, args.seed
        )
        rows.append(
            {
                "scope": scope,
                "n": int(m.sum()),
                "roc_auc": auc,
                "roc_auc_lo": ci["roc_auc"][0],
                "roc_auc_hi": ci["roc_auc"][1],
                "f1": f1,
                "f1_lo": ci["f1"][0],
                "f1_hi": ci["f1"][1],
                "recall_at_p99": r99,
                "r99_lo": ci["recall_at_p99"][0],
                "r99_hi": ci["recall_at_p99"][1],
                "threshold": pooled_thr,
                "f1_fold_threshold": f1_nested,
                "f1_threshold_optimism": f1 - f1_nested,
                "precision": float(precision_score(y[m], pred, zero_division=0)),
                "recall": float(recall_score(y[m], pred, zero_division=0)),
                "avg_precision": float(average_precision_score(y[m], nested_oof[m])),
                "brier": float(brier_score_loss(y[m], nested_oof[m])),
                "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            }
        )

    out = pd.DataFrame(rows)
    out.insert(0, "selection", "nested (per-outer-fold)")
    out.to_csv(OUT, index=False)

    oof_frame = df[["row_index", "host_star_id", "source_mission", "target"]].copy()
    oof_frame["nested_oof"] = nested_oof
    oof_frame["fold_threshold"] = nested_thr
    oof_frame.to_csv(OUT_OOF, index=False)

    selection = pd.DataFrame(selection_rows)
    selection.to_csv(OUT_SELECTION, index=False)

    OUT_SUMMARY.write_text(
        json.dumps({
            "canonical_threshold": pooled_thr,
            "threshold_rule": "median of the five inner-loop thresholds",
            "model_votes": {name: picks.count(name) for name in sorted(set(picks))},
            "selection_stable": not unstable,
            "picks_by_fold": picks,
            "outer_folds": args.outer_folds,
            "inner_folds": args.inner_folds,
            "n_bootstrap": args.n_boot,
            "seed": args.seed,
            "n_meta_features": len(feats),
            "candidates": CANDIDATES,
            "dataset": str(META_OOF),
        }, indent=2),
        encoding="utf-8",
    )

    pooled_row = out[out["scope"] == "ALL"].iloc[0]
    print(f"\n  threshold chosen in the inner layer: F1 (pooled threshold) {pooled_row['f1']:.4f} vs "
          f"F1 (per-fold threshold) {pooled_row['f1_fold_threshold']:.4f} "
          f"-> optimism {pooled_row['f1_threshold_optimism']:+.4f}")
    print("\n[nested-CV results, 95% host-blocked bootstrap intervals]")
    for _, r in out.iterrows():
        print(
            f"   {r['scope']:7s} n={r['n']:5d}  AUC {r['roc_auc']:.4f} [{r['roc_auc_lo']:.4f}, {r['roc_auc_hi']:.4f}]"
            f"   R@P99 {r['recall_at_p99']:.4f} [{r['r99_lo']:.4f}, {r['r99_hi']:.4f}]"
        )

    print("\n  Every row is used exactly once as outer test")
    print(
        f"  (the held-out split leaves K2 n=139; here n={int(out[out.scope == 'K2']['n'].iloc[0]) if (out.scope == 'K2').any() else 0})."
    )
    print(f"\nsaved: {OUT.name}, {OUT_OOF.name}, {OUT_SELECTION.name}, {OUT_SUMMARY.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
