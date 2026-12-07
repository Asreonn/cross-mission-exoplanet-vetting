#!/usr/bin/env python3.12
"""Mission-aware decision threshold — tests the hypothesis raised in draft 5.4.

The decision-trace analysis (case 28) observed that TESS false negatives cluster
just below a globally-tuned threshold, and suggested a per-mission threshold
would recover some of the TESS gap. That was a hypothesis, not a result. This
script tests it.

Two design choices keep the comparison unbiased:

1. **Cross-fitted threshold selection.** Picking a threshold on the same
   predictions you evaluate it on is optimistic, and the optimism is larger for
   the more flexible policy -- exactly the policy under test. Every threshold
   here is chosen on out-of-fold data and applied to a fold it never saw.
2. **Grouped bootstrap.** Sibling planets share a host star, so a naive
   bootstrap understates the interval. Resampling is by host.

It also decomposes the TESS gap into a ranking component and a threshold
component, because a threshold cannot repair a ranking deficit and the paper
should not imply otherwise.

Run:
    python3.12 case_studies/case_29_mission_aware_threshold/scripts/run_mission_aware_threshold.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

CASE_STUDIES = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CASE_STUDIES))

from research_extension_utils import REPO_ROOT, ensure_results  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "pipeline_2" / "scripts"))
from config import N_FOLDS, RANDOM_STATE  # noqa: E402

# The shared figure standard: one resolution, and type scaled to each
# figure's width so every figure prints at the same size (see
# paper_figures_english/scripts/figure_style.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[3]
                       / "case_studies"))
from figure_style import DPI, pt, size  # noqa: E402

CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS = ensure_results(CASE_DIR)
FIGURE_DIR = REPO_ROOT / "paper_figures_english"

META_PREDICTIONS = (
    REPO_ROOT / "pipeline_2" / "results" / "meta_model_oof_predictions.csv"
)
SELECTED_META = "lightgbm_meta_oof"
MISSIONS = ["Kepler", "K2", "TESS"]
N_BOOTSTRAP = 2000


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Threshold maximising F1, searched over the observed score values."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    candidates = np.unique(np.quantile(scores, np.linspace(0.001, 0.999, 400)))
    f1_values = [
        f1_score(y_true, (scores >= t).astype(int), zero_division=0) for t in candidates
    ]
    return float(candidates[int(np.argmax(f1_values))])


def cross_fitted_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    """Assign each row a decision under both threshold policies, out-of-sample.

    For every fold the thresholds come from the other folds only, so neither
    policy gets to see the rows it is scored on.
    """
    y = frame["target"].to_numpy()
    scores = frame[SELECTED_META].to_numpy()
    missions = frame["source_mission"].to_numpy()
    groups = frame["host_star_id"].to_numpy()

    out = frame.copy()
    out["pred_global"] = -1
    out["pred_mission"] = -1
    out["threshold_global"] = np.nan
    out["threshold_mission"] = np.nan

    splitter = StratifiedGroupKFold(
        n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(scores.reshape(-1, 1), y, groups)
    ):
        global_threshold = best_f1_threshold(y[train_idx], scores[train_idx])
        out.iloc[test_idx, out.columns.get_loc("pred_global")] = (
            scores[test_idx] >= global_threshold
        ).astype(int)
        out.iloc[test_idx, out.columns.get_loc("threshold_global")] = global_threshold

        for mission in MISSIONS:
            train_mask = train_idx[missions[train_idx] == mission]
            test_mask = test_idx[missions[test_idx] == mission]
            if len(test_mask) == 0:
                continue
            # Fall back to the global threshold if a mission is too small to fit one.
            threshold = (
                best_f1_threshold(y[train_mask], scores[train_mask])
                if len(train_mask) >= 50 and len(np.unique(y[train_mask])) == 2
                else global_threshold
            )
            out.iloc[test_mask, out.columns.get_loc("pred_mission")] = (
                scores[test_mask] >= threshold
            ).astype(int)
            out.iloc[test_mask, out.columns.get_loc("threshold_mission")] = threshold
        print(f"  fold {fold + 1}: global threshold {global_threshold:.4f}")

    assert (out["pred_global"] >= 0).all() and (out["pred_mission"] >= 0).all()
    return out


def score_table(out: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scope in ["ALL"] + MISSIONS:
        subset = out if scope == "ALL" else out[out["source_mission"] == scope]
        for policy, column in (
            ("global", "pred_global"),
            ("mission_aware", "pred_mission"),
        ):
            y, pred = subset["target"], subset[column]
            rows.append(
                {
                    "scope": scope,
                    "policy": policy,
                    "n": len(subset),
                    "threshold_mean": round(
                        float(
                            subset[
                                f"threshold_{'global' if policy == 'global' else 'mission'}"
                            ].mean()
                        ),
                        4,
                    ),
                    "precision": round(
                        float(precision_score(y, pred, zero_division=0)), 4
                    ),
                    "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
                    "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
                }
            )
    return pd.DataFrame(rows)


def grouped_bootstrap_delta(
    out: pd.DataFrame, scope: str, rng_seed: int = RANDOM_STATE
) -> dict:
    """Bootstrap CI for mission-aware minus global F1, resampling whole hosts."""
    subset = out if scope == "ALL" else out[out["source_mission"] == scope]
    hosts = subset["host_star_id"].to_numpy()
    unique_hosts = np.unique(hosts)
    by_host = {host: np.flatnonzero(hosts == host) for host in unique_hosts}

    y = subset["target"].to_numpy()
    global_pred = subset["pred_global"].to_numpy()
    mission_pred = subset["pred_mission"].to_numpy()

    rng = np.random.default_rng(rng_seed)
    deltas = np.empty(N_BOOTSTRAP)
    for i in range(N_BOOTSTRAP):
        picked = rng.choice(unique_hosts, size=len(unique_hosts), replace=True)
        idx = np.concatenate([by_host[h] for h in picked])
        deltas[i] = f1_score(y[idx], mission_pred[idx], zero_division=0) - f1_score(
            y[idx], global_pred[idx], zero_division=0
        )
    low, high = np.percentile(deltas, [2.5, 97.5])
    observed = f1_score(y, mission_pred, zero_division=0) - f1_score(
        y, global_pred, zero_division=0
    )
    return {
        "scope": scope,
        "delta_f1": round(float(observed), 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
        "significant": bool(low > 0 or high < 0),
    }


def mcnemar(out: pd.DataFrame, scope: str) -> dict:
    """Paired test on the rows where the two policies actually disagree."""
    from scipy.stats import binomtest

    subset = out if scope == "ALL" else out[out["source_mission"] == scope]
    y = subset["target"].to_numpy()
    global_correct = subset["pred_global"].to_numpy() == y
    mission_correct = subset["pred_mission"].to_numpy() == y
    mission_only = int((mission_correct & ~global_correct).sum())
    global_only = int((global_correct & ~mission_correct).sum())
    discordant = mission_only + global_only
    p_value = (
        float(binomtest(mission_only, discordant, 0.5).pvalue) if discordant else 1.0
    )
    return {
        "scope": scope,
        "mission_aware_only_correct": mission_only,
        "global_only_correct": global_only,
        "p_value": float(f"{p_value:.4g}"),
    }


def gap_decomposition(out: pd.DataFrame) -> pd.DataFrame:
    """How much of the TESS deficit is ranking, and how much is the threshold?

    A threshold can only trade precision against recall along a fixed ROC curve.
    If TESS ranking is worse, no threshold recovers it -- so report both.
    """
    rows = []
    for mission in MISSIONS:
        subset = out[out["source_mission"] == mission]
        y, scores = subset["target"], subset[SELECTED_META]
        # Best achievable F1 with a perfectly-tuned, in-sample threshold: the
        # ceiling any threshold policy could reach for this mission's ranking.
        oracle_threshold = best_f1_threshold(y.to_numpy(), scores.to_numpy())
        rows.append(
            {
                "mission": mission,
                "n": len(subset),
                "roc_auc": round(float(roc_auc_score(y, scores)), 4),
                "f1_global_threshold": round(
                    float(f1_score(y, subset["pred_global"], zero_division=0)), 4
                ),
                "f1_mission_threshold": round(
                    float(f1_score(y, subset["pred_mission"], zero_division=0)), 4
                ),
                "f1_oracle_threshold": round(
                    float(
                        f1_score(
                            y, (scores >= oracle_threshold).astype(int), zero_division=0
                        )
                    ),
                    4,
                ),
            }
        )
    table = pd.DataFrame(rows)
    # Headroom a threshold policy could still capture vs headroom it never can.
    table["threshold_headroom"] = (
        table["f1_oracle_threshold"] - table["f1_global_threshold"]
    ).round(4)
    return table


def make_figure(
    scores: pd.DataFrame, decomposition: pd.DataFrame, deltas: list[dict]
) -> Path:
    """fig25: a negative result, drawn so it cannot be misread as a positive one."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=size(13.5, 5.4))
    scopes = ["ALL"] + MISSIONS

    # (a) paired F1, with the delta and its CI underneath each pair
    width = 0.36
    positions = np.arange(len(scopes))
    for offset, policy, color, label in (
        (-width / 2, "global", "#4a5568", "Global threshold"),
        (width / 2, "mission_aware", "#e53e3e", "Mission-aware threshold"),
    ):
        values = [
            float(scores[(scores["scope"] == s) & (scores["policy"] == policy)]["f1"].iloc[0])
            for s in scopes
        ]
        bars = left.bar(positions + offset, values, width, color=color, label=label)
        for bar, value in zip(bars, values):
            left.text(
                bar.get_x() + bar.get_width() / 2, value + 0.012, f"{value:.4f}",
                ha="center", fontsize=pt(8),
            )
    for position, scope in zip(positions, scopes):
        entry = next(d for d in deltas if d["scope"] == scope)
        # Red when the mission-aware policy is significantly WORSE. Colouring a
        # significant regression green would invert the finding.
        color = "#c53030" if entry["significant"] else "#718096"
        marker = "*" if entry["significant"] else ""
        # Below the axis, not inside the bars: at y = 0.055 this sat on top of
        # the dark bars it annotates and was unreadable in either colour.
        left.annotate(
            f"$\\Delta$F1 = {entry['delta_f1']:+.4f}{marker}\n"
            f"[{entry['ci_low']:+.4f}, {entry['ci_high']:+.4f}]",
            xy=(position, 0), xycoords=("data", "axes fraction"),
            xytext=(0, -34), textcoords="offset points",
            ha="center", va="top", fontsize=pt(7.8), color=color,
            annotation_clip=False,
        )
    left.set_xticks(positions)
    left.set_xticklabels(scopes)
    left.set_ylabel("F1 (cross-fitted threshold selection)")
    left.set_ylim(0, 1.18)
    left.set_title(
        "(a) Mission-aware thresholds are worse, not better\n"
        "* = 95% grouped-bootstrap CI excludes zero",
        fontsize=pt(10.5),
    )
    left.legend(frameon=False, fontsize=pt(9), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    left.spines[["top", "right"]].set_visible(False)

    # (b) where the TESS deficit actually lives: ranking quality, not the cut point
    positions = np.arange(len(decomposition))
    bars = right.bar(
        positions, decomposition["roc_auc"], 0.55,
        color=["#2b6cb0", "#2b6cb0", "#c53030"],
    )
    for bar, row in zip(bars, decomposition.itertuples()):
        right.text(
            bar.get_x() + bar.get_width() / 2, row.roc_auc + 0.0022,
            f"AUC {row.roc_auc:.4f}", ha="center", fontsize=pt(9), fontweight="bold",
        )
        right.text(
            bar.get_x() + bar.get_width() / 2, 0.929,
            f"F1 {row.f1_global_threshold:.4f}\nthreshold headroom\n{row.threshold_headroom:+.4f}",
            ha="center", fontsize=pt(8), color="white",
        )
    right.set_xticks(positions)
    right.set_xticklabels(decomposition["mission"])
    right.set_ylabel("OOF ROC-AUC (ranking quality)")
    # Must reach below TESS: with a 0.95 floor its bar vanishes and the
    # label lands outside the axes.
    right.set_ylim(0.925, 1.006)
    right.set_title(
        "(b) The TESS deficit is a ranking deficit\n"
        "headroom = everything a perfect threshold could still add",
        fontsize=pt(10.5),
    )
    right.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "Mission-aware thresholds do not recover the TESS gap: "
        "the hypothesis, tested and refuted",
        fontsize=pt(12),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    png = FIGURE_DIR / "fig25_mission_threshold.png"
    fig.savefig(png, dpi=DPI, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "fig25_mission_threshold.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {png.relative_to(REPO_ROOT)}")
    return png


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()

    frame = pd.read_csv(META_PREDICTIONS)
    print(f"[1/4] {len(frame):,} OOF predictions, model {SELECTED_META}")

    print("[2/4] Cross-fitted threshold selection")
    out = cross_fitted_predictions(frame)
    out.to_csv(RESULTS / "cross_fitted_decisions.csv", index=False)

    print("[3/4] Scoring and significance")
    scores = score_table(out)
    scores.to_csv(RESULTS / "threshold_policy_metrics.csv", index=False)
    print(scores.to_string(index=False))

    deltas = [grouped_bootstrap_delta(out, scope) for scope in ["ALL"] + MISSIONS]
    tests = [mcnemar(out, scope) for scope in ["ALL"] + MISSIONS]
    pd.DataFrame(deltas).to_csv(RESULTS / "bootstrap_delta_f1.csv", index=False)
    pd.DataFrame(tests).to_csv(RESULTS / "mcnemar_tests.csv", index=False)

    decomposition = gap_decomposition(out)
    decomposition.to_csv(RESULTS / "gap_decomposition.csv", index=False)
    print()
    print(decomposition.to_string(index=False))

    print("[4/4] Figure")
    if not args.no_figure:
        make_figure(scores, decomposition, deltas)

    tess_delta = next(d for d in deltas if d["scope"] == "TESS")
    summary = {
        "protocol": "cross-fitted threshold selection, grouped bootstrap by host star",
        "n_bootstrap": N_BOOTSTRAP,
        "delta_f1": {d["scope"]: d for d in deltas},
        "mcnemar": {t["scope"]: t for t in tests},
        "tess_threshold_headroom": float(
            decomposition.loc[
                decomposition["mission"] == "TESS", "threshold_headroom"
            ].iloc[0]
        ),
        "hypothesis_supported": bool(
            tess_delta["significant"] and tess_delta["delta_f1"] > 0
        ),
    }
    (RESULTS / "mission_threshold_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print("\n" + json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
