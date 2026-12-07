#!/usr/bin/env python3.12
"""Domain-shift and simple adaptation study across Kepler, K2, and TESS.

SUPERSEDED. The leave-one-mission-out arm here shares the agent layer across the split:
A1-A8 were fitted on all three missions, so the held-out mission leaks into its own test
features and the transfer number comes out optimistic (TESS 0.8998 against 0.7373 once the
agents are refitted inside each split). Section 4.3 reports run_clean_lomo.py instead, which
runs both arms with an identical meta-model so the gap measures the leakage and nothing else.

The feature-shift half of this script (PSI, mean shift, std ratio) is unaffected and still
current. The LOMO table it writes goes to SUPERSEDED/ so no live path can pick it up;
tests/test_superseded_isolation.py enforces that.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

CASE_STUDIES = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CASE_STUDIES))

from research_extension_utils import META_DATASET, REPO_ROOT, ensure_results, numeric_feature_frame, write_markdown_table  # noqa: E402


CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS = ensure_results(CASE_DIR)
RANDOM_STATE = 20260517


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) < 20 or len(actual) < 20:
        return np.nan
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    e_counts, _ = np.histogram(expected, bins=edges)
    a_counts, _ = np.histogram(actual, bins=edges)
    e_pct = np.clip(e_counts / max(e_counts.sum(), 1), 1e-6, 1)
    a_pct = np.clip(a_counts / max(a_counts.sum(), 1), 1e-6, 1)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def rank_normalize_by_mission(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = df.copy()
    for mission, idx in out.groupby("source_mission").groups.items():
        ranks = out.loc[idx, features].rank(method="average", pct=True)
        out.loc[idx, features] = ranks
    return out


def evaluate_holdout(df: pd.DataFrame, features: list[str], held_mission: str, mode: str) -> dict[str, float | str | int]:
    train = df[df["source_mission"] != held_mission].copy()
    test = df[df["source_mission"] == held_mission].copy()
    X_train = train[features].replace([np.inf, -np.inf], np.nan)
    X_test = test[features].replace([np.inf, -np.inf], np.nan)
    med = X_train.median()
    X_train = X_train.fillna(med).fillna(0)
    X_test = X_test.fillna(med).fillna(0)
    y_train = train["target"].astype(int).to_numpy()
    y_test = test["target"].astype(int).to_numpy()
    model = ExtraTreesClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=8,
    )
    model.fit(X_train, y_train)
    scores = model.predict_proba(X_test)[:, 1]
    pred = (scores >= 0.5).astype(int)
    return {
        "held_mission": held_mission,
        "mode": mode,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "avg_precision": float(average_precision_score(y_test, scores)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
    }


def main() -> None:
    df = pd.read_csv(META_DATASET)
    X = numeric_feature_frame(df, drop={"row_index", "host_star_id", "target"})
    corr = X.apply(lambda s: abs(np.corrcoef(s.to_numpy(dtype=float), df["target"].to_numpy(dtype=float))[0, 1]) if s.nunique() > 1 else 0.0)
    features = corr.sort_values(ascending=False).head(80).index.tolist()
    work = pd.concat([df[["row_index", "source_mission", "target"]], X[features]], axis=1)

    shift_rows = []
    for mission in sorted(work["source_mission"].unique()):
        actual = work[work["source_mission"] == mission]
        expected = work[work["source_mission"] != mission]
        for feature in features:
            a = actual[feature].to_numpy(dtype=float)
            e = expected[feature].to_numpy(dtype=float)
            shift_rows.append(
                {
                    "held_mission": mission,
                    "feature": feature,
                    "psi": psi(e, a),
                    "mean_delta": float(np.nanmean(a) - np.nanmean(e)),
                    "std_ratio": float(np.nanstd(a) / max(np.nanstd(e), 1e-9)),
                }
            )
    shift = pd.DataFrame(shift_rows).sort_values("psi", ascending=False)
    shift.to_csv(RESULTS / "feature_shift_metrics.csv", index=False)

    ranked = rank_normalize_by_mission(work, features)
    rows = []
    for mission in sorted(work["source_mission"].unique()):
        rows.append(evaluate_holdout(work, features, mission, "raw_features"))
        rows.append(evaluate_holdout(ranked, features, mission, "mission_rank_normalized"))
    results = pd.DataFrame(rows)
    # Not RESULTS/: this table is superseded and must not re-enter the live tree.
    archive = REPO_ROOT / "archive/superseded" / "case_23_domain_adaptation"
    archive.mkdir(parents=True, exist_ok=True)
    results.to_csv(archive / "leave_one_mission_results.csv", index=False)
    print("  LOMO table written to SUPERSEDED/ -- section 4.3 reports run_clean_lomo.py")

    top_shift = shift.groupby("held_mission", as_index=False).head(15)
    top_shift.to_csv(RESULTS / "top_shift_features_by_mission.csv", index=False)
    write_markdown_table(RESULTS / "domain_adaptation_summary.md", "Case 23 Domain Adaptation", results)
    print(f"Saved Case 23 results to {RESULTS}")


if __name__ == "__main__":
    main()
