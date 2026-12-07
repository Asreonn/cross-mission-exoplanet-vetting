#!/usr/bin/env python3.12
"""Quantitative explanation study for final routed predictions."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

CASE_STUDIES = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CASE_STUDIES))

from research_extension_utils import META_DATASET, ensure_results, final_eval_predictions, numeric_feature_frame, write_markdown_table  # noqa: E402


CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS = ensure_results(CASE_DIR)
RANDOM_STATE = 20260517


def feature_group(name: str) -> str:
    if name.startswith("agent_1"):
        return "A1 periodicity"
    if name.startswith("agent_2") or "2_9" in name:
        return "A2 photometry/fusion"
    if name.startswith("agent_3"):
        return "A3 host star"
    if name.startswith("agent_4"):
        return "A4 plausibility"
    if name.startswith("agent_5"):
        return "A5 contamination"
    if name.startswith("agent_6"):
        return "A6 multi-system"
    if name.startswith("agent_7"):
        return "A7 signal quality"
    if name.startswith("agent_8"):
        return "A8 false-positive"
    if name.startswith("agent_9"):
        return "A9 transit diagnostic"
    if name.startswith("agent_10"):
        return "A10 centroid"
    if name.startswith("sys_"):
        return "system context"
    if name.startswith("log_") or name in {"period", "duration", "depth", "snr"}:
        return "transit scalars"
    if name.startswith("star_") or name in {"g_minus_k", "r_minus_k", "j_minus_k"}:
        return "stellar context"
    return "engineered physics"


def main() -> None:
    meta = pd.read_csv(META_DATASET)
    final = final_eval_predictions()
    routed = final[final["label"] == "ROUTED_ALL / router_discovery_f2"][["row_index", "score", "target", "prediction"]]
    work = meta.merge(routed, on="row_index", how="inner", suffixes=("", "_final"))
    y_score = work["score"].to_numpy(dtype=float)

    X_all = numeric_feature_frame(
        work,
        drop={"row_index", "host_star_id", "target", "target_final", "score", "prediction"},
    )
    corr = X_all.apply(lambda s: abs(np.corrcoef(s.to_numpy(dtype=float), y_score)[0, 1]) if s.nunique() > 1 else 0.0)
    top_features = corr.sort_values(ascending=False).head(45).index.tolist()
    X = X_all[top_features]

    X_train, X_test, y_train, y_test = train_test_split(X, y_score, test_size=0.25, random_state=RANDOM_STATE)
    model = ExtraTreesRegressor(
        n_estimators=500,
        max_features=0.8,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=8,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    surrogate_r2 = float(r2_score(y_test, pred))

    perm = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=RANDOM_STATE, n_jobs=4)
    importance = pd.DataFrame(
        {
            "feature": X.columns,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
            "correlation_abs": corr.loc[X.columns].to_numpy(),
        }
    )
    importance["feature_group"] = importance["feature"].map(feature_group)
    importance["surrogate_r2"] = surrogate_r2
    importance = importance.sort_values("importance_mean", ascending=False)
    importance.to_csv(RESULTS / "surrogate_feature_importance.csv", index=False)

    group_importance = (
        importance.groupby("feature_group", as_index=False)
        .agg(importance_mean=("importance_mean", "sum"), top_feature=("feature", "first"), feature_count=("feature", "count"))
        .sort_values("importance_mean", ascending=False)
    )
    group_importance["surrogate_r2"] = surrogate_r2
    group_importance.to_csv(RESULTS / "agent_group_importance.csv", index=False)

    consistency_cols = [
        "agent_8_false_positive_oof_veto_risk",
        "agent_8_lc_false_positive_risk",
        "agent_10_off_target_risk",
        "agent_10_pixel_contamination_score",
        "agent_9_lc_morphology_quality_score",
        "agent_2_9_photometry_transit_oof_disagreement",
    ]
    rows = []
    work["confusion_class"] = np.select(
        [
            (work["target_final"] == 1) & (work["prediction"] == 1),
            (work["target_final"] == 0) & (work["prediction"] == 0),
            (work["target_final"] == 0) & (work["prediction"] == 1),
            (work["target_final"] == 1) & (work["prediction"] == 0),
        ],
        ["TP", "TN", "FP", "FN"],
        default="unknown",
    )
    for cls, part in work.groupby("confusion_class"):
        for col in consistency_cols:
            if col in part.columns:
                values = pd.to_numeric(part[col], errors="coerce")
                rows.append(
                    {
                        "confusion_class": cls,
                        "feature": col,
                        "mean": float(values.mean()),
                        "median": float(values.median()),
                        "p90": float(values.quantile(0.9)),
                        "n": int(values.notna().sum()),
                    }
                )
    consistency = pd.DataFrame(rows)
    consistency.to_csv(RESULTS / "explanation_consistency.csv", index=False)

    write_markdown_table(RESULTS / "final_explainability_summary.md", "Case 22 Final Explainability", group_importance)
    print(f"Saved Case 22 results to {RESULTS}; surrogate R2={surrogate_r2:.4f}")


if __name__ == "__main__":
    main()
