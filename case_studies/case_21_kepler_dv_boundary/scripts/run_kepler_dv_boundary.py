#!/usr/bin/env python3.12
"""Kepler DV feature boundary and leakage-risk audit."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold

CASE_STUDIES = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CASE_STUDIES))

from research_extension_utils import META_DATASET, PHASE3, REPO_ROOT, ensure_results, final_eval_predictions, write_markdown_table  # noqa: E402


CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS = ensure_results(CASE_DIR)
RAW_KEPLER = REPO_ROOT / "raw_data" / "kepler.csv"
RANDOM_STATE = 20260517


BOUNDARY_GROUPS = {
    "label_leakage_risk": ["koi_disposition", "koi_pdisposition", "koi_score", "koi_vet_stat", "koi_vet_date"],
    "robovetter_audit_flags": ["koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec"],
    "dv_quality_shape": ["koi_model_snr", "koi_num_transits", "koi_model_dof", "koi_model_chisq", "koi_duration", "koi_depth"],
    "centroid_diagnostic": [
        "koi_fwm_srao",
        "koi_fwm_sdeco",
        "koi_fwm_prao",
        "koi_fwm_pdeco",
        "koi_dicco_mra",
        "koi_dicco_mdec",
        "koi_dikco_mra",
        "koi_dikco_mdec",
    ],
    "data_product_links": ["koi_datalink_dvr", "koi_datalink_dvs"],
}


def load_kepler_join() -> pd.DataFrame:
    phase3 = pd.read_csv(PHASE3).reset_index(names="row_index")
    phase3 = phase3[phase3["source_mission"] == "Kepler"].copy()
    raw_cols = sorted({c for cols in BOUNDARY_GROUPS.values() for c in cols} | {"kepid", "kepoi_name", "koi_period"})
    raw = pd.read_csv(RAW_KEPLER, comment="#", usecols=lambda c: c in raw_cols)
    raw["kepid"] = pd.to_numeric(raw["kepid"], errors="coerce")
    raw["koi_period"] = pd.to_numeric(raw["koi_period"], errors="coerce")
    groups = {int(k): g.copy() for k, g in raw.dropna(subset=["kepid"]).groupby("kepid")}
    mapped_rows = []
    for _, row in phase3.iterrows():
        host = int(row["host_star_id"])
        group = groups.get(host)
        if group is None or group.empty:
            mapped_rows.append({**row.to_dict(), "dv_match_status": "missing_raw"})
            continue
        period = float(row["period"])
        idx = (pd.to_numeric(group["koi_period"], errors="coerce") - period).abs().idxmin()
        raw_row = group.loc[idx].to_dict()
        mapped_rows.append({**row.to_dict(), **raw_row, "dv_match_status": "matched_closest_period"})
    return pd.DataFrame(mapped_rows)


def feature_boundary_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    y = df["target"].astype(int).to_numpy()
    for group, cols in BOUNDARY_GROUPS.items():
        for col in cols:
            if col not in df.columns:
                continue
            values = df[col]
            missing_rate = float(values.isna().mean())
            numeric = pd.to_numeric(values, errors="coerce")
            auc = np.nan
            mi = np.nan
            if numeric.notna().sum() > 10 and numeric.nunique(dropna=True) > 1:
                filled = numeric.fillna(numeric.median()).to_numpy()
                raw_auc = roc_auc_score(y, filled)
                auc = float(max(raw_auc, 1 - raw_auc))
                mi = float(mutual_info_classif(filled.reshape(-1, 1), y, random_state=RANDOM_STATE)[0])
            rows.append(
                {
                    "feature": col,
                    "boundary_group": group,
                    "runtime_policy": "exclude_runtime" if group == "label_leakage_risk" else "audit_or_optional_diagnostic",
                    "missing_rate": missing_rate,
                    "unique_values": int(values.nunique(dropna=True)),
                    "label_proximity_auc": auc,
                    "mutual_information": mi,
                }
            )
    return pd.DataFrame(rows).sort_values(["runtime_policy", "label_proximity_auc"], ascending=[True, False])


def oof_benchmark(df: pd.DataFrame) -> pd.DataFrame:
    final = final_eval_predictions()
    kepler_final = final[(final["label"] == "Kepler / discovery_f2")][["row_index", "score"]].rename(columns={"score": "final_kepler_score"})
    work = df.merge(kepler_final, on="row_index", how="left")
    feature_sets = {
        "final_kepler_score": ["final_kepler_score"],
        "dv_quality_centroid": BOUNDARY_GROUPS["dv_quality_shape"] + BOUNDARY_GROUPS["centroid_diagnostic"],
        "robovetter_flags_audit": BOUNDARY_GROUPS["robovetter_audit_flags"],
        "final_plus_dv_quality_centroid": ["final_kepler_score"] + BOUNDARY_GROUPS["dv_quality_shape"] + BOUNDARY_GROUPS["centroid_diagnostic"],
        "final_plus_all_audit_upper_bound": ["final_kepler_score", "koi_score"] + BOUNDARY_GROUPS["robovetter_audit_flags"] + BOUNDARY_GROUPS["dv_quality_shape"] + BOUNDARY_GROUPS["centroid_diagnostic"],
    }
    y = work["target"].astype(int).to_numpy()
    groups = work["host_star_id"].to_numpy()
    rows = []
    for name, cols in feature_sets.items():
        cols = [c for c in cols if c in work.columns]
        if not cols:
            continue
        X = work[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median()).fillna(0)
        oof = np.zeros(len(work), dtype=float)
        splitter = GroupKFold(n_splits=5)
        for train_idx, test_idx in splitter.split(X, y, groups):
            model = ExtraTreesClassifier(
                n_estimators=400,
                max_features="sqrt",
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=8,
            )
            model.fit(X.iloc[train_idx], y[train_idx])
            oof[test_idx] = model.predict_proba(X.iloc[test_idx])[:, 1]
        pred = (oof >= 0.5).astype(int)
        rows.append(
            {
                "feature_set": name,
                "runtime_policy": "audit_upper_bound" if "audit" in name else "runtime_candidate",
                "n_features": len(cols),
                "roc_auc": float(roc_auc_score(y, oof)),
                "avg_precision": float(average_precision_score(y, oof)),
                "precision": float(precision_score(y, pred, zero_division=0)),
                "recall": float(recall_score(y, pred, zero_division=0)),
                "f1": float(f1_score(y, pred, zero_division=0)),
            }
        )
    return pd.DataFrame(rows).sort_values("roc_auc", ascending=False)


def main() -> None:
    joined = load_kepler_join()
    joined.to_csv(RESULTS / "kepler_phase3_dv_join.csv", index=False)
    boundary = feature_boundary_table(joined)
    boundary.to_csv(RESULTS / "kepler_dv_feature_boundary.csv", index=False)
    benchmark = oof_benchmark(joined)
    benchmark.to_csv(RESULTS / "kepler_dv_group_benchmark.csv", index=False)

    match_summary = joined["dv_match_status"].value_counts().rename_axis("status").reset_index(name="count")
    match_summary.to_csv(RESULTS / "kepler_dv_match_summary.csv", index=False)
    write_markdown_table(RESULTS / "kepler_dv_boundary_summary.md", "Case 21 Kepler DV Boundary", benchmark)
    print(f"Saved Case 21 results to {RESULTS}")


if __name__ == "__main__":
    main()
