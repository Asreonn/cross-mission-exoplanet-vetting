"""Importance + pruning for W4.

Computes LightGBM gain importance and strict-OOF permutation importance for the best
batch found (base 110 + depth theme), then tests pruned feature sets. Appends results
to the shared progress file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "harness"))
sys.path.insert(0, str(REPO / "experiments"))
from harness import Harness, lgbm_factory  # noqa: E402
from w4_features import THEMES, build_extra  # noqa: E402

SEEDS = (42, 1337, 2023)
PROGRESS = REPO / "experiments" / "reports" / "_w4_progress.json"
IMP_PATH = REPO / "experiments" / "reports" / "_w4_importance.json"
ID_COLS = ("row_index", "host_star_id", "source_mission", "target")
N_REPEATS = 5


def permutation_importance_oof(h: Harness, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    n_feat = len(h.feature_names)
    drops = np.zeros((len(h.folds), n_feat))
    gains = np.zeros(n_feat)
    factory = lgbm_factory()
    for fi, (train_idx, test_idx) in enumerate(h.folds):
        model = factory(seed)
        model.fit(h.X.iloc[train_idx], h.y[train_idx])
        gains += model.booster_.feature_importance(importance_type="gain")
        Xte = h.X.iloc[test_idx].reset_index(drop=True)
        yte = h.y[test_idx]
        base = roc_auc_score(yte, model.predict_proba(Xte)[:, 1])
        for j, col in enumerate(h.feature_names):
            vals = Xte[col].to_numpy(copy=True)
            rep = 0.0
            for _ in range(N_REPEATS):
                Xp = Xte.copy()
                Xp[col] = rng.permutation(vals)
                rep += base - roc_auc_score(yte, model.predict_proba(Xp)[:, 1])
            drops[fi, j] = rep / N_REPEATS
        print(f"  fold {fi} done", flush=True)
    return pd.DataFrame({
        "feature": h.feature_names,
        "perm_roc_drop": drops.mean(axis=0),
        "perm_roc_drop_std": drops.std(axis=0),
        "gain": gains,
    }).sort_values("perm_roc_drop")


def append_results(records):
    prev = json.loads(PROGRESS.read_text())
    prev["results"].extend(records)
    prev.setdefault("feature_sets", {})
    return prev


def main():
    meta = pd.read_csv(REPO / "runs" / "2026-09-17_catalog_v2" / "results" / "meta_dataset_oof.csv")
    base = [c for c in meta.columns if c not in ID_COLS]
    ex = build_extra(meta)
    feat = base + THEMES["depth"]
    h = Harness(extra_frame=ex, features=feat)

    if IMP_PATH.exists():
        imp = pd.read_json(IMP_PATH)
        print("loaded existing importance")
    else:
        print("computing permutation importance (strict OOF)...")
        imp = permutation_importance_oof(h, seed=42)
        imp.to_json(IMP_PATH, orient="records", indent=2)
    print(imp.head(20).to_string(index=False))
    print("...")
    print(imp.tail(15).to_string(index=False))

    prev = json.loads(PROGRESS.read_text())
    done = {r["variant"] for r in prev["results"]}
    records = []
    ranked = imp.sort_values("perm_roc_drop", ascending=False)["feature"].tolist()  # best first

    for drop_n in (10, 20, 40):
        name = f"prune_bottom_{drop_n}_from_115"
        if name in done:
            print("skip", name)
            continue
        keep = ranked[: len(ranked) - drop_n]
        hh = Harness(extra_frame=ex, features=keep)
        records.append(hh.run(name, lgbm_factory(), seeds=SEEDS,
                              note=f"drop {drop_n} lowest-OOF-permutation-importance features"))

    keep_depth_only = [c for c in feat if c not in THEMES["depth"]
                       or imp.set_index("feature")["perm_roc_drop"].get(c, 0.0) > 0]
    name = "depth_features_positive_perm"
    if name not in done and keep_depth_only != feat:
        hh = Harness(extra_frame=ex, features=keep_depth_only)
        records.append(hh.run(name, lgbm_factory(), seeds=SEEDS,
                              note="depth batch, keep only new features with positive OOF permutation importance"))

    if records:
        data = append_results(records)
        PROGRESS.write_text(json.dumps(data, indent=2, default=float))
    print("\nwrote", PROGRESS)


if __name__ == "__main__":
    main()
