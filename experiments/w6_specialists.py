#!/usr/bin/env python3
"""W6 steps 2-4 -- catalog-only regime specialists fed in as strict-OOF features.

For each selected error group a LightGBM specialist is fitted on that group's
rows only (same fixed GroupKFold(5) folds), producing a strict-OOF probability
for every row. The four specialist vectors are appended to the canonical 110
features and the meta-model is re-run, then ablated one specialist at a time.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "harness"))
from harness import (  # noqa: E402
    Harness, lgbm_factory, evaluate, recall_at_precision, threshold_at_precision, MISSIONS,
)

SEEDS = (42, 1337, 2023)
BASELINE_CACHE = REPO / "experiments" / "w6_baseline_oof.npz"
SPEC_CACHE = REPO / "experiments" / "w6_specialist_oof.npz"
REPORT = REPO / "experiments" / "reports" / "w6_specialists.json"

SPECS = ("spec_lowinfo", "spec_giant", "spec_single", "spec_shortp")


def record_from_vectors(h: Harness, name: str, vectors, seeds, note: str,
                        n_features: int | None = None) -> dict:
    per_seed = [evaluate(h.frame, v, with_ci=False) for v in vectors]
    mean_vector = np.mean(vectors, axis=0)
    record = {
        "variant": name, "note": note,
        "n_features": n_features if n_features is not None else len(h.feature_names),
        "seeds": list(seeds),
        "metrics_mean_vector": evaluate(h.frame, mean_vector, with_ci=True),
        "per_seed": per_seed, "seed_spread": {},
    }
    for scope in ("ALL", *MISSIONS):
        for metric in ("roc_auc", "pr_auc", "recall_at_p990"):
            values = [row[metric] for run in per_seed for row in run
                      if row["scope"] == scope and not np.isnan(row.get(metric, np.nan))]
            if values:
                record["seed_spread"][f"{scope}.{metric}"] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    "min": float(np.min(values)), "max": float(np.max(values)),
                }
    h.results.append(record)
    Harness._print(record)
    return record


def specialist_oof(h: Harness, mask: np.ndarray, factory, seed: int) -> np.ndarray:
    """Strict-OOF: each fold's specialist is fitted on group rows of the other folds
    and predicts every row of the held-out fold."""
    scores = np.full(len(h.X), np.nan)
    for train_idx, test_idx in h.folds:
        tr = train_idx[mask[train_idx]]
        model = factory(seed)
        model.fit(h.X.iloc[tr], h.y[tr])
        scores[test_idx] = model.predict_proba(h.X.iloc[test_idx])[:, 1]
    if np.isnan(scores).any():
        raise AssertionError("specialist left rows unscored")
    return scores


def group_masks(h: Harness) -> dict[str, np.ndarray]:
    df = h.frame
    num = lambda c: pd.to_numeric(df[c], errors="coerce").to_numpy()
    avail = [c for c in df.columns if c.endswith("_available")]
    n_avail = df[avail].apply(pd.to_numeric, errors="coerce").sum(axis=1).to_numpy()
    lp = num("log_period")
    return {
        "spec_lowinfo": n_avail == 0,
        "spec_giant": num("planet_radius") > 4.0,
        "spec_single": num("sys_is_multi") <= 0,
        "spec_shortp": lp <= np.nanmedian(lp),
    }


def main() -> None:
    h = Harness()
    canonical = list(h.feature_names)
    print(f"canonical features: {len(canonical)}", flush=True)

    base = np.load(BASELINE_CACHE, allow_pickle=True)["vectors"].reshape(len(SEEDS), -1)
    base_rec = record_from_vectors(h, "canonical_lightgbm_meta_110", list(base), SEEDS,
                                   "canonical meta config, 110 features, GroupKFold(5)")
    base_mean = base.mean(axis=0)

    masks = group_masks(h)
    y = h.y

    # ---- specialist OOF vectors ----
    if SPEC_CACHE.exists():
        z = np.load(SPEC_CACHE, allow_pickle=True)
        spec = {k: z[k] for k in z.files if k in SPECS}
        if all(k in spec for k in SPECS):
            print("loaded cached specialist vectors", flush=True)
    else:
        spec = {}
    t0 = time.time()
    for name, mask in masks.items():
        if name in spec:
            continue
        spec[name] = np.vstack([specialist_oof(h, mask, lgbm_factory(), s) for s in SEEDS])
        np.savez(SPEC_CACHE, **spec)
        print(f"  fitted {name} ({int(mask.sum())} rows) [{time.time()-t0:.0f}s]", flush=True)

    # ---- specialist standalone diagnostics ----
    spec_diag = {}
    for name in SPECS:
        V = spec[name]
        diag = {"n_group": int(masks[name].sum()),
                "mean_roc_auc": float(np.mean([roc_auc_score(y, V[i]) for i in range(len(SEEDS))])),
                "mean_pr_auc": float(np.mean([average_precision_score(y, V[i]) for i in range(len(SEEDS))])),
                "mean_R_at_p990": float(np.mean([recall_at_precision(y, V[i], 0.99) for i in range(len(SEEDS))])),
                "mean_spearman_with_baseline": float(np.mean([
                    pd.Series(V[i]).corr(pd.Series(base[i]), method="spearman") for i in range(len(SEEDS))])),
                "per_seed_roc_auc": [float(roc_auc_score(y, V[i])) for i in range(len(SEEDS))]}
        spec_diag[name] = diag
        print(f"  {name}: standalone AUC={diag['mean_roc_auc']:.4f} "
              f"R99={diag['mean_R_at_p990']:.4f} rho={diag['mean_spearman_with_baseline']:.3f}", flush=True)

    # ---- meta-model configs ----
    def make_extra(seed_i: int) -> pd.DataFrame:
        extra = pd.DataFrame({"row_index": h.frame["row_index"].to_numpy()})
        for name in SPECS:
            extra[name] = spec[name][seed_i]
        extra["spec_mean"] = np.mean([spec[n][seed_i] for n in SPECS], axis=0)
        return extra

    configs = {
        "full_4spec": canonical + list(SPECS),
        "ablate_lowinfo": canonical + [s for s in SPECS if s != "spec_lowinfo"],
        "ablate_giant": canonical + [s for s in SPECS if s != "spec_giant"],
        "ablate_single": canonical + [s for s in SPECS if s != "spec_single"],
        "ablate_shortp": canonical + [s for s in SPECS if s != "spec_shortp"],
        "spec_mean_only": canonical + ["spec_mean"],
    }
    notes = {
        "full_4spec": "110 canonical + 4 specialist strict-OOF probabilities",
        "ablate_lowinfo": "full_4spec minus spec_lowinfo (no-availability-flag regime)",
        "ablate_giant": "full_4spec minus spec_giant (planet_radius>4)",
        "ablate_single": "full_4spec minus spec_single (sys_is_multi==0)",
        "ablate_shortp": "full_4spec minus spec_shortp (short-period half)",
        "spec_mean_only": "110 canonical + mean of the 4 specialist probabilities",
    }

    for cfg, feats in configs.items():
        vectors = []
        tc = time.time()
        for si, seed in enumerate(SEEDS):
            hs = Harness(extra_frame=make_extra(si), features=feats)
            vectors.append(hs.oof(lgbm_factory(), seed))
        record_from_vectors(h, cfg, vectors, SEEDS, notes[cfg], n_features=len(feats))
        print(f"    [{cfg}] 3 seeds in {time.time()-tc:.0f}s", flush=True)

    # ---- persist ----
    path = h.save(str(REPORT))
    data = json.loads(path.read_text())
    data["specialist_diagnostics"] = spec_diag
    data["specialist_group_masks"] = {k: int(v.sum()) for k, v in masks.items()}
    data["group_analysis_file"] = "experiments/w6_groups.json"
    data["baseline_mean_vector_R_at_p990"] = base_rec["seed_spread"]["ALL.recall_at_p990"]
    path.write_text(json.dumps(data, indent=2, default=float))

    print("\n== table ==", flush=True)
    print(h.table().to_string(index=False), flush=True)


if __name__ == "__main__":
    main()