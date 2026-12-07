#!/usr/bin/env python3
"""W6 addendum -- control and a weighted-regime specialist formulation.

control_canonical_with_extra : extra frame merged but features restricted to the
    canonical 110 -> must reproduce the baseline exactly (plumbing check).
specw_* : specialists fitted on ALL rows with group rows upweighted (w=10), so
    they stay defined across the whole population instead of extrapolating.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "harness"))
from harness import Harness, lgbm_factory, evaluate, MISSIONS  # noqa: E402
from w6_specialists import SPECS, record_from_vectors, group_masks, SEEDS  # noqa: E402

REPORT = REPO / "experiments" / "reports" / "w6_specialists.json"
SPEC_CACHE = REPO / "experiments" / "w6_specialist_oof.npz"
WSPECS = ("specw_lowinfo", "specw_giant", "specw_single", "specw_shortp")


def specialist_oof_weighted(h: Harness, mask: np.ndarray, factory, seed: int,
                            weight: float = 10.0) -> np.ndarray:
    scores = np.full(len(h.X), np.nan)
    sw = np.where(mask, weight, 1.0)
    for train_idx, test_idx in h.folds:
        model = factory(seed)
        model.fit(h.X.iloc[train_idx], h.y[train_idx], sample_weight=sw[train_idx])
        scores[test_idx] = model.predict_proba(h.X.iloc[test_idx])[:, 1]
    if np.isnan(scores).any():
        raise AssertionError("weighted specialist left rows unscored")
    return scores


def main() -> None:
    h = Harness()
    canonical = list(h.feature_names)
    masks = group_masks(h)
    mask_map = {"specw_lowinfo": masks["spec_lowinfo"], "specw_giant": masks["spec_giant"],
                "specw_single": masks["spec_single"], "specw_shortp": masks["spec_shortp"]}

    z = dict(np.load(SPEC_CACHE, allow_pickle=True))
    t0 = time.time()
    for name, mask in mask_map.items():
        if name not in z:
            z[name] = np.vstack([specialist_oof_weighted(h, mask, lgbm_factory(), s)
                                 for s in SEEDS])
            np.savez(SPEC_CACHE, **z)
            print(f"  fitted {name} [{time.time()-t0:.0f}s]", flush=True)

    def make_extra(seed_i: int, keys) -> pd.DataFrame:
        extra = pd.DataFrame({"row_index": h.frame["row_index"].to_numpy()})
        for k in keys:
            extra[k] = z[k][seed_i]
        return extra

    configs = {
        "control_canonical_with_extra": (canonical, SPECS,
            "extra frame merged, features restricted to canonical 110 (plumbing control)"),
        "full_4spec_weighted": (canonical + list(WSPECS), WSPECS,
            "110 canonical + 4 weighted-regime specialists (all-row fit, group weight=10)"),
        "specw_mean_only": (canonical + ["specw_mean"], WSPECS,
            "110 canonical + mean of the 4 weighted specialist probabilities"),
    }

    # load existing report results, append, rewrite
    data = json.loads(REPORT.read_text())
    h.results = data["results"]
    for cfg, (feats, keys, note) in configs.items():
        vectors = []
        tc = time.time()
        for si, seed in enumerate(SEEDS):
            extra = make_extra(si, keys)
            if cfg == "specw_mean_only":
                extra["specw_mean"] = np.mean([z[k][si] for k in keys], axis=0)
            hs = Harness(extra_frame=extra, features=feats)
            vectors.append(hs.oof(lgbm_factory(), seed))
        record_from_vectors(h, cfg, vectors, SEEDS, note, n_features=len(feats))
        print(f"    [{cfg}] 3 seeds in {time.time()-tc:.0f}s", flush=True)

    path = h.save(str(REPORT))
    data = json.loads(path.read_text())
    data["weighted_specialist_note"] = "group rows sample_weight=10, all rows in training"
    path.write_text(json.dumps(data, indent=2, default=float))
    print("rewrote", path, flush=True)


if __name__ == "__main__":
    main()