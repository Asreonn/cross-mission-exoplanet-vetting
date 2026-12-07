#!/usr/bin/env python3
"""W1 extension 2: multiplier trend for hard-FN upweighting."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "harness"))
sys.path.insert(0, str(REPO / "experiments" / "w1"))
from harness import Harness  # noqa: E402
from weighted import SEEDS, build_inner_oof, make_record  # noqa: E402
from hardfn import foldwise  # noqa: E402

OUT = REPO / "experiments" / "w1"
REPORTS = REPO / "experiments" / "reports"


def main() -> None:
    h = Harness()
    existing = json.loads((REPORTS / "w1_hard_negatives.json").read_text())
    h.results = existing["results"]
    inner = build_inner_oof(h)

    specs = {
        "hardfn_p99_x8": {"fn_p99": 8.0},
        "hardfn_p99_x10": {"fn_p99": 10.0},
        "hardfn_bot5_x5": {"fn_bot5": 5.0},
    }
    for name, spec in specs.items():
        vectors = []
        for seed in SEEDS:
            s = foldwise(h, inner[seed], seed, spec)
            vectors.append(s)
            np.save(OUT / f"{name}_seed{seed}.npy", s)
        rec = make_record(h, name, vectors, SEEDS,
                          note=f"fold-local inner-OOF hard-example upweight {spec}")
        h.results.append(rec)
        h._print(rec)

    h.save(REPORTS / "w1_hard_negatives.json")
    for r in h.results:
        ss = r["seed_spread"]
        f = lambda k: (f"{ss[k]['mean']:.4f}+-{ss[k]['std']:.4f} "
                       f"[{ss[k]['min']:.4f},{ss[k]['max']:.4f}]")
        print(f"{r['variant']:28s} ALL {f('ALL.recall_at_p990')}  "
              f"Kep {f('Kepler.recall_at_p990')}  TESS {f('TESS.recall_at_p990')}  "
              f"K2 {f('K2.recall_at_p990')}")


if __name__ == "__main__":
    main()
