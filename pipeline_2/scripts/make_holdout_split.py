#!/usr/bin/env python3.12
"""make_holdout_split.py -- assign a locked held-out test set.

Design:

1. Groups are `host_star_id`: candidates of one star never straddle dev and test.
   The data hold 10,976 rows on 9,736 mission-native host IDs.
2. Mission balance: no host ID belongs to more than one mission, so the split is
   made per mission and concatenated; the Kepler/K2/TESS proportions of the test
   set therefore match the full sample by construction.
3. Class balance: `StratifiedGroupKFold` within each mission keeps the positive
   rate; this matters for the small K2 sample (n = 829).
4. Deterministic: `RANDOM_STATE` (= 42).

Output: `pipeline_2/results/holdout_split.csv`. The script writes the assignment
only; it trains no model and changes no result.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import PIPELINE_RESULTS_DIR, PROCESSED_DATA_PATH, RANDOM_STATE  # noqa: E402

GROUP_COL = "host_star_id"
MISSION_COL = "source_mission"
TARGET_COL = "target"
OUTPUT_PATH = PIPELINE_RESULTS_DIR / "holdout_split.csv"


def make_split(df: pd.DataFrame, n_splits: int, seed: int) -> pd.Series:
    """StratifiedGroupKFold per mission; 1/n_splits of each mission becomes test."""
    split = pd.Series("dev", index=df.index, dtype=object)

    for mission, part in df.groupby(MISSION_COL, sort=True):
        y = part[TARGET_COL].to_numpy()
        groups = part[GROUP_COL].to_numpy()
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        _, test_idx = next(sgkf.split(part, y, groups))
        split.loc[part.index[test_idx]] = "test"

    return split


def verify(df: pd.DataFrame) -> list[str]:
    """Validate the split; an empty list means it is clean."""
    errors: list[str] = []

    dev = df[df["split"] == "dev"]
    test = df[df["split"] == "test"]

    # 1) Group leakage: no host on both sides.
    overlap = set(dev[GROUP_COL]) & set(test[GROUP_COL])
    if overlap:
        errors.append(
            f"GRUP SIZINTISI: {len(overlap)} host_star_id hem dev hem test'te"
        )

    # 2) Every mission is represented in test.
    missing = set(df[MISSION_COL].unique()) - set(test[MISSION_COL].unique())
    if missing:
        errors.append(f"missions absent from test: {sorted(missing)}")

    # 3) Mission proportions within 3 percentage points.
    for mission in sorted(df[MISSION_COL].unique()):
        overall = (df[MISSION_COL] == mission).mean()
        in_test = (test[MISSION_COL] == mission).mean()
        if abs(overall - in_test) > 0.03:
            errors.append(
                f"mission share drift {mission}: overall {overall:.3f} vs test {in_test:.3f}"
            )

    # 4) Positive rate within 3 percentage points.
    overall_pos = df[TARGET_COL].mean()
    test_pos = test[TARGET_COL].mean()
    if abs(overall_pos - test_pos) > 0.03:
        errors.append(
            f"positive-rate drift: overall {overall_pos:.3f} vs test {test_pos:.3f}"
        )

    return errors


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Assign a held-out test set (host-grouped, mission-balanced)."
    )
    ap.add_argument(
        "--n-splits", type=int, default=6, help="test share = 1/n_splits (6 -> ~16.7%%)"
    )
    ap.add_argument("--seed", type=int, default=RANDOM_STATE)
    ap.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = ap.parse_args()

    df = pd.read_csv(PROCESSED_DATA_PATH, low_memory=False)
    df = df.reset_index(drop=True)

    if df[GROUP_COL].isna().any():
        print(
            f"ERROR: {GROUP_COL} has NaN; grouping is unreliable.", file=sys.stderr
        )
        return 1

    # Per-mission splitting requires that no host ID spans missions.
    spanning = df.groupby(GROUP_COL)[MISSION_COL].nunique()
    if int((spanning > 1).sum()):
        print(
            f"ERROR: {int((spanning > 1).sum())} host IDs span missions; "
            "a per-mission split cannot guarantee mission balance.",
            file=sys.stderr,
        )
        return 1

    df["split"] = make_split(df, args.n_splits, args.seed)

    errors = verify(df)

    out = df[[GROUP_COL, MISSION_COL, TARGET_COL, "split"]].copy()
    out.insert(0, "row_position", df.index)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)

    test = df[df["split"] == "test"]
    dev = df[df["split"] == "dev"]

    print("=" * 74)
    print("HELD-OUT SPLIT  (groups = host_star_id, stratified per mission)")
    print("=" * 74)
    print(
        f"\nseed={args.seed}  n_splits={args.n_splits}  test share ~{100 / args.n_splits:.1f}%"
    )
    print(f"\n  total : {len(df):6,} rows / {df[GROUP_COL].nunique():6,} hosts")
    print(
        f"  dev   : {len(dev):6,} rows / {dev[GROUP_COL].nunique():6,} hosts  ({100 * len(dev) / len(df):.1f}%)"
    )
    print(
        f"  test  : {len(test):6,} rows / {test[GROUP_COL].nunique():6,} hosts  ({100 * len(test) / len(df):.1f}%)"
    )

    print("\n[mission shares]")
    tab = pd.DataFrame(
        {
            "genel_%": df[MISSION_COL].value_counts(normalize=True) * 100,
            "dev_%": dev[MISSION_COL].value_counts(normalize=True) * 100,
            "test_%": test[MISSION_COL].value_counts(normalize=True) * 100,
            "test_n": test[MISSION_COL].value_counts(),
        }
    ).round(2)
    print(tab.to_string())

    print("\n[positive rate]")
    print(
        f"  genel: {df[TARGET_COL].mean():.4f}   dev: {dev[TARGET_COL].mean():.4f}   test: {test[TARGET_COL].mean():.4f}"
    )

    print("\n[checks]")
    if errors:
        for e in errors:
            print(f"  FAILED {e}")
        print("\nRESULT: split INVALID")
        return 1
    print("  OK  no host on both sides")
    print("  OK  every mission is in test")
    print("  OK  mission shares within 3 points")
    print("  OK  positive rate within 3 points")
    print(
        f"\nsaved: {args.output.relative_to(Path(__file__).resolve().parents[2])}"
    )
    print(
        "\nModel and threshold selection use split=='dev' only;"
    )
    print("split=='test' is scored once, at the end.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
