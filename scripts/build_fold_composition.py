#!/usr/bin/env python3.12
"""Recover the run's fold membership and recompute what each fold contains.

`fold_composition.csv` records the five test folds of the reported evaluation: size,
positive rate, host count, mission-native host overlap. §3.5 quotes those numbers, so
that file is the sentence's source, and `fold_overlap.csv` adds the number §3.5 also
needs — how many *physical* host groups straddle each train/test boundary.

The membership itself was never stored as a column, and it cannot be recomputed with
`GroupKFold`: scikit-learn assigns groups to folds with a size-greedy heuristic whose
tie-breaking has changed between versions, so today's library produces a *different*
split with the same fold sizes (and, for string-typed group IDs, different overlap
counts). A record rebuilt that way would look right and describe the wrong experiment.

What *is* stored is `nested_cv_oof.csv`: one `fold_threshold` per outer fold, written by
the same run against the same split. Each fold has a unique (size, positives, host count)
triple, so the thresholds pin fold identity exactly and the membership is recoverable.

This script recovers the membership, recomputes the composition, compares it with the
stored record, and writes the two artifacts:

    fold_assignment.csv   row_index, host_star_id, fold, fold_threshold
    fold_overlap.csv      fold, shared_physical_host_groups

    python scripts/build_fold_composition.py            # verify
    python scripts/build_fold_composition.py --write    # (re)write both artifacts
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_registry import CANONICAL_RUN

REPO = Path(__file__).resolve().parent.parent
RUN = REPO / "runs" / CANONICAL_RUN / "results"
COMPOSITION = RUN / "fold_composition.csv"
OVERLAP = RUN / "fold_overlap.csv"
ASSIGNMENT = RUN / "fold_assignment.csv"
NESTED_OOF = RUN / "nested_cv_oof.csv"
PHYSICAL = REPO / "processed_data" / "physical_host_groups.csv"
NUMBERS = REPO / "experiments" / "reports" / "mission_id_numbers.json"

FOLDS = 5
TOL = 1e-12


def recover_assignment() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (assignment, composition) rebuilt from the stored per-fold thresholds."""
    for path in (NESTED_OOF, COMPOSITION):
        if not path.exists():
            raise SystemExit(f"missing required input: {path.relative_to(REPO)}")

    stored = pd.read_csv(COMPOSITION).sort_values("fold").reset_index(drop=True)
    nested = pd.read_csv(NESTED_OOF)

    stats = (
        nested.groupby("fold_threshold")
        .agg(n=("target", "size"), positives=("target", "sum"), hosts=("host_star_id", "nunique"))
        .reset_index()
    )
    if len(stats) != FOLDS:
        raise SystemExit(f"{len(stats)} distinct fold thresholds, expected {FOLDS}")

    fold_of_threshold: dict[float, int] = {}
    for _, row in stored.iterrows():
        positives = int(round(row["test_positive_rate"] * int(row["n_test"])))
        match = stats[
            (stats["n"] == int(row["n_test"]))
            & (stats["positives"] == positives)
            & (stats["hosts"] == int(row["n_test_hosts"]))
        ]
        if len(match) != 1:
            raise SystemExit(
                f"fold {int(row['fold'])}: {len(match)} thresholds match its "
                f"(size {int(row['n_test'])}, positives {positives}, hosts "
                f"{int(row['n_test_hosts'])}); the split is not recoverable"
            )
        fold_of_threshold[float(match.iloc[0]["fold_threshold"])] = int(row["fold"])

    if len(set(fold_of_threshold.values())) != FOLDS:
        raise SystemExit("two folds share a threshold; the mapping is ambiguous")

    assignment = nested.copy()
    assignment["fold"] = assignment["fold_threshold"].map(fold_of_threshold).astype(int)

    rows = []
    for fold in range(1, FOLDS + 1):
        test = assignment[assignment["fold"] == fold]
        train = assignment[assignment["fold"] != fold]
        rows.append(
            {
                "fold": fold,
                "n_test": len(test),
                "n_train": len(train),
                "test_positive_rate": float(test["target"].mean()),
                "train_positive_rate": float(train["target"].mean()),
                "n_test_hosts": int(test["host_star_id"].nunique()),
                "shared_hosts_with_train": int(
                    len(set(test["host_star_id"]) & set(train["host_star_id"]))
                ),
            }
        )
    return assignment, pd.DataFrame(rows)


def physical_overlap(assignment: pd.DataFrame) -> pd.DataFrame:
    physical = pd.read_csv(PHYSICAL)
    mapping = dict(zip(physical["host_star_id"], physical["physical_host_group_id"]))
    group = assignment["host_star_id"].map(mapping)
    if group.isna().any():
        raise SystemExit("some hosts are missing from processed_data/physical_host_groups.csv")
    rows = []
    for fold in range(1, FOLDS + 1):
        test = group[assignment["fold"] == fold]
        train = group[assignment["fold"] != fold]
        rows.append(
            {
                "fold": fold,
                "shared_physical_host_groups": int(
                    len(set(test.dropna()) & set(train.dropna()))
                ),
            }
        )
    return pd.DataFrame(rows)


def verify(rebuilt: pd.DataFrame, stored: pd.DataFrame) -> list[str]:
    problems: list[str] = []
    for got, want in zip(
        rebuilt.to_dict("records"), stored.to_dict("records")
    ):
        for key in ("fold", "n_test", "n_train", "n_test_hosts", "shared_hosts_with_train"):
            if int(got[key]) != int(want[key]):
                problems.append(f"fold {got['fold']}: {key} {got[key]} != {want[key]}")
        for key in ("test_positive_rate", "train_positive_rate"):
            if abs(float(got[key]) - float(want[key])) > TOL:
                problems.append(
                    f"fold {got['fold']}: {key} {got[key]:.9f} != {want[key]:.9f}"
                )
    return problems


def main(argv: list[str]) -> int:
    assignment, rebuilt = recover_assignment()
    stored = pd.read_csv(COMPOSITION).sort_values("fold").reset_index(drop=True)
    overlap = physical_overlap(assignment)

    print(f"recovered fold membership from {NESTED_OOF.relative_to(REPO)}")
    print(
        rebuilt.to_string(
            index=False,
            formatters={
                "test_positive_rate": "{:.4f}".format,
                "train_positive_rate": "{:.4f}".format,
            },
        )
    )
    print()
    print(overlap.to_string(index=False))
    print(
        "physical host groups shared with the training partition: "
        + " / ".join(str(v) for v in overlap["shared_physical_host_groups"])
    )

    problems = verify(rebuilt, stored)
    if NUMBERS.exists():
        numbers = json.loads(NUMBERS.read_text()).get("fold_composition", [])
        for got, want in zip(sorted(numbers, key=lambda r: r["fold"]), rebuilt.to_dict("records")):
            if int(got["n_test"]) != int(want["n_test"]):
                problems.append(
                    f"numbers.json fold {got['fold']}: n_test {got['n_test']} != {want['n_test']}"
                )
            if abs(float(got["test_positive_rate"]) - float(want["test_positive_rate"])) > TOL:
                problems.append(
                    f"numbers.json fold {got['fold']}: positive rate disagrees"
                )
    if OVERLAP.exists():
        current = pd.read_csv(OVERLAP).sort_values("fold").reset_index(drop=True)
        if list(current["shared_physical_host_groups"]) != list(
            overlap["shared_physical_host_groups"]
        ):
            problems.append(
                "fold_overlap.csv does not match the recomputation: "
                f"{list(current['shared_physical_host_groups'])} vs "
                f"{list(overlap['shared_physical_host_groups'])}"
            )

    if problems:
        print("\nFAILED")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    if "--write" in argv:
        out = assignment[["row_index", "host_star_id", "source_mission", "target", "fold", "fold_threshold"]]
        out.to_csv(ASSIGNMENT, index=False)
        overlap.to_csv(OVERLAP, index=False)
        print(f"\nwrote {ASSIGNMENT.relative_to(REPO)} ({len(out)} rows)")
        print(f"wrote {OVERLAP.relative_to(REPO)} ({len(overlap)} rows)")

    print("\nOK  the recovered split reproduces the stored composition and overlap record.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
