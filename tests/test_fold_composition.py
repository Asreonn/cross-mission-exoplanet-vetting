"""The fold record must describe the split that was actually run.

§3.5 quotes the five fold sizes, their positive rates and the physical-host overlap from
`fold_composition.csv` and `fold_overlap.csv`. Those files are records: `GroupKFold`'s
group-to-fold tie-breaking is scikit-learn-version dependent and the row-level labels were
never stored as a column, so calling `GroupKFold` again today yields a different split with
the same sizes. The membership is recovered instead from the per-fold thresholds in
`nested_cv_oof.csv` and pinned to fold numbers by matching (size, positives, host count).

These tests check that the recovered split reproduces the stored record, that the overlap
counts follow from it, and that the documents quote the same numbers.

Run:
    python3.12 -m pytest tests/test_fold_composition.py -v
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
RUN = REPO / "runs" / "2026-09-17_catalog_v2" / "results"
COMPOSITION = RUN / "fold_composition.csv"
OVERLAP = RUN / "fold_overlap.csv"
ASSIGNMENT = RUN / "fold_assignment.csv"
PHYSICAL = REPO / "processed_data" / "physical_host_groups.csv"
NUMBERS = REPO / "experiments" / "reports" / "mission_id_numbers.json"
PROVENANCE = REPO / "docs" / "provenance.md"


def _require(*paths: Path) -> None:
    for path in paths:
        if not path.exists():
            pytest.skip(f"{path.relative_to(REPO).as_posix()} not present in this checkout")


def _assignment() -> pd.DataFrame:
    _require(ASSIGNMENT)
    return pd.read_csv(ASSIGNMENT)


def _composition() -> pd.DataFrame:
    _require(COMPOSITION)
    return pd.read_csv(COMPOSITION).sort_values("fold").reset_index(drop=True)


def test_assignment_covers_every_row_once():
    frame = _assignment()
    assert len(frame) == 10976
    assert frame["row_index"].is_unique
    assert sorted(frame["fold"].unique()) == [1, 2, 3, 4, 5]


def test_recovered_assignment_reproduces_the_composition():
    frame = _assignment()
    table = _composition()
    for _, row in table.iterrows():
        fold = int(row["fold"])
        test = frame[frame["fold"] == fold]
        train = frame[frame["fold"] != fold]
        assert len(test) == int(row["n_test"])
        assert len(train) == int(row["n_train"])
        assert abs(test["target"].mean() - row["test_positive_rate"]) < 1e-12
        assert abs(train["target"].mean() - row["train_positive_rate"]) < 1e-12
        assert test["host_star_id"].nunique() == int(row["n_test_hosts"])
        assert len(set(test["host_star_id"]) & set(train["host_star_id"])) == int(
            row["shared_hosts_with_train"]
        )


def test_overlap_counts_follow_from_the_assignment():
    frame = _assignment()
    _require(PHYSICAL, OVERLAP)
    physical = pd.read_csv(PHYSICAL)
    mapping = dict(zip(physical["host_star_id"], physical["physical_host_group_id"]))
    group = frame["host_star_id"].map(mapping)
    assert not group.isna().any(), "a host is missing from the physical-group table"

    recorded = pd.read_csv(OVERLAP).sort_values("fold").reset_index(drop=True)
    recomputed = []
    for fold in range(1, 6):
        test = group[frame["fold"] == fold]
        train = group[frame["fold"] != fold]
        recomputed.append(len(set(test) & set(train)))
    assert recomputed == list(recorded["shared_physical_host_groups"]), (
        "fold_overlap.csv disagrees with the recovered split: "
        f"recorded {list(recorded['shared_physical_host_groups'])}, recomputed {recomputed}"
    )
    assert recomputed == [67, 54, 70, 65, 58]


def test_numbers_json_carries_the_same_composition():
    _require(NUMBERS)
    table = _composition()
    numbers = sorted(
        json.loads(NUMBERS.read_text())["fold_composition"], key=lambda r: r["fold"]
    )
    assert len(numbers) == len(table)
    for got, want in zip(numbers, table.to_dict("records")):
        for key in ("fold", "n_test", "n_train", "n_test_hosts"):
            assert int(got[key]) == int(want[key]), f"fold {got['fold']}: {key}"
        for key in ("test_positive_rate", "train_positive_rate"):
            assert abs(float(got[key]) - float(want[key])) < 1e-12, (
                f"fold {got['fold']}: {key}"
            )


def test_documents_quote_the_recorded_overlap():
    """The ledger is the one place that states the overlap; it must match the record."""
    ledger = REPO / "docs" / "AUDIT_LEDGER.md"
    _require(ledger)
    text = ledger.read_text(encoding="utf-8")
    assert re.search(r"67 / 54 / 70 / 65 / 58", text), (
        "docs/AUDIT_LEDGER.md no longer quotes the recorded overlap counts"
    )
    for note in (REPO / "runs").glob("*/results/PROTOCOL_NOTE.md"):
        body = note.read_text(encoding="utf-8")
        assert "68/55" not in body and "68 / 55" not in body, (
            f"{note.relative_to(REPO)} quotes a stale overlap count"
        )


def test_verifier_script_passes():
    """`scripts/build_fold_composition.py` must reproduce the records, not rewrite them."""
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "build_fold_composition.py")],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
