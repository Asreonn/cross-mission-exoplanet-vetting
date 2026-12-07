"""Nothing in the live pipeline may read a file that has been superseded.

Three different leave-one-mission-out tables existed in this repository at once, none
of them labelled. tests/test_claims_audit.py asserted the leaky values as current while
§4.3 reported the clean ones, and case_30's builders regenerated a comparison matrix that
contradicted the manuscript. The superseded files now live under SUPERSEDED/ with a
manifest; these tests keep them there and keep them out of the live paths.
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
ARCHIVE = REPO / "archive/superseded"

#: Directories that produce or check the numbers the manuscript reports.
LIVE = ("scripts", "tests", "paper_figures_english/scripts", "pipeline_2/scripts")

#: Files moved out of the live tree, by basename.
RETIRED = ("leave_one_mission_results.csv", "domain_adaptation_lomo.csv")


def _live_sources() -> list[Path]:
    files: list[Path] = []
    for folder in LIVE:
        files.extend((REPO / folder).rglob("*.py"))
    for case in (REPO / "case_studies").glob("case_*/scripts/*.py"):
        files.append(case)
    here = Path(__file__).resolve()
    return [f for f in files
            if "__pycache__" not in str(f) and f.resolve() != here]


def test_archive_has_a_manifest():
    readme = ARCHIVE / "README.md"
    assert readme.exists(), "archive/superseded/ must explain why each file is there"
    text = readme.read_text(encoding="utf-8")
    for name in RETIRED:
        assert name in text, f"{name} is archived but the manifest does not mention it"


def test_retired_files_are_only_in_the_archive():
    for name in RETIRED:
        elsewhere = [p for p in REPO.rglob(name) if ARCHIVE not in p.parents]
        assert not elsewhere, f"{name} reappeared outside archive/superseded/: {elsewhere}"


@pytest.mark.parametrize("name", RETIRED)
def test_no_live_script_reads_a_retired_file(name):
    """No live path may point at a retired file anywhere except inside the archive.

    A superseded producer may still be run -- the feature-shift half of case 23 is
    current -- so writing the retired table into SUPERSEDED/ is allowed. What is not
    allowed is a live location: that is how the leaky table would walk back in.
    """
    offenders = []
    for path in _live_sources():
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        for index, line in enumerate(lines):
            if name not in line or line.lstrip().startswith("#"):
                continue
            window = " ".join(lines[max(0, index - 3): index + 2])
            if "archive/superseded" in window or "archive" in window:
                continue
            offenders.append(f"{path.relative_to(REPO)}:{index + 1}: {line.strip()[:80]}")
    assert not offenders, "\n".join(offenders)


def test_the_clean_lomo_table_carries_both_arms():
    """The leakage comparison in §4.3 needs both protocols in one file, or it is not a control."""
    import pandas as pd

    table = pd.read_csv(
        REPO / "case_studies" / "case_23_domain_adaptation" / "results" / "clean_lomo_results.csv"
    )
    assert set(table["protocol"]) == {"refit_per_split", "shared_agent_layer"}
    assert set(table["held_mission"]) == {"Kepler", "K2", "TESS"}
    assert table["n_features"].nunique() == 1, "the two arms must use the same feature count"
