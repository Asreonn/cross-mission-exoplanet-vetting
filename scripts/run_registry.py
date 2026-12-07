"""Which training run the manuscript is allowed to quote.

`runs/README.md` is the human-readable registry; this module is the machine-readable half of
it. Every measurement script, figure generator and number checker resolves its inputs through
`canonical_results()` so that promoting a new run is a one-line change here rather than a
search-and-replace across a dozen files that will inevitably miss one.

Archived runs stay readable through `archived_results()`, but a number sourced from one of
them has to say so in its caption.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"

# The reported evaluation (Tables 7-10, Figures 6-11, Sections 4.1-4.4):
# labeled transit candidates; host features over the full catalog; GroupKFold(5) on
# physical_host_group_id; the eight configured agent ensembles rebuilt inside every outer
# training partition; deployable rank blend; eight seeds; every ablation on the same outer
# folds. Written by experiments/physical_host_full.py.
REPORTED_RUN = "2026-12-07_catalog_v4_physical_host"
PRIMARY_RUN = REPORTED_RUN

# The catalog/engineered/system-context columns of the 110-column matrix are read
# from this run's meta table (label-free row-wise and within-host transforms); its
# agent columns are NOT used by the reported evaluation, which rebuilds the agents
# inside every outer fold. Catalog-only, eight agents, no Robovetter flags.
CANONICAL_RUN = "2026-09-17_catalog_v2"

# Development-stage evaluations, superseded by REPORTED_RUN. They fold on
# mission-native host IDs and/or reuse full-sample agent columns; kept for the
# record of how the recipe was selected (W1-W9 search).
DEVELOPMENT_RUNS = {
    "2026-09-18_catalog_v3_rankblend": "Rank blend on mission-native host-ID folds with "
    "full-sample agent OOF columns (model-selection stage).",
    "2026-09-19_catalog_v3_nested": "One-seed nested check on mission-native host-ID folds; "
    "highest-weight learner per agent.",
    "2026-09-19_catalog_v3_physical_host": "Physical-host nested run with the highest-weight "
    "learner per agent; superseded by the full-ensemble run.",
    "2026-12-07_catalog_v3_physical_host_full": "Physical-host nested run with sibling features "
    "computed on adjudicated rows only, a pooled (transductive) rank blend and hard-FN weights "
    "from the stacked matrix; superseded by catalog_v4.",
}

# Superseded runs. Legitimate only where a caption names them.
ARCHIVED_RUNS = {
    "2026-08-17_catalog_A8": (
        "Previous canonical run. Same eight agents, but the meta-model could not see the raw "
        "catalog and both it and its baseline read the Kepler-only Robovetter flags."
    ),
    "2026-07-19_full_A10": (
        "Ten agents including light-curve and pixel evidence. Out of scope for a catalog-only "
        "system; retained for the contribution measurement only."
    ),
}


def canonical_run_dir() -> Path:
    return RUNS_DIR / CANONICAL_RUN


def reported_results() -> Path:
    return RUNS_DIR / REPORTED_RUN / "results"


def primary_results() -> Path:
    return reported_results()


def canonical_results() -> Path:
    return canonical_run_dir() / "results"


def canonical_models() -> Path:
    return canonical_run_dir() / "models"


def archived_results(run: str) -> Path:
    if run not in ARCHIVED_RUNS:
        raise KeyError(
            f"{run!r} is not a registered archived run; known: {sorted(ARCHIVED_RUNS)}"
        )
    return RUNS_DIR / run / "results"
