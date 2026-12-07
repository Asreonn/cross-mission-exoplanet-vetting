#!/usr/bin/env python3.12
"""Decision-trace case studies — Q1 plan, work stream A.

For a balanced pool of TP / TN / FN / FP cases, records what each of the ten
agents said, which agents dissented from the final decision, and what NASA's
live catalog says about the object today.

The dissent column is the point of the exercise: an ensemble score of 0.97 that
every agent agrees on is a different kind of decision from a 0.97 that two
agents actively voted against, and only the second one tells a reviewer where
to look.

Cross-checking against NASA matches on host star **and** orbital period. Earlier
host-only matching produced a false "vindicated disagreement" (Kepler-725 b) by
comparing a training row against a *sibling* KOI's disposition; that claim was
retracted and must not be reintroduced.

Run:
    python3.12 case_studies/case_28_decision_traces/scripts/run_decision_traces.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CASE_STUDIES = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CASE_STUDIES))

from research_extension_utils import PHASE3, REPO_ROOT, ensure_results  # noqa: E402

# The shared figure standard: one resolution, and type scaled to each
# figure's width so every figure prints at the same size (see
# paper_figures_english/scripts/figure_style.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[3]
                       / "case_studies"))
from figure_style import DPI, pt, size  # noqa: E402

CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS = ensure_results(CASE_DIR)
FIGURE_DIR = REPO_ROOT / "paper_figures_english"

META_OOF = REPO_ROOT / "pipeline_2" / "results" / "meta_dataset_oof.csv"
META_PREDICTIONS = (
    REPO_ROOT / "pipeline_2" / "results" / "meta_model_oof_predictions.csv"
)

# Catalog pulls cached by case 27; reused so this script needs no network.
NASA_CACHE = (
    REPO_ROOT / "case_studies" / "case_27_prospective_triage" / "results" / "raw"
)

SELECTED_META = "lightgbm_meta_oof"


def _canonical_best_f1_threshold() -> float:
    """Read the current best-F1 OOF threshold from the canonical metrics file.

    Hardcoding this drifted once: the tuned-meta adoption (2026-07-19) moved the
    best-F1 cut from 0.5628 to 0.4847, and the decision traces silently kept
    using the old value. Reading it from ``meta_model_metrics.csv`` keeps this
    analysis pinned to whatever the pipeline currently selects.
    """
    metrics_path = REPO_ROOT / "pipeline_2" / "results" / "meta_model_metrics.csv"
    try:
        metrics = pd.read_csv(metrics_path)
        row = metrics[
            (metrics["model"] == "lightgbm_meta")
            & (metrics["strategy"] == "best_f1_oof")
        ]
        return float(row["threshold"].iloc[0])
    except (FileNotFoundError, IndexError, KeyError):
        return 0.4847  # canonical best-F1 as of the tuned-meta adoption


DECISION_THRESHOLD = _canonical_best_f1_threshold()
SUFFIX = "_oof_probability"

CASES_PER_CATEGORY = 12
N_DISSENTERS = 3
PERIOD_TOLERANCE = 0.01

AGENT_SHORT = {
    "agent_1_orbital_periodicity": "A1 orbital",
    "agent_2_transit_photometry": "A2 photometry",
    "agent_3_host_star": "A3 host star",
    "agent_4_planet_plausibility": "A4 plausibility",
    "agent_5_contamination": "A5 contamination",
    "agent_6_multi_system": "A6 multi-system",
    "agent_7_signal_quality": "A7 signal quality",
    "agent_8_false_positive": "A8 false positive",
    "agent_9_transit_diagnostic": "A9 transit diag.",
    "agent_10_centroid_pixel_contamination": "A10 centroid",
}


# ----------------------------------------------------------------- case pool


def load_cases() -> tuple[pd.DataFrame, list[str]]:
    """Join agent OOF probabilities, the meta decision, and catalog identity."""
    meta = pd.read_csv(META_OOF)
    predictions = pd.read_csv(META_PREDICTIONS)
    phase3 = pd.read_csv(
        PHASE3,
        usecols=["host_star_id", "period", "planet_radius", "snr", "source_mission"],
    )

    # The canonical (headline) configuration is Catalog-A8: eight catalog-only
    # agents. The archived Full-A10 run carries ten; both are valid inputs here,
    # anything else means the meta dataset is malformed. See runs/README.md.
    agent_columns = [c for c in meta.columns if c.endswith(SUFFIX)]
    if len(agent_columns) not in (8, 10):
        raise RuntimeError(
            f"expected 8 (Catalog-A8) or 10 (Full-A10) agents, found {len(agent_columns)}"
        )

    frame = meta[
        ["row_index", "host_star_id", "source_mission", "target"] + agent_columns
    ].copy()
    frame["meta_score"] = predictions[SELECTED_META].to_numpy()
    frame["predicted"] = (frame["meta_score"] >= DECISION_THRESHOLD).astype(int)
    # Row order is identical across these files (asserted in tests/test_no_leakage.py).
    frame["period"] = phase3["period"].to_numpy()
    frame["planet_radius"] = phase3["planet_radius"].to_numpy()
    frame["snr"] = phase3["snr"].to_numpy()
    return frame, agent_columns


def select_pool(frame: pd.DataFrame, per_category: int) -> pd.DataFrame:
    """Pick the most instructive cases in each quadrant of the confusion matrix."""
    correct_planet = frame[(frame["target"] == 1) & (frame["predicted"] == 1)]
    correct_reject = frame[(frame["target"] == 0) & (frame["predicted"] == 0)]
    missed_planet = frame[(frame["target"] == 1) & (frame["predicted"] == 0)]
    false_alarm = frame[(frame["target"] == 0) & (frame["predicted"] == 1)]

    selections = {
        # Cleanest accepts and rejects: what confident agreement looks like.
        "TP": correct_planet.nlargest(per_category, "meta_score"),
        "TN": correct_reject.nsmallest(per_category, "meta_score"),
        # Near-misses teach more than hopeless ones: the system almost had these.
        "FN": missed_planet.nlargest(per_category, "meta_score"),
        # The errors the system was most sure about.
        "FP": false_alarm.nlargest(per_category, "meta_score"),
    }
    pool = pd.concat(
        [df.assign(category=name) for name, df in selections.items()], ignore_index=True
    )
    for name, df in selections.items():
        print(f"  {name}: {len(df)} cases")
    return pool


def add_dissent(pool: pd.DataFrame, agent_columns: list[str]) -> pd.DataFrame:
    """Record which agents voted against the final decision, and how strongly.

    An agent dissents when its probability lands on the opposite side of 0.5
    from the meta decision. Dissenters are ranked by how far from 0.5 they sat:
    a 0.05 against an accept is a much louder objection than a 0.45.
    """
    out = pool.copy()
    probabilities = out[agent_columns].to_numpy()
    agent_votes = (probabilities >= 0.5).astype(int)
    decisions = out["predicted"].to_numpy()[:, None]

    disagrees = agent_votes != decisions
    strength = np.abs(probabilities - 0.5)
    # Agreeing agents are pushed to -1 so they never win the argsort.
    dissent_strength = np.where(disagrees, strength, -1.0)
    order = np.argsort(-dissent_strength, axis=1)

    out["n_dissenting_agents"] = disagrees.sum(axis=1)
    out["agent_agreement"] = 1.0 - disagrees.mean(axis=1)
    out["agent_prob_mean"] = probabilities.mean(axis=1)
    out["agent_prob_std"] = probabilities.std(axis=1)

    names, values = [], []
    for row in range(len(out)):
        picked = [
            column
            for column in order[row][:N_DISSENTERS]
            if dissent_strength[row, column] >= 0
        ]
        names.append(
            "; ".join(AGENT_SHORT[agent_columns[c][: -len(SUFFIX)]] for c in picked)
            or "none"
        )
        values.append("; ".join(f"{probabilities[row, c]:.3f}" for c in picked) or "")
    out["dissenting_agents"] = names
    out["dissenting_probabilities"] = values
    return out


# --------------------------------------------------------------- NASA lookup


def load_live_catalog() -> pd.DataFrame:
    """Every catalog row case 27 pulled, resolved and unresolved alike."""
    sources = {
        "kepler_resolved.csv": (
            "Kepler",
            "kepid",
            "koi_period",
            "koi_disposition",
            "kepoi_name",
        ),
        "kepler_candidates.csv": (
            "Kepler",
            "kepid",
            "koi_period",
            "koi_disposition",
            "kepoi_name",
        ),
        "tess_resolved.csv": ("TESS", "tid", "pl_orbper", "tfopwg_disp", "toi"),
        "tess_candidates.csv": ("TESS", "tid", "pl_orbper", "tfopwg_disp", "toi"),
        "k2_resolved.csv": (
            "K2",
            "epic_hostname",
            "pl_orbper",
            "disposition",
            "pl_name",
        ),
        "k2_candidates.csv": (
            "K2",
            "epic_hostname",
            "pl_orbper",
            "disposition",
            "pl_name",
        ),
    }
    frames = []
    for filename, (
        mission,
        id_col,
        period_col,
        disposition_col,
        name_col,
    ) in sources.items():
        path = NASA_CACHE / filename
        if not path.exists():
            continue
        raw = pd.read_csv(path, low_memory=False)
        host = (
            pd.to_numeric(
                raw[id_col].astype(str).str.extract(r"(\d+)")[0], errors="coerce"
            )
            if mission == "K2"
            else pd.to_numeric(raw[id_col], errors="coerce")
        )
        frames.append(
            pd.DataFrame(
                {
                    "source_mission": mission,
                    "host_star_id": host,
                    "nasa_period": pd.to_numeric(raw[period_col], errors="coerce"),
                    "nasa_disposition": raw[disposition_col].astype(str),
                    "nasa_name": raw[name_col].astype(str),
                }
            )
        )
    if not frames:
        raise RuntimeError(
            f"no cached catalog pulls under {NASA_CACHE} -- run case 27 first"
        )
    return pd.concat(frames, ignore_index=True).dropna(
        subset=["host_star_id", "nasa_period"]
    )


RESOLVED_TO_TARGET = {
    "CONFIRMED": 1,
    "CP": 1,
    "KP": 1,
    "FALSE POSITIVE": 0,
    "FP": 0,
    "FA": 0,
    "REFUTED": 0,
}


def dissent_error_profile(
    frame: pd.DataFrame, agent_columns: list[str]
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Does agent dissent predict where the ensemble is wrong? Measured on all rows.

    The 48 hand-picked cases illustrate the mechanism; this quantifies it across
    the whole dataset, which is what turns "the agents disagreed here" from an
    anecdote into a usable review-triage signal.
    """
    probabilities = frame[agent_columns].to_numpy()
    predicted = frame["predicted"].to_numpy()
    dissent = ((probabilities >= 0.5).astype(int) != predicted[:, None]).sum(axis=1)
    wrong = (predicted != frame["target"].to_numpy()).astype(int)

    profile = (
        pd.DataFrame({"n_dissenting_agents": dissent, "is_error": wrong})
        .groupby("n_dissenting_agents")
        .agg(n_objects=("is_error", "size"), n_errors=("is_error", "sum"))
        .reset_index()
    )
    profile["error_rate"] = (profile["n_errors"] / profile["n_objects"]).round(4)

    unanimous = wrong[dissent == 0].mean()
    contested = wrong[dissent >= 4].mean()
    stats = {
        "overall_error_rate": round(float(wrong.mean()), 4),
        "error_rate_no_dissent": round(float(unanimous), 4),
        "error_rate_4plus_dissent": round(float(contested), 4),
        "error_rate_ratio": round(float(contested / unanimous), 1),
        "share_of_errors_with_3plus_dissent": round(
            float(wrong[dissent >= 3].sum() / wrong.sum()), 4
        ),
        "share_of_objects_with_3plus_dissent": round(float((dissent >= 3).mean()), 4),
    }
    return profile, stats


def uncertainty_comparison(
    frame: pd.DataFrame, agent_columns: list[str], n_quantiles: int = 5
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Is agent dissent just score uncertainty wearing a hat?

    Distance from the decision threshold is the *stronger* error ranker. What dissent adds is
    discrimination *within* the uncertain band, where the errors actually live,
    and a named physical hypothesis for why a case is contested -- which an
    undifferentiated uncertainty score cannot give a reviewer.
    """
    from sklearn.metrics import roc_auc_score

    probabilities = frame[agent_columns].to_numpy()
    score = frame["meta_score"].to_numpy()
    predicted = frame["predicted"].to_numpy()
    error = (predicted != frame["target"].to_numpy()).astype(int)

    dissent = ((probabilities >= 0.5).astype(int) != predicted[:, None]).sum(axis=1)
    # Higher = closer to the threshold = less certain.
    uncertainty = -np.abs(score - DECISION_THRESHOLD)

    n, n_errors = len(error), int(error.sum())
    coverage_points = [0.05, 0.10, 0.20, 0.50]
    rows = []
    for name, ranking in (
        ("dissent_count", dissent.astype(float)),
        ("score_uncertainty", uncertainty),
        ("random", np.random.default_rng(42).random(n)),
    ):
        order = np.argsort(-ranking, kind="stable")
        captured = np.cumsum(error[order])
        row = {
            "ranking": name,
            "error_auc": round(float(roc_auc_score(error, ranking)), 4),
        }
        for fraction in coverage_points:
            row[f"errors_caught_at_{int(fraction * 100)}pct"] = round(
                float(captured[int(round(fraction * n)) - 1] / n_errors), 4
            )
        rows.append(row)
    comparison = pd.DataFrame(rows)

    # Conditional test: hold uncertainty roughly fixed, vary dissent.
    quantile = pd.qcut(
        pd.Series(uncertainty), n_quantiles, labels=False, duplicates="drop"
    )
    bucket = pd.cut(pd.Series(dissent), [-1, 1, 3, 10], labels=["0-1", "2-3", "4+"])
    stratified = (
        pd.DataFrame(
            {"uncertainty_quintile": quantile, "dissent_bin": bucket, "is_error": error}
        )
        .pivot_table(
            index="uncertainty_quintile",
            columns="dissent_bin",
            values="is_error",
            aggfunc=["mean", "size"],
            observed=True,
        )
        .round(4)
    )
    stratified.columns = [f"{stat}_{level}" for stat, level in stratified.columns]

    from scipy.stats import spearmanr

    most_uncertain = quantile == quantile.max()
    rho, p_value = spearmanr(
        dissent[most_uncertain.to_numpy()], error[most_uncertain.to_numpy()]
    )
    stats = {
        "dissent_error_auc": round(float(roc_auc_score(error, dissent)), 4),
        "uncertainty_error_auc": round(float(roc_auc_score(error, uncertainty)), 4),
        "uncertainty_is_stronger_ranker": bool(
            roc_auc_score(error, uncertainty) > roc_auc_score(error, dissent)
        ),
        "within_most_uncertain_quintile": {
            "spearman_rho": round(float(rho), 4),
            "p_value": float(f"{p_value:.3g}"),
            "n": int(most_uncertain.sum()),
            "n_errors": int(error[most_uncertain.to_numpy()].sum()),
        },
    }
    return comparison, stratified.reset_index(), stats


def add_nasa_crosscheck(pool: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """Attach today's catalog verdict for each case, matched on host AND period."""
    out = pool.reset_index(drop=True).copy()
    out["_row"] = out.index

    merged = out[["_row", "host_star_id", "source_mission", "period", "target"]].merge(
        catalog, on=["host_star_id", "source_mission"], how="inner"
    )
    close = (
        merged["nasa_period"] - merged["period"]
    ).abs() <= PERIOD_TOLERANCE * merged["period"].abs()
    matched = merged[close].copy()
    matched["nasa_target"] = matched["nasa_disposition"].map(RESOLVED_TO_TARGET)

    # Prefer a resolved disposition when a row matches both a resolved and an
    # unresolved catalog entry (the duplicate-KOI case).
    matched = matched.sort_values("nasa_target", na_position="last").drop_duplicates(
        "_row"
    )
    lookup = matched.set_index("_row")

    out["nasa_disposition"] = out["_row"].map(lookup["nasa_disposition"])
    out["nasa_name"] = out["_row"].map(lookup["nasa_name"])
    nasa_target = out["_row"].map(lookup["nasa_target"])

    verdict = pd.Series("no_nasa_record", index=out.index, dtype=object)
    verdict[out["nasa_disposition"].notna() & nasa_target.isna()] = "NOW_UNRESOLVED"
    agreed = nasa_target.notna() & (nasa_target == out["target"])
    disagreed = nasa_target.notna() & (nasa_target != out["target"])
    verdict[agreed] = "AGREE"
    verdict[disagreed] = "LABEL_DISAGREES_WITH_NASA"
    out["label_vs_nasa"] = verdict

    return out.drop(columns="_row")


# ------------------------------------------------------------------- outputs


def build_table(pool: pd.DataFrame, agent_columns: list[str]) -> pd.DataFrame:
    columns = [
        "category",
        "row_index",
        "source_mission",
        "host_star_id",
        "period",
        "planet_radius",
        "snr",
        "target",
        "predicted",
        "meta_score",
        "agent_agreement",
        "n_dissenting_agents",
        "dissenting_agents",
        "dissenting_probabilities",
        "agent_prob_mean",
        "agent_prob_std",
        "nasa_disposition",
        "nasa_name",
        "label_vs_nasa",
    ] + agent_columns
    table = pool[columns].copy()
    table = table.rename(
        columns={c: AGENT_SHORT[c[: -len(SUFFIX)]] for c in agent_columns}
    )
    return table.sort_values(["category", "meta_score"], ascending=[True, False])


def make_triage_figure(
    frame: pd.DataFrame,
    agent_columns: list[str],
    profile: pd.DataFrame,
    stratified: pd.DataFrame,
) -> Path:
    """fig24: what dissent buys, stated so a reviewer cannot misread it.

    Panel (b) deliberately shows dissent LOSING to score uncertainty as a pure
    error ranker. Hiding that would invite the obvious objection; showing it
    lets panel (c) make the claim that actually holds.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    probabilities = frame[agent_columns].to_numpy()
    score = frame["meta_score"].to_numpy()
    predicted = frame["predicted"].to_numpy()
    error = (predicted != frame["target"].to_numpy()).astype(int)
    dissent = ((probabilities >= 0.5).astype(int) != predicted[:, None]).sum(axis=1)
    uncertainty = -np.abs(score - DECISION_THRESHOLD)
    n, n_errors = len(error), int(error.sum())

    fig, (left, middle, right) = plt.subplots(1, 3, figsize=size(17, 5.2))

    # (a) error rate by dissent count
    bars = profile[profile["n_objects"] >= 20]
    left.bar(
        bars["n_dissenting_agents"],
        bars["error_rate"] * 100,
        color="#2b6cb0",
        width=0.75,
    )
    for _, row in bars.iterrows():
        left.text(
            row["n_dissenting_agents"],
            row["error_rate"] * 100 + 0.4,
            f"{row['error_rate'] * 100:.1f}",
            ha="center",
            fontsize=pt(7.5),
            color="#2d3748",
        )
    left.set_xlabel(f"Dissenting agents (of {len(agent_columns)})")
    left.set_ylabel("Error rate (%)")
    left.set_title("(a) Errors concentrate where agents disagree", fontsize=pt(10.5))
    left.spines[["top", "right"]].set_visible(False)

    # (b) risk-coverage: dissent vs score uncertainty vs random
    grid = np.linspace(0.01, 1.0, 100)
    for name, ranking, color, style in (
        ("Score uncertainty", uncertainty, "#c53030", "-"),
        ("Agent dissent", dissent.astype(float), "#2b6cb0", "-"),
        ("Random", np.random.default_rng(42).random(n), "#a0aec0", "--"),
    ):
        order = np.argsort(-ranking, kind="stable")
        captured = np.cumsum(error[order]) / n_errors
        middle.plot(
            grid * 100,
            [captured[int(round(g * n)) - 1] * 100 for g in grid],
            color=color,
            linestyle=style,
            linewidth=2,
            label=name,
        )
    middle.set_xlabel("Objects sent to human review (%)")
    middle.set_ylabel("System errors caught (%)")
    middle.set_title("(b) Score uncertainty is the stronger ranker", fontsize=pt(10.5))
    middle.legend(frameon=False, fontsize=pt(9), loc="lower right")
    middle.spines[["top", "right"]].set_visible(False)

    # (c) dissent still stratifies within a fixed uncertainty band
    quantile = pd.qcut(pd.Series(uncertainty), 5, labels=False, duplicates="drop")
    top_band = quantile == quantile.max()
    bins = [(0, 1, "0-1"), (2, 3, "2-3"), (4, 10, "4+")]
    rates, counts = [], []
    for low, high, _ in bins:
        mask = top_band.to_numpy() & (dissent >= low) & (dissent <= high)
        rates.append(error[mask].mean() * 100)
        counts.append(int(mask.sum()))
    positions = np.arange(len(bins))
    right.bar(positions, rates, color=["#90cdf4", "#4299e1", "#2a4365"], width=0.6)
    for position, rate, count in zip(positions, rates, counts):
        right.text(
            position,
            rate + 0.4,
            f"{rate:.1f}%\nn={count:,}",
            ha="center",
            fontsize=pt(8.5),
            color="#2d3748",
        )
    right.set_xticks(positions)
    right.set_xticklabels([label for _, _, label in bins])
    right.set_xlabel("Dissenting agents")
    right.set_ylabel("Error rate (%)")
    right.set_ylim(0, max(rates) * 1.35)
    right.set_title(
        "(c) ...but adds signal the score misses\n(most-uncertain quintile only)",
        fontsize=pt(10.5),
    )
    right.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "Agent dissent as a review-triage signal: a real but secondary ranker, "
        "and a diagnostic the score cannot provide",
        fontsize=pt(12),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    png = FIGURE_DIR / "fig24_dissent_triage.png"
    fig.savefig(png, dpi=DPI, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "fig24_dissent_triage.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {png.relative_to(REPO_ROOT)}")
    return png


def make_figure(
    pool: pd.DataFrame, agent_columns: list[str], per_panel: int = 5
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    categories = ["TP", "TN", "FN", "FP"]
    titles = {
        "TP": "True positive — confident accept",
        "TN": "True negative — confident reject",
        "FN": "False negative — missed planet",
        "FP": "False positive — false alarm",
    }
    labels = [AGENT_SHORT[c[: -len(SUFFIX)]] for c in agent_columns]

    fig, axes = plt.subplots(1, 4, figsize=size(19, 6), sharey=True)
    for axis, category in zip(axes, categories):
        subset = pool[pool["category"] == category].head(per_panel)
        matrix = subset[agent_columns].to_numpy().T
        image = axis.imshow(matrix, cmap="RdYlBu_r", vmin=0, vmax=1, aspect="auto")

        for (row, column), value in np.ndenumerate(matrix):
            axis.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=pt(7),
                color="white" if value < 0.25 or value > 0.75 else "black",
            )

        axis.set_xticks(range(len(subset)))
        # Five decimals, so a saturated OOF score never renders as a bare
        # "1.000" and gets mistaken for a quarantined in-sample metric.
        axis.set_xticklabels(
            [
                f"{m}\n{s:.5f}"
                for m, s in zip(subset["source_mission"], subset["meta_score"])
            ],
            fontsize=pt(8),
        )
        axis.set_title(titles[category], fontsize=pt(10))
        axis.set_xlabel("case (mission / meta score)", fontsize=pt(8))

    axes[0].set_yticks(range(len(labels)))
    axes[0].set_yticklabels(labels, fontsize=pt(9))

    fig.colorbar(
        image, ax=axes, fraction=0.015, pad=0.01, label="agent OOF probability"
    )
    fig.suptitle(
        "Decision traces: what each agent said, per confusion-matrix quadrant "
        f"(meta threshold {DECISION_THRESHOLD:.4f})",
        fontsize=pt(12),
    )

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    png = FIGURE_DIR / "fig22_decision_traces.png"
    fig.savefig(png, dpi=DPI, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "fig22_decision_traces.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {png.relative_to(REPO_ROOT)}")
    return png


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases-per-category", type=int, default=CASES_PER_CATEGORY)
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()

    print("[1/4] Loading OOF predictions and agent traces")
    frame, agent_columns = load_cases()
    print(
        f"  {len(frame):,} rows, {len(agent_columns)} agents, threshold {DECISION_THRESHOLD}"
    )

    print("[2/4] Selecting the case pool")
    pool = select_pool(frame, args.cases_per_category)
    pool = add_dissent(pool, agent_columns)

    profile, dissent_stats = dissent_error_profile(frame, agent_columns)
    profile.to_csv(RESULTS / "dissent_error_profile.csv", index=False)

    comparison, stratified, uncertainty_stats = uncertainty_comparison(
        frame, agent_columns
    )
    comparison.to_csv(RESULTS / "triage_signal_comparison.csv", index=False)
    stratified.to_csv(RESULTS / "dissent_within_uncertainty.csv", index=False)
    print(
        f"  error-ranking AUC: dissent {uncertainty_stats['dissent_error_auc']}"
        f" vs score uncertainty {uncertainty_stats['uncertainty_error_auc']}"
        f" (uncertainty stronger: {uncertainty_stats['uncertainty_is_stronger_ranker']})"
    )
    print(
        f"  dissent vs error: {dissent_stats['error_rate_no_dissent']:.4f} when unanimous"
        f" -> {dissent_stats['error_rate_4plus_dissent']:.4f} at 4+ dissenters"
        f" ({dissent_stats['error_rate_ratio']}x)"
    )

    print("[3/4] Cross-checking against the live NASA catalog (host + period)")
    pool = add_nasa_crosscheck(pool, load_live_catalog())
    verdicts = pool["label_vs_nasa"].value_counts().to_dict()
    for verdict, count in verdicts.items():
        print(f"  {verdict:<28} {count}")

    table = build_table(pool, agent_columns)
    output = RESULTS / "decision_traces_extended.csv"
    table.to_csv(output, index=False)
    print(f"  wrote {output.relative_to(REPO_ROOT)} ({len(table)} cases)")

    print("[4/4] Figures")
    if not args.no_figure:
        make_figure(pool, agent_columns)
        make_triage_figure(frame, agent_columns, profile, stratified)

    summary = {
        "n_cases": int(len(table)),
        "cases_per_category": int(args.cases_per_category),
        "decision_threshold": DECISION_THRESHOLD,
        "label_vs_nasa": verdicts,
        "dissent_vs_error": dissent_stats,
        "triage_signal_comparison": uncertainty_stats,
        "mean_dissenting_agents_by_category": (
            pool.groupby("category")["n_dissenting_agents"].mean().round(2).to_dict()
        ),
        "mean_agent_agreement_by_category": (
            pool.groupby("category")["agent_agreement"].mean().round(3).to_dict()
        ),
    }
    (RESULTS / "decision_traces_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print("\n" + json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
