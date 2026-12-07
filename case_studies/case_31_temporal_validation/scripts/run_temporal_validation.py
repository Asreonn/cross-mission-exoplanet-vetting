#!/usr/bin/env python3.12
"""Prospective temporal validation — the system's forward predictions, adjudicated.

Every performance number elsewhere in this project is cross-validated. This one
is not: it is a genuine forward test.

The repository's TESS catalog snapshot (``raw_data/tess.csv``, 2025-09-28) contains
4,679 objects that TFOPWG had not yet decided (``tfopwg_disp == 'PC'``). Those rows
carried no label, so they were dropped from the training set. In the months since,
TFOPWG has adjudicated some of them independently of this work.

That gives a natural experiment: score the objects as they looked when nobody knew
the answer, then grade against the verdicts that arrived later. No cross-validation
protocol can substitute for this, because the labels did not exist at training time.

**Caveat.** TFOPWG chooses which candidates to follow
up; the adjudicated subset is not a random sample of the candidate pool. Objects
that got attention were likely the more promising or more suspicious ones. This
measures performance on the objects that happened to be resolved, which is the
population a triage system would actually be judged on, but it is not an unbiased
estimate over all candidates.

Run:
    python3.12 case_studies/case_31_temporal_validation/scripts/run_temporal_validation.py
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
sys.path.insert(0, str(CASE_STUDIES / "case_27_prospective_triage" / "scripts"))

from research_extension_utils import PHASE3, REPO_ROOT, ensure_results  # noqa: E402

# Reuse case 27's pipeline verbatim so the scoring path is identical to the one
# whose expected numbers are already pinned by tests.
from run_prospective_triage import (  # noqa: E402
    HIGH_PRIORITY_THRESHOLD,
    build_features,
    enrich,
    impute,
    standardize,
)

# The shared figure standard: one resolution, and type scaled to each
# figure's width so every figure prints at the same size (see
# paper_figures_english/scripts/figure_style.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[3]
                       / "case_studies"))
from figure_style import DPI, pt, size  # noqa: E402

CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS = ensure_results(CASE_DIR)
FIGURE_DIR = REPO_ROOT / "paper_figures_english"

SNAPSHOT_TESS = REPO_ROOT / "raw_data" / "tess.csv"
LIVE_RESOLVED = (
    REPO_ROOT
    / "case_studies"
    / "case_27_prospective_triage"
    / "results"
    / "raw"
    / "tess_resolved.csv"
)
SNAPSHOT_DATE = "2025-09-28"

PLANET_DISPOSITIONS = {"CP", "KP"}
FALSE_POSITIVE_DISPOSITIONS = {"FP", "FA"}
N_BOOTSTRAP = 5000


def load_snapshot_candidates() -> pd.DataFrame:
    """The objects that were undecided at snapshot time, as they looked then."""
    snapshot = pd.read_csv(SNAPSHOT_TESS, comment="#", low_memory=False)
    candidates = snapshot[snapshot["tfopwg_disp"] == "PC"].copy()
    print(f"  {len(candidates):,} objects were 'PC' on {SNAPSHOT_DATE}")
    return candidates


def attach_later_verdicts(scored: pd.DataFrame) -> pd.DataFrame:
    """Grade against dispositions TFOPWG issued after the snapshot."""
    resolved = pd.read_csv(LIVE_RESOLVED)
    resolved = resolved[["toi", "tfopwg_disp"]].rename(
        columns={"tfopwg_disp": "verdict"}
    )
    merged = scored.merge(resolved, on="toi", how="inner")
    merged["outcome"] = np.where(
        merged["verdict"].isin(PLANET_DISPOSITIONS),
        1,
        np.where(merged["verdict"].isin(FALSE_POSITIVE_DISPOSITIONS), 0, np.nan),
    )
    merged = merged.dropna(subset=["outcome"])
    merged["outcome"] = merged["outcome"].astype(int)
    return merged


def bootstrap_auc(
    y: np.ndarray, scores: np.ndarray, seed: int = 42
) -> tuple[float, float, float]:
    """Percentile CI for ROC-AUC. n is small here, so the interval matters."""
    from sklearn.metrics import roc_auc_score

    observed = float(roc_auc_score(y, scores))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        draws.append(roc_auc_score(y[idx], scores[idx]))
    low, high = np.percentile(draws, [2.5, 97.5])
    return observed, float(low), float(high)


def evaluate(graded: pd.DataFrame, threshold: float) -> dict:
    from sklearn.metrics import (
        average_precision_score,
        confusion_matrix,
        precision_score,
        recall_score,
    )

    y = graded["outcome"].to_numpy()
    scores = graded["planet_score"].to_numpy()
    predicted = (scores >= threshold).astype(int)

    auc, auc_low, auc_high = bootstrap_auc(y, scores)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()

    # A triage list is judged by what sits at the top of it.
    order = np.argsort(-scores)
    top_20 = y[order[:20]]

    return {
        "n_adjudicated": int(len(graded)),
        "n_became_planets": int(y.sum()),
        "n_became_false_positives": int((y == 0).sum()),
        "base_rate": round(float(y.mean()), 4),
        "roc_auc": round(auc, 4),
        "roc_auc_ci": [round(auc_low, 4), round(auc_high, 4)],
        "average_precision": round(float(average_precision_score(y, scores)), 4),
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y, predicted, zero_division=0)), 4),
        "recall": round(float(recall_score(y, predicted, zero_division=0)), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "precision_at_top_20": round(float(top_20.mean()), 4),
        "lift_at_top_20": round(float(top_20.mean() / y.mean()), 2),
        "mean_score_became_planet": round(float(scores[y == 1].mean()), 4),
        "mean_score_became_false_positive": round(float(scores[y == 0].mean()), 4),
    }


def make_figure(graded: pd.DataFrame, metrics: dict) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    fig, (left, middle, right) = plt.subplots(1, 3, figsize=size(16.5, 5.2))
    planet_color, fp_color = "#2f855a", "#c53030"

    y = graded["outcome"].to_numpy()
    scores = graded["planet_score"].to_numpy()

    # (a) score distributions by what the object turned out to be
    bins = np.linspace(0, 1, 21)
    left.hist(
        [scores[y == 1], scores[y == 0]],
        bins=bins,
        stacked=False,
        color=[planet_color, fp_color],
        label=[
            f"Became a planet (n={int(y.sum())})",
            f"Became a false positive (n={int((y == 0).sum())})",
        ],
    )
    left.axvline(metrics["threshold"], color="#2d3748", linestyle="--", linewidth=1.4)
    left.set_xlabel("Score assigned before the verdict was known")
    left.set_ylabel("Objects")
    left.set_title("(a) Scores separate the later verdicts", fontsize=pt(10.5))
    left.legend(frameon=False, fontsize=pt(8.5))
    left.spines[["top", "right"]].set_visible(False)

    # (b) ROC with bootstrap CI in the annotation
    fpr, tpr, _ = roc_curve(y, scores)
    middle.plot(fpr, tpr, color="#2b6cb0", linewidth=2)
    middle.plot([0, 1], [0, 1], color="#a0aec0", linestyle="--", linewidth=1)
    middle.set_xlabel("False positive rate")
    middle.set_ylabel("True positive rate")
    middle.set_title(
        f"(b) Forward-prediction ROC-AUC = {metrics['roc_auc']:.3f}\n"
        f"95% CI [{metrics['roc_auc_ci'][0]:.3f}, {metrics['roc_auc_ci'][1]:.3f}], "
        f"n = {metrics['n_adjudicated']}",
        fontsize=pt(10.5),
    )
    middle.spines[["top", "right"]].set_visible(False)

    # (c) does the top of the triage list actually pay off?
    order = np.argsort(-scores)
    depths = [10, 20, 30, 50]
    depths = [d for d in depths if d <= len(y)]
    precisions = [y[order[:d]].mean() * 100 for d in depths]
    bars = right.bar(range(len(depths)), precisions, color="#2b6cb0", width=0.6)
    right.axhline(
        metrics["base_rate"] * 100,
        color="#c53030",
        linestyle="--",
        linewidth=1.5,
        label=f"Base rate {metrics['base_rate'] * 100:.1f}%",
    )
    for bar, value in zip(bars, precisions):
        right.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.5,
            f"{value:.0f}%",
            ha="center",
            fontsize=pt(9),
        )
    right.set_xticks(range(len(depths)))
    right.set_xticklabels([f"top {d}" for d in depths])
    right.set_ylabel("Became planets (%)")
    right.set_ylim(0, 108)
    right.set_title("(c) Precision at the top of the triage list", fontsize=pt(10.5))
    right.legend(frameon=False, fontsize=pt(9), loc="lower right")
    right.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        f"Prospective validation: {metrics['n_adjudicated']} TESS candidates scored as of "
        f"{SNAPSHOT_DATE}, graded against TFOPWG verdicts issued afterwards",
        fontsize=pt(12),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    png = FIGURE_DIR / "fig27_temporal_validation.png"
    fig.savefig(png, dpi=DPI, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "fig27_temporal_validation.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {png.relative_to(REPO_ROOT)}")
    return png


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-figure", action="store_true")
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="redraw the figure from the saved results without refitting",
    )
    args = parser.parse_args()
    # Redrawing must not go through training: a rerun would shift numbers that
    # the manuscript quotes and the tests pin, for the sake of a font size.
    if args.figures_only:
        summary = RESULTS / "temporal_validation_summary.json"
        cases = RESULTS / "temporal_validation_cases.csv"
        if not (summary.exists() and cases.exists()):
            print("no saved results to redraw from -- run without --figures-only")
            return 1
        make_figure(pd.read_csv(cases),
                    json.loads(summary.read_text(encoding="utf-8")))
        return 0


    training = pd.read_csv(PHASE3, low_memory=False)

    print(f"[1/5] Snapshot candidates ({SNAPSHOT_DATE})")
    raw_candidates = load_snapshot_candidates()

    print("[2/5] Same feature pipeline as case 27")
    standardized = standardize(
        {"Kepler": pd.DataFrame(), "TESS": raw_candidates, "K2": pd.DataFrame()}
    )
    enriched = enrich(standardized)
    imputed = impute(enriched, training)
    candidate_fe, training_fe, feature_columns = build_features(imputed, training)

    print("[3/5] Deployable model, trained only on labels available at snapshot time")
    from sklearn.ensemble import HistGradientBoostingClassifier

    sys.path.insert(0, str(REPO_ROOT / "pipeline_2" / "scripts"))
    from config import RANDOM_STATE

    x_train = training_fe[feature_columns].replace([np.inf, -np.inf], np.nan)
    medians = x_train.median()
    x_train = x_train.fillna(medians)
    model = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.05, random_state=RANDOM_STATE
    )
    model.fit(x_train, training_fe["target"].astype(int).to_numpy())

    x_candidates = (
        candidate_fe[feature_columns].replace([np.inf, -np.inf], np.nan).fillna(medians)
    )
    scored = standardized.copy()
    scored["planet_score"] = model.predict_proba(x_candidates)[:, 1]
    scored["toi"] = raw_candidates["toi"].to_numpy()

    print("[4/5] Grading against verdicts issued after the snapshot")
    graded = attach_later_verdicts(scored)
    print(
        f"  {len(graded)} adjudicated since: "
        f"{int(graded['outcome'].sum())} planets, "
        f"{int((graded['outcome'] == 0).sum())} false positives"
    )
    if len(graded) < 20:
        print("  ! too few adjudicated objects for a meaningful estimate")
        return 1

    metrics = evaluate(graded, HIGH_PRIORITY_THRESHOLD)
    graded[
        [
            "toi",
            "candidate_name",
            "nasa_id",
            "planet_score",
            "verdict",
            "outcome",
            "period",
            "planet_radius",
        ]
    ].sort_values("planet_score", ascending=False).to_csv(
        RESULTS / "temporal_validation_cases.csv", index=False
    )

    print("[5/5] Figure")
    if not args.no_figure:
        make_figure(graded, metrics)

    # Does cross-validation predict forward performance? Report it either way.
    nested = pd.read_csv(
        REPO_ROOT / "pipeline_2" / "results" / "nested_cv_bootstrap.csv"
    )
    cv_tess_auc = float(nested.loc[nested["scope"] == "TESS", "roc_auc"].iloc[0])
    low, high = metrics["roc_auc_ci"]
    metrics["cv_comparison"] = {
        "cv_tess_roc_auc": round(cv_tess_auc, 4),
        "forward_roc_auc": metrics["roc_auc"],
        "cv_inside_forward_ci": bool(low <= cv_tess_auc <= high),
        "interpretation": (
            "cross-validation overstates forward performance"
            if cv_tess_auc > high
            else "cross-validation is consistent with forward performance"
        ),
    }
    print(
        f"\n  CV TESS AUC {cv_tess_auc:.4f} vs forward {metrics['roc_auc']:.4f} "
        f"[{low}, {high}] -> {metrics['cv_comparison']['interpretation']}"
    )

    metrics["snapshot_date"] = SNAPSHOT_DATE
    metrics["caveat"] = (
        "TFOPWG selects which candidates to follow up; the adjudicated subset is "
        "not a random sample of the candidate pool."
    )
    (RESULTS / "temporal_validation_summary.json").write_text(
        json.dumps(metrics, indent=2) + "\n"
    )
    print("\n" + json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
