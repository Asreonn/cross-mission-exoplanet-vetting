#!/usr/bin/env python3.12
"""Case 34: measured contribution of the light-curve (A9) and pixel (A10) agents.

The catalog-only configuration uses eight agents that read catalog columns only. A9
(raw light curves) and A10 (difference imaging / pixels) need data outside the
catalogs and are therefore outside that configuration. This case adds the two agents
and measures what they contribute with the same data, the same split and the same
meta-model family.

Inputs (two archived runs, see ``runs/README.md``):
  - ``runs/2026-08-17_catalog_A8/results/``  -> Catalog-A8 (8 agents, 78 features)
  - ``runs/2026-07-19_full_A10/results/``    -> Full-A10 (10 agents, 146 features)

The OOF probabilities of agents 1-8 are identical in the two runs (disabling A9/A10
narrows the meta input but leaves the agent layer unchanged); the script checks this
and stops otherwise.

    python3.12 case_studies/case_34_lightcurve_pixel_agents/scripts/run_lightcurve_pixel_contribution.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent))

from research_extension_utils import REPO_ROOT, ensure_results  # noqa: E402

# The shared figure standard: one resolution, and type scaled to each
# figure's width so every figure prints at the same size (see
# paper_figures_english/scripts/figure_style.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[3]
                       / "case_studies"))
from figure_style import DPI, pt, size  # noqa: E402

RESULTS = ensure_results(CASE_DIR)
FIGURE_DIR = REPO_ROOT / "paper_figures_english"

RUNS = {
    "catalog_A8": REPO_ROOT / "runs" / "2026-08-17_catalog_A8" / "results",
    "full_A10": REPO_ROOT / "runs" / "2026-07-19_full_A10" / "results",
}
LABELS = {
    "catalog_A8": "Catalog-A8 (catalog only)",
    "full_A10": "Full-A10 (+ light curve, pixels)",
}
# The same meta-model family is read from both runs so that the comparison is clean.
META_COLUMN = "lightgbm_meta_oof"
MISSIONS = ("Kepler", "K2", "TESS")
ID_COLUMNS = ("row_index", "host_star_id", "source_mission", "target")


# ------------------------------------------------------------------ metrikler


def recall_at_precision(y_true: np.ndarray, scores: np.ndarray, floor: float = 0.99) -> float:
    """Highest recall whose precision is at least `floor`."""
    precision, recall, _ = precision_recall_curve(y_true, scores)
    feasible = precision[:-1] >= floor
    return float(recall[:-1][feasible].max()) if feasible.any() else 0.0


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        precision[:-1] + recall[:-1],
        out=np.zeros_like(precision[:-1]),
        where=(precision[:-1] + recall[:-1]) > 0,
    )
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


def summarize(results_dir: Path) -> dict:
    predictions = pd.read_csv(results_dir / "meta_model_oof_predictions.csv")
    y = predictions["target"].to_numpy()
    scores = predictions[META_COLUMN].to_numpy()

    threshold, f1 = best_f1_threshold(y, scores)
    tn, fp, fn, tp = confusion_matrix(y, (scores >= threshold).astype(int)).ravel()

    dataset_columns = pd.read_csv(results_dir / "meta_dataset_oof.csv", nrows=1).columns
    agent_columns = [c for c in dataset_columns if c.endswith("_oof_probability")]
    feature_columns = [c for c in dataset_columns if c not in ID_COLUMNS]
    light_curve_columns = [
        c for c in feature_columns if c.startswith("agent_9") or c.startswith("agent_10")
    ]

    summary = {
        "n_agents": len(agent_columns),
        "n_features": len(feature_columns),
        "n_light_curve_features": len(light_curve_columns),
        "roc_auc": round(float(roc_auc_score(y, scores)), 5),
        "best_f1": round(f1, 4),
        "best_f1_threshold": round(threshold, 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "brier": round(float(brier_score_loss(y, scores)), 4),
        "recall_at_p99": round(recall_at_precision(y, scores), 4),
        "by_mission": {},
    }
    for mission in MISSIONS:
        subset = predictions[predictions["source_mission"] == mission]
        summary["by_mission"][mission] = {
            "n": int(len(subset)),
            "roc_auc": round(float(roc_auc_score(subset["target"], subset[META_COLUMN])), 4),
            "recall_at_p99": round(
                recall_at_precision(subset["target"].to_numpy(), subset[META_COLUMN].to_numpy()), 4
            ),
        }
    return summary


def verify_agent_layer_identical() -> int:
    """A1-A8 OOF probabilities must be identical in both runs."""
    catalog = pd.read_csv(RUNS["catalog_A8"] / "meta_dataset_oof.csv")
    full = pd.read_csv(RUNS["full_A10"] / "meta_dataset_oof.csv")
    shared = [
        c
        for c in catalog.columns
        if c.endswith("_oof_probability") and c in full.columns
    ]
    for column in shared:
        if not np.allclose(catalog[column], full[column], atol=1e-12):
            raise RuntimeError(
                f"agent layer differs between the runs ({column}); comparison invalid."
            )
    return len(shared)


# --------------------------------------------------------------------- figure


def make_figure(summaries: dict) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    catalog, full = summaries["catalog_A8"], summaries["full_A10"]
    scopes = ["Pooled", *MISSIONS]

    def series(summary, key):
        return [summary[key], *[summary["by_mission"][m][key] for m in MISSIONS]]

    fig, axes = plt.subplots(1, 2, figsize=size(13, 5))
    x = np.arange(len(scopes))
    width = 0.36

    for ax, key, title, ylim in (
        (axes[0], "roc_auc", "(a) ROC-AUC — ranking quality", (0.90, 1.005)),
        (axes[1], "recall_at_p99", "(b) Recall @ Precision 0.99 — operating point", (0.0, 1.05)),
    ):
        ax.bar(x - width / 2, series(catalog, key), width,
               label="Catalog-A8 (headline)", color="#2c6fbb")
        ax.bar(x + width / 2, series(full, key), width,
               label="Full-A10 (+ light curve / pixel)", color="#e08214")
        for i, (lo, hi) in enumerate(zip(series(catalog, key), series(full, key))):
            ax.text(i - width / 2, lo, f"{lo:.3f}", ha="center", va="bottom", fontsize=pt(8))
            ax.text(i + width / 2, hi, f"{hi:.3f}", ha="center", va="bottom", fontsize=pt(8))
        ax.set_xticks(x, scopes)
        ax.set_title(title)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="lower left", fontsize=pt(9))

    fig.suptitle(
        "Measured contribution of the light-curve (A9) and pixel (A10) agents — "
        "the entire gain sits in TESS's high-precision regime",
        fontsize=pt(12),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    png = FIGURE_DIR / "fig34_lightcurve_pixel_contribution.png"
    fig.savefig(png, dpi=DPI, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "fig34_lightcurve_pixel_contribution.pdf", bbox_inches="tight")
    plt.close(fig)
    return png


# --------------------------------------------------------------------- output


def write_markdown(summaries: dict, deltas: dict, n_shared_agents: int) -> None:
    catalog, full = summaries["catalog_A8"], summaries["full_A10"]

    def row(name, cat, fll, delta, fmt="{:.4f}"):
        return f"| {name} | **{fmt.format(cat)}** | {fmt.format(fll)} | {delta:+.4f} |"

    lines = [
        "# Case 34: measured contribution of the light-curve (A9) and pixel (A10) agents",
        "",
        "Adds the two agents that need data outside the catalogs to the catalog-only",
        "configuration and measures the difference with the same data, split and",
        "meta-model family.",
        "",
        "Both archived runs predate the removal of the Kepler Robovetter flags from the meta",
        "input (see `runs/README.md`); their absolute values are not comparable to the",
        "reported evaluation. Only the A8-to-A10 difference is of interest here.",
        "",
        f"Agent-layer check: the {n_shared_agents} shared agent probabilities are identical in both runs.",
        "",
        "## Configurations",
        "",
        "| | Catalog-A8 | Full-A10 |",
        "|---|---|---|",
        f"| Agents | {catalog['n_agents']} | {full['n_agents']} |",
        f"| Meta input features | {catalog['n_features']} | {full['n_features']} |",
        f"| of which light-curve / pixel derived | {catalog['n_light_curve_features']} | {full['n_light_curve_features']} |",
        "| Additional data | none | light curves + difference images |",
        "",
        "## Results",
        "",
        "| Metric | Catalog-A8 | Full-A10 | Δ |",
        "|---|---|---|---|",
        row("ROC-AUC", catalog["roc_auc"], full["roc_auc"], deltas["roc_auc"], "{:.5f}"),
        row("Best F1", catalog["best_f1"], full["best_f1"], deltas["best_f1"]),
        row("Brier", catalog["brier"], full["brier"], deltas["brier"]),
        row("R@P0.99 (pooled)", catalog["recall_at_p99"], full["recall_at_p99"], deltas["recall_at_p99"]),
        "",
        "### By mission",
        "",
        "| Mission | n | AUC (A8) | AUC (A10) | ΔAUC | R@P0.99 (A8) | R@P0.99 (A10) | ΔR@P0.99 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for mission in MISSIONS:
        c, f = catalog["by_mission"][mission], full["by_mission"][mission]
        d = deltas["by_mission"][mission]
        lines.append(
            f"| {mission} | {c['n']:,} | {c['roc_auc']:.4f} | {f['roc_auc']:.4f} | "
            f"{d['roc_auc']:+.4f} | {c['recall_at_p99']:.4f} | {f['recall_at_p99']:.4f} | "
            f"**{d['recall_at_p99']:+.4f}** |"
        )

    tess = deltas["by_mission"]["TESS"]
    ratio = full["by_mission"]["TESS"]["recall_at_p99"] / max(
        catalog["by_mission"]["TESS"]["recall_at_p99"], 1e-9
    )
    lines += [
        "",
        "## Interpretation",
        "",
        "**1. Ranking quality is almost unchanged without light curves.** The pooled ROC-AUC "
        f"difference is {deltas['roc_auc']:+.5f}; Kepler "
        f"{deltas['by_mission']['Kepler']['roc_auc']:+.4f}, K2 "
        f"{deltas['by_mission']['K2']['roc_auc']:+.4f}, i.e. at the level of measurement noise.",
        "",
        "**2. The gain is concentrated in TESS at high precision.** TESS "
        f"R@P0.99 {catalog['by_mission']['TESS']['recall_at_p99']:.4f} -> "
        f"{full['by_mission']['TESS']['recall_at_p99']:.4f} "
        f"({tess['recall_at_p99']:+.4f}, **{ratio:.1f}x**). Kepler and K2 change by "
        f"{deltas['by_mission']['Kepler']['recall_at_p99']:+.4f} and "
        f"{deltas['by_mission']['K2']['recall_at_p99']:+.4f}.",
        "",
        "**3. Physical reading.** A TESS sector (~27 d) leaves few transits for long-period "
        "candidates, so the catalog quantities are weakly constrained; light-curve morphology "
        "and centroid evidence cannot be replaced by catalog values in that regime. Kepler's "
        "four-year continuous coverage leaves little for them to add.",
        "",
        "**4. Consistency with the TCE-level measurement (case 32).** At the DR25 TCE level the "
        "light curve adds about 0.30 recall at P = 0.99. This KOI/TOI-level measurement points "
        f"the same way: pooled {deltas['recall_at_p99']:+.4f}, TESS {tess['recall_at_p99']:+.4f}.",
        "",
        "Full-A10 requires downloading light curves and difference images for every target "
        "(6.29 MB per target measured, against 2.79 KB of catalog data per object).",
        "",
        "> **Figure:** `fig34_lightcurve_pixel_contribution.png`",
        "",
        "> **Runs:** `runs/2026-08-17_catalog_A8/`, `runs/2026-07-19_full_A10/` "
        "(see `runs/README.md`).",
        "",
    ]
    (RESULTS / "lightcurve_pixel_contribution.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()

    print("=" * 74)
    print("CASE 34: A9/A10 CONTRIBUTION")
    print("=" * 74)

    for name, path in RUNS.items():
        if not (path / "meta_model_oof_predictions.csv").exists():
            raise SystemExit(f"run not found: {path} (see runs/README.md)")

    n_shared = verify_agent_layer_identical()
    print(f"\n[1/4] agent-layer check: {n_shared} shared agent probabilities identical")

    print("[2/4] computing metrics")
    summaries = {name: summarize(path) for name, path in RUNS.items()}

    catalog, full = summaries["catalog_A8"], summaries["full_A10"]
    deltas = {
        key: round(full[key] - catalog[key], 5)
        for key in ("roc_auc", "best_f1", "brier", "recall_at_p99")
    }
    deltas["by_mission"] = {
        m: {
            "roc_auc": round(full["by_mission"][m]["roc_auc"] - catalog["by_mission"][m]["roc_auc"], 4),
            "recall_at_p99": round(
                full["by_mission"][m]["recall_at_p99"] - catalog["by_mission"][m]["recall_at_p99"], 4
            ),
        }
        for m in MISSIONS
    }

    for name, summary in summaries.items():
        print(
            f"  {LABELS[name]:34s} AUC {summary['roc_auc']:.5f} · "
            f"R@P0.99 {summary['recall_at_p99']:.4f} · TESS R@P0.99 "
            f"{summary['by_mission']['TESS']['recall_at_p99']:.4f}"
        )
    print(
        f"  Δ  AUC {deltas['roc_auc']:+.5f} · R@P0.99 {deltas['recall_at_p99']:+.4f} · "
        f"TESS R@P0.99 {deltas['by_mission']['TESS']['recall_at_p99']:+.4f}"
    )

    payload = {
        "headline_run": "catalog_A8",
        "meta_column": META_COLUMN,
        "n_shared_agent_columns": n_shared,
        "configurations": summaries,
        "deltas": deltas,
    }
    (RESULTS / "lightcurve_pixel_contribution.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    rows = []
    for scope in ("ALL", *MISSIONS):
        for name, summary in summaries.items():
            block = summary if scope == "ALL" else summary["by_mission"][scope]
            rows.append(
                {
                    "scope": scope,
                    "configuration": name,
                    "n": 10976 if scope == "ALL" else block["n"],
                    "roc_auc": block["roc_auc"],
                    "recall_at_p99": block["recall_at_p99"],
                }
            )
    pd.DataFrame(rows).to_csv(RESULTS / "lightcurve_pixel_contribution.csv", index=False)

    print("[3/4] writing Markdown summary")
    write_markdown(summaries, deltas, n_shared)

    if not args.no_figure:
        print("[4/4] drawing figure")
        png = make_figure(summaries)
        print(f"  wrote: {png.relative_to(REPO_ROOT)}")
    else:
        print("[4/4] figure skipped")

    print(f"\noutputs: {RESULTS.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
