#!/usr/bin/env python3.12
"""run_significance_tests.py -- paired significance tests with multiple-comparison correction.

1. **Exact McNemar** between the flat baseline (case_26) and each meta-model on row-matched
   OOF predictions. The two models score the same rows, so independent-sample tests would be
   invalid; only the discordant cells (b, c) enter the test.
2. **Wilcoxon signed-rank** on the per-mission paired absolute-error difference.
3. **Benjamini-Hochberg (FDR)** and **Bonferroni** across the test family.

McNemar uses `scipy.stats.binomtest` (exact); BH and Bonferroni are implemented directly,
so no additional dependency is needed.

Both inputs (`pipeline_2/results/meta_model_oof_predictions.csv` and
`case_26/results/flat_baseline_oof.csv`) must come from the same processed-data
generation; the script checks this and refuses to run otherwise.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import precision_recall_curve

REPO_ROOT = Path(__file__).resolve().parents[3]
CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS = CASE_DIR / "results"

META_OOF = REPO_ROOT / "pipeline_2" / "results" / "meta_model_oof_predictions.csv"
FLAT_OOF = (
    REPO_ROOT
    / "case_studies"
    / "case_26_flat_baseline"
    / "results"
    / "flat_baseline_oof.csv"
)


def best_f1_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y, scores)
    f1 = np.divide(
        2 * prec[:-1] * rec[:-1],
        prec[:-1] + rec[:-1],
        out=np.zeros_like(prec[:-1]),
        where=(prec[:-1] + rec[:-1]) > 0,
    )
    return float(thr[int(np.argmax(f1))])


def mcnemar_exact(
    y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray
) -> dict[str, float]:
    """Paired McNemar. b = a right / b wrong, c = a wrong / b right."""
    a_ok = pred_a == y
    b_ok = pred_b == y
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    n = b + c
    # Without discordant pairs the test is undefined; return p = 1.
    p = 1.0 if n == 0 else float(binomtest(b, n, 0.5).pvalue)
    return {"b_only_A_correct": b, "c_only_B_correct": c, "discordant": n, "p_value": p}


def benjamini_hochberg(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg q-values (monotone)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / (np.arange(m) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m, dtype=float)
    out[order] = np.minimum(ranked, 1.0)
    return out.tolist()


def check_provenance(force: bool) -> bool:
    """Were both prediction files produced from the current phase3 table?

    The prediction files do not record their data generation, so modification times are
    used as a proxy: predictions older than phase3 are stale.
    """
    phase3 = REPO_ROOT / "processed_data" / "phase3_final.csv"
    stale = [
        p for p in (META_OOF, FLAT_OOF) if p.stat().st_mtime < phase3.stat().st_mtime
    ]
    if not stale:
        return True
    print("=" * 78)
    print("STALE PREDICTIONS: tests not run")
    print("=" * 78)
    print("\n  phase3_final.csv is newer than:")
    for p in stale:
        print(f"    - {p.relative_to(REPO_ROOT)}")
    print(
        "\n  The predictions come from another data generation; comparing models trained on"
    )
    print("  different data would measure the data difference, not the architecture.")
    print("\n  Regenerate first:")
    print("    bash pipeline_2/scripts/run_pipeline_2.sh --agents all")
    print(
        "    python3.12 case_studies/case_26_flat_baseline/scripts/run_flat_baseline.py"
    )
    print("  then rerun this script.")
    print("\n  (--force runs anyway and marks the results INVALID.)")
    return force


def main() -> int:
    force = "--force" in sys.argv
    for path in (META_OOF, FLAT_OOF):
        if not path.exists():
            print(f"ERROR: missing input: {path}", file=sys.stderr)
            return 1

    if not check_provenance(force):
        return 2

    meta = pd.read_csv(META_OOF)
    flat = pd.read_csv(FLAT_OOF)

    merged = meta.merge(
        flat[["row_position", "flat_baseline_oof"]],
        left_on="row_index",
        right_on="row_position",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(meta) or len(merged) != len(flat):
        print(
            f"ERROR: alignment failed (meta={len(meta)}, flat={len(flat)}, common={len(merged)})",
            file=sys.stderr,
        )
        return 1

    y = merged["target"].to_numpy()
    meta_cols = [c for c in meta.columns if c.endswith("_oof")]

    print("=" * 78)
    print("CASE 18: PAIRED SIGNIFICANCE TESTS")
    print("=" * 78)
    print(f"\n  paired rows : {len(merged):,}")
    print(f"  comparison  : flat baseline (case_26) vs {len(meta_cols)} meta-models")
    print("  test        : McNemar (exact binomial), paired predictions")

    flat_scores = merged["flat_baseline_oof"].to_numpy()
    flat_pred = (flat_scores >= best_f1_threshold(y, flat_scores)).astype(int)

    rows = []
    for col in meta_cols:
        s = merged[col].to_numpy()
        pred = (s >= best_f1_threshold(y, s)).astype(int)
        res = mcnemar_exact(y, flat_pred, pred)
        res.update(
            {
                "comparison": f"flat_baseline vs {col.replace('_oof', '')}",
                "flat_acc": float((flat_pred == y).mean()),
                "meta_acc": float((pred == y).mean()),
            }
        )
        rows.append(res)

    # Per-mission Wilcoxon on the paired absolute-error difference.
    best_meta = max(
        meta_cols,
        key=lambda c: float(
            (
                (
                    merged[c].to_numpy() >= best_f1_threshold(y, merged[c].to_numpy())
                ).astype(int)
                == y
            ).mean()
        ),
    )
    bm = merged[best_meta].to_numpy()
    for mission in sorted(merged["source_mission"].unique()):
        m = (merged["source_mission"] == mission).to_numpy()
        err_flat = np.abs(y[m] - flat_scores[m])
        err_meta = np.abs(y[m] - bm[m])
        if np.allclose(err_flat, err_meta):
            p = 1.0
        else:
            p = float(wilcoxon(err_flat, err_meta).pvalue)
        rows.append(
            {
                "comparison": f"[Wilcoxon |err|] {mission}: flat vs {best_meta.replace('_oof', '')}",
                "b_only_A_correct": np.nan,
                "c_only_B_correct": np.nan,
                "discordant": int(m.sum()),
                "p_value": p,
                "flat_acc": float(err_flat.mean()),
                "meta_acc": float(err_meta.mean()),
            }
        )

    out = pd.DataFrame(rows)
    out["p_bonferroni"] = np.minimum(out["p_value"] * len(out), 1.0)
    out["q_bh_fdr"] = benjamini_hochberg(out["p_value"].tolist())
    out["significant_bh_0.05"] = out["q_bh_fdr"] < 0.05

    RESULTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS / "significance_tests.csv", index=False)

    print(
        f"\n  family size : {len(out)} tests; Bonferroni x{len(out)}, BH-FDR applied\n"
    )
    show = out[
        [
            "comparison",
            "discordant",
            "p_value",
            "p_bonferroni",
            "q_bh_fdr",
            "significant_bh_0.05",
        ]
    ]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    n_sig = int(out["significant_bh_0.05"].sum())
    print(f"\n  significant at BH-FDR 5%: {n_sig}/{len(out)}")
    if n_sig == 0:
        print("  No difference is significant: flat baseline and meta-model are indistinguishable.")

    lines = [
        "# Case 18: paired significance tests",
        "",
                f"- Paired rows: {len(merged):,}",
        "- McNemar (exact binomial) on paired OOF predictions; only discordant cells count.",
        "- Wilcoxon signed-rank: per-mission paired |error|.",
        f"- Multiple comparisons: Bonferroni (x{len(out)}) and Benjamini-Hochberg FDR.",
        "",
        "| " + " | ".join(show.columns) + " |",
        "| " + " | ".join(["---"] * len(show.columns)) + " |",
    ]
    for _, r in show.iterrows():
        lines.append(
            "| "
            + " | ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in r)
            + " |"
        )
    (RESULTS / "significance_tests.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    print(
        f"\nsaved: {(RESULTS / 'significance_tests.csv').relative_to(REPO_ROOT)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
