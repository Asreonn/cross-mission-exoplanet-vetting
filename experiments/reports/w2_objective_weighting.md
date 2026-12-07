# W2 — Objective and class/sample weighting for high-precision recall

Setup: catalog-only 110 features, fixed `GroupKFold(5)`, canonical LightGBM config, 3 seeds
(42/1337/2023). Comparisons are against the 3-seed
baseline (pooled per-seed R@P0.99 0.5179±0.0135, mean-vector 0.5257).

## Tried
- `class_weight`: balanced (incumbent), None, `{0:1,1:w}` for w=0.5,0.75,1.5,2,3.
- `is_unbalance=True` with `class_weight=None`.
- Focal sample weights `(1-p_oof)^γ` pos / `p_oof^γ` neg, `p_oof` from canonical
  `nested_cv_oof.csv`, γ=0.5,1,2, mean-normalised, `class_weight=None`.
- `min_child_samples{5,10,20,40}×reg_lambda{0.1,1,10}` crossed with w=1.5; seed-42
  screen, top-3 confirmed at 3 seeds.

## R@P0.99 (mean±std over seeds; PR/ROC pooled)

| variant | pooled | Δ | Kepler | K2 | TESS | PR | ROC |
|---|---|---|---|---|---|---|---|
| baseline | 0.5179±0.014 | — | 0.5171 | 0.9701 | 0.2947 | 0.9728 | 0.9807 |
| w1.5 | 0.5455±0.021 | +0.0276 | 0.5398 | 0.9735 | 0.3023 | 0.9730 | 0.9808 |
| w2 | 0.5346±0.010 | +0.0167 | 0.5193 | 0.9799 | 0.2839 | 0.9729 | 0.9807 |
| is_unbalance | 0.5349±0.016 | +0.0170 | 0.5227 | 0.9752 | 0.3094 | 0.9729 | 0.9807 |
| w0.75 | 0.5168±0.020 | −0.0012 | 0.5319 | 0.9752 | 0.2263 | 0.9726 | 0.9807 |
| w0.5 | 0.5131±0.023 | −0.0049 | 0.5076 | 0.9735 | 0.2357 | 0.9725 | 0.9806 |
| None | 0.5293±0.011 | +0.0113 | 0.5273 | 0.9695 | 0.2510 | 0.9727 | 0.9807 |

Focal γ0.5/1/2 pooled R@P0.99 = 0.448 / 0.089 / 0.000. Grid best (mc5/λ0.1) 0.5349,
mc10/λ10 0.5322, mc20/λ1 0.5248.

## Verdicts
- Down-weighting positives does not help: pooled and TESS regress (TESS −0.044/−0.068). The
  hypothesis is rejected.
- Beyond spread: `w2` on K2 (+0.0098 vs 0.0026 spread). Pooled `w1.5` (+0.0276, ≈2× the
  0.0135 baseline spread; t≈1.9) is suggestive, not conclusive. `is_unbalance` borderline;
  `w3`/`None` within spread.
- TESS: no variant establishes a gain (baseline TESS spread 0.0367).
- PR-AUC flat everywhere (±0.0006): gains are tail-only, not ranking. ROC-AUC never moves
  >0.0004 (guardrail met).
- Focal is strongly harmful; the grid does not beat plain `w1.5`.

Best: canonical config + `class_weight={0:1.0,1:1.5}`, seeds 42/1337/2023. Pooled per-seed
0.5455; mean-vector 0.5405 (baseline 0.5257); PR 0.9731, ROC 0.9809.

Leakage: focal weights use `nested_cv_oof.csv`; strict-OOF for its own folds, but as a
training weight they carry a second-order dependency on the current outer test fold. Nothing
else; features unchanged. Untested: `xentropy`, CatBoost/XGBoost weighting, >3 seeds, finer
grid, per-mission weights.