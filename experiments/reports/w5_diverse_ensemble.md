# W5 — Diverse tabular ensemble

3 seeds (42/1337/2023), GroupKFold(5) on `host_star_id`, canonical 110 features. Numbers are
seed-means; Δ vs the baseline re-run at the same seeds (seed-mean R@P0.99 0.5179).

Tried: `lgbm_leaves31`; `xgb_default`; `cat_default` (1200@0.03 depth 6); `et_leaf1`
(ExtraTrees 1200, leaf 1); `blend_mean`; `blend_rank_mean`; `blend_prauc_weighted`;
`blend_logreg_stack` (logistic on 4 OOF columns, fold-wise OOF); `blend2_lgbm_xgb`.

| variant | R99 all (Δ) | Kepler (Δ) | K2 (Δ) | TESS (Δ) | AUC |
|---|---|---|---|---|---|
| baseline | 0.5179 | 0.5171 | 0.9701 | 0.2947 | 0.9807 |
| lgbm_leaves31 | 0.5440 (+.026) | 0.5235 (+.006) | 0.9816 (+.012) | 0.2849 (−.010) | 0.9810 |
| xgb_default | 0.5414 (+.023) | 0.5109 (−.006) | 0.9729 (+.003) | 0.2836 (−.011) | 0.9808 |
| cat_default | 0.5198 (+.002) | 0.5415 (+.024) | 0.9770 (+.007) | 0.2510 (−.044) | 0.9806 |
| et_leaf1 | 0.5219 (+.004) | 0.5364 (+.019) | 0.9781 (+.008) | 0.2591 (−.036) | 0.9794 |
| **blend_mean** | **0.5585 (+.041)** | **0.5800 (+.063)** | 0.9799 (+.010) | 0.2570 (−.038) | 0.9815 |
| blend_rank_mean | 0.5390 (+.021) | 0.5569 (+.040) | 0.9833 (+.013) | 0.2770 (−.018) | 0.9815 |
| blend_logreg_stack | 0.5334 (+.016) | 0.5670 (+.050) | 0.9822 (+.012) | 0.2510 (−.044) | 0.9809 |
| blend2_lgbm_xgb | 0.5455 (+.028) | 0.5363 (+.019) | 0.9781 | 0.3178 (+.023) | 0.9811 |

Beats baseline beyond seed spread (paired Δ > std): xgb (+.023/.0045), blend_mean
(+.041/.0099), blend_rank_mean (+.021/.0074), stack (+.016/.0068), geo-mean (+.040/.0104);
blend2 borderline (+.028/.0238). lgbm_leaves31 not conclusive (+.026, paired std .034).
cat_default and et_leaf1 are noise. No ROC-AUC regression (≤.0013).

vs best single learner: blend_mean − lgbm_leaves31 = +.0145 (paired std .0268) → within seed
noise; the pooled edge over it is not established at 3 seeds. blend_mean
clearly beats xgb_default (+.017/.0079), rank (+.020/.0069), stack (+.025/.0035).

TESS: all 4-model blends regress it; baseline TESS std is .037, so nothing there is
significant. blend2 is the only TESS-positive variant (+.023) but weaker pooled.

Best config: unweighted mean of four strict-OOF probability vectors —
`lgbm_factory(num_leaves=31)`, `xgboost_factory()`, `catboost_factory()`,
`extratrees_factory(min_samples_leaf=1, n_estimators=1200)` — each refit per seed on the 110
canonical features, then evaluate the per-seed mean vector.

Complementarity: Spearman 0.967–0.994; FN Jaccard at P≥.99 0.77–0.90. ExtraTrees is most
complementary (≈.77) but weakest; tail errors are largely shared, so the gain is variance
reduction, not disjoint-error cancellation.

Leakage: none observed; harness leak-check passed, stack fitted fold-wise OOF. Untested:
mission-aware weighting, >3 seeds, any light-curve/pixel signal.