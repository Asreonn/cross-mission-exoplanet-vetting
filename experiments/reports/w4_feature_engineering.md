# W4 — Catalog feature engineering and pruning

Shared harness (`lgbm_factory`, GroupKFold(5) on `host_star_id`). Selection seeds
42/1337/2023; finalists re-run on held-out 7/101/2024 (6 seeds).

## Variants
- `batch_period` (5): period-error ratios/interactions — flat.
- `batch_depth` (5): signed depth–(Rp/R*)² residuals, `snr/depth`, depth×duration — **helped**.
- `batch_duration` (3): geometric a/R* from P,ρ + signed density–duration residual — hurt.
- `batch_snr` (6): snr/npl, snr/√dur, snr×Rp/R* — hurt.
- `batch_stellar` (6): logg vs mass/radius, density vs mass/radius, colour–temp — neutral.
- `batch_geometry` (5): a/R* from mass/density, chord fraction — flat.
- `batch_missing` (8): missing counts, availability masks, host missingness — flat.
- all 38 candidates (148 features) — overfits; TESS R@P0.99 → 0.19.
- prune the 115-feature set by strict-OOF permutation importance (ROC-AUC), dropping the bottom 10/20/40.

## Results — R@P0.99 (6-seed mean) and pooled ROC/PR
| variant | feats | pooled | Kepler | K2 | TESS | ROC | PR |
|---|---|---|---|---|---|---|---|
| baseline | 110 | 0.5161 | 0.5179 | 0.9698 | 0.2836 | 0.9807 | 0.9727 |
| +depth batch | 115 | 0.5450 (+.029) | 0.5328 (+.015) | 0.9706 (+.001) | 0.2602 (−.023) | 0.9808 | 0.9729 |
| prune bottom 40 | 75 | 0.5431 (+.027) | 0.5345 (+.017) | 0.9675 (−.002) | 0.2651 (−.019) | 0.9810 | 0.9732 |
| depth positive-perm | 114 | 0.5349 (+.019) | 0.5321 (+.014) | 0.9735 (+.004) | 0.2719 (−.012) | 0.9808 | 0.9730 |

Seed spread (std): ~0.012 pooled, 0.006 Kepler, 0.007 K2, 0.026 TESS.

## Verdict
- **`batch_depth` beats baseline beyond spread**: pooled +0.029 vs combined spread 0.019;
  Kepler +0.015 vs 0.013 (narrow). K2/TESS/ROC/PR changes are within spread — no regression.
- **`prune_bottom_40` (75 features) also beats baseline** (pooled +0.027, spread 0.013), with
  the lowest variance. Caveat: its dropped set was chosen by
  OOF permutation importance, so it carries selection optimism.
- `depth_features_positive_perm` (+0.019 vs spread 0.021) and every single-feature ablation are
  **within noise**. No single column drives the gain (`depth×duration` was strongest: +0.017).

## Best configuration
Canonical 110 + 5 depth features: `w4_d_depth_rprs_signed`, `w4_d_radius_rprs_signed`,
`w4_d_snr_over_depth`, `w4_d_depth_times_dur`, `w4_d_depth_over_rprs`
(`experiments/w4_features.py::build_extra`).
Reproduce: `Harness(extra_frame=build_extra(meta), features=base + THEMES["depth"])`, `lgbm_factory()`.

## Leakage / untested
No leakage seen: `assert_features_allowed` passed; candidates use catalog columns only, −1
sentinels masked. Permutation importance is dominated by agent-probability columns; new depth
features have high gain but small single-feature ROC drop. Not tested: SHAP (not installed);
larger interaction grids; no external hold-out mission.
