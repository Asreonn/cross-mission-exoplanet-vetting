# W1 — Hard-negative mining and hard false negatives

## Variants
- Baseline: canonical 110-feature LightGBM, GroupKFold(5) on `host_star_id`, seeds 42/1337/2023.
- Upweight hard negatives ×{2,3,5,10}; hard = top 5% of negatives, or negatives ≥ P0.99.
- Upweight hard FNs (positives ≤ P0.99, or bottom 5% of positives) ×{3,5,8,10}; one neg+FN combo.
- Weights: fold-local inner `GroupKFold(3)` OOF inside each outer training partition.

## Characterisation (seed-42 OOF)
- Hard negatives at P0.99: 24 rows (21 Kepler, 3 TESS); top-5% negatives: 320.
- Catalog separators weak: `planet_density_plausible/_log` (SMD +1.2), `depth_snr_interaction_log` (−0.7); agent columns dominate (|SMD| 2–3). Hard negatives are planet-like: shallower (0.050 vs 0.095), higher SNR (25 vs 15), smaller radius (2.1 vs 6.5), longer period (11.6 vs 4.0).
- Hard FNs at P0.99: 2180 (1146 Kep / 943 TESS / 91 K2). Separators are multiplicity: `sys_is_multi` (−1.35), `sys_log_sibling_count` (−1.22), `num_planets_in_system` (−1.09); lower SNR (11 vs 22).

## Results — R@P99 (mean-vector / per-seed mean±std), ROC
| variant | pooled | per-seed | Kepler | K2 | TESS | ROC |
|---|---|---|---|---|---|---|
| baseline | 0.5257 | 0.5179±0.0135 | 0.5211 | 0.9672 | 0.2833 | 0.9808 |
| hardneg top5% ×2 | 0.5135 | 0.5314±0.0080 | 0.5244 | 0.9706 | 0.2557 | 0.9808 |
| hardfn P99 ×5 | 0.5640 | 0.5616±0.0193 | 0.5124 | 0.9775 | 0.3489 | 0.9809 |
| hardfn P99 ×8 | 0.5682 | 0.5456±0.0082 | 0.5288 | 0.9775 | 0.3346 | 0.9808 |
| combo neg×3+fn×3 | 0.5392 | 0.5405±0.0121 | 0.5120 | 0.9862 | 0.3283 | 0.9810 |

## Verdict
- Hard-negative upweighting rejected: best per-seed gain (top5% ×2, +0.0135) equals the baseline spread, mean-vector below baseline, TESS −0.028. P99-hard negatives (×5) are worse.
- Hard-FN upweighting accepted: P99 ×5 gains +0.038 pooled / +0.044 per-seed (both > spread); TESS +0.066, K2 +0.010, Kepler −0.009 (noise), ROC flat. ×8 ties on pooled, more stable; ×5–×10 is a plateau. Bottom-5% positives do not help.
- Best: default `lgbm_factory()`, 110 features, GroupKFold(5) on `host_star_id`; weight 5× the label-1 rows whose fold-local inner-OOF score ≤ the fold-local P≥0.99 threshold; inner OOF = GroupKFold(3) within the outer training partition; seeds 42/1337/2023.

## Leakage / untested
- `runs/.../nested_cv_oof.csv` is a strict outer-OOF vector (r=0.9993 with baseline), not a valid weight source; fallback skipped.
- Untested: other models, held-out-mission transfer. Kepler stays flat.
