# W6 — Catalog-only specialists for error groups

**Setup.** Shared harness, canonical LightGBM, 110 features, GroupKFold(5), seeds
42/1337/2023; reproduced the reference baseline (pooled R@P0.99 seed-mean **0.5179 ±
0.0135**, ROC-AUC 0.9807, PR-AUC 0.9728). Loss at P≥0.99 is almost all false negatives:
2178 FN vs 24 FP (21 Kepler, 3 TESS). Error groups (size / planets / baseline recall at
the pooled threshold): single-candidate 8882/2799/0.302; short-period 5488/1846/0.407;
radius>4 4727/1212/0.278; low-info (no availability flags) 2781/1268/0.258; TESS
2562/1267/0.258. These overlap (low-info ≈ TESS). Surviving FPs are a Kepler issue.

**Variants** (specialist vectors strict-OOF on the fixed folds): `full_4spec` = 110 + 4
restricted specialists (fit on group rows only, predict all rows); `ablate_*` = full minus
one; `spec_mean_only` = 110 + mean of the 4; `full_4spec_weighted`/`specw_mean_only` =
specialists fit on all rows with group rows upweighted ×10;
`control_canonical_with_extra` = extra frame merged, features=110.

| variant | pooled R@P0.99 (std) | Δ | Kepler | K2 | TESS | ROC-AUC |
|---|---|---|---|---|---|---|
| baseline (control identical) | 0.5179 (0.0135) | — | 0.517 | 0.970 | 0.295 | 0.9807 |
| full_4spec | 0.4442 (0.0199) | −0.074 | 0.437 | 0.975 | 0.084 | 0.9772 |
| ablate_single | 0.4711 (0.0091) | −0.047 | 0.510 | 0.968 | 0.130 | 0.9778 |
| ablate_shortp | 0.4445 (0.0101) | −0.074 | 0.433 | 0.971 | 0.037 | 0.9773 |
| spec_mean_only | 0.4787 (0.0049) | −0.039 | 0.520 | 0.963 | 0.118 | 0.9784 |
| full_4spec_weighted | 0.4692 (0.0215) | −0.049 | 0.449 | 0.958 | 0.108 | 0.9772 |

**Verdict.** Every variant is worse than baseline by far more than the seed spread
(0.0135); none improves. ROC-AUC drops ~0.003 (material). TESS collapses hardest
(0.295→0.04–0.14), so the extra features mislead the meta-model exactly where the loss
is. The control reproduces baseline exactly, so this is not plumbing. Specialists are
highly correlated with baseline (Spearman 0.85–0.99) and individually weaker (standalone
R@P0.99 0.23–0.49): correlated noise, as expected. Best of a bad set is `spec_mean_only`,
still −0.039; **no configuration is recommended over the baseline**.

**Caveats.** Group cut-offs were chosen by inspection of the same OOF vector, but only to
define regimes, not to tune scores. The harness stacking lets a specialist OOF value on a
meta-training row depend on the meta-test fold; intrinsic to any added OOF probability,
not worked around. Not tested: specialists from raw catalog columns outside the 110, and
non-planet targets (forbidden).
