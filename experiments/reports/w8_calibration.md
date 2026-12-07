# W8 — Calibration and mission-specific thresholds

**Verdict: no ranking gain. Calibration/thresholding cannot beat the baseline beyond seed
spread.** Baseline = cached strict-OOF LightGBM, mean of seeds 42/1337/2023 (pooled R@P99
0.5257, seed std 0.0135).

**1. Threshold ceiling.** `recall_at_precision` already takes the best threshold per scope.
An explicit sweep and a monotone transform reproduce it exactly (max diff 0.0000). R@P99 is
not threshold-sensitive.

**1b. Monotone maps.** One *single* Platt map leaves every scope bit-identical (0.0000). A
single per-mission Platt map leaves per-mission metrics identical but reorders 2.61% of
cross-mission pairs, moving pooled R@P99 by +0.0009. Isotonic is weakly monotone (ties),
changing per-scope metrics up to 0.017: strict monotonicity is required.

**2. One global vs three per-mission thresholds, pooled P>=0.99.** Global threshold 0.9841
gives pooled R@P99 0.5257 (P=0.9902). The exact joint per-mission optimum (frontier
enumeration) gives 0.5483 at the same precision (+0.0226). Naive "each mission at its own
P>=0.99" gives only 0.5118. Global loses vs joint: Kepler +0.026 (over-selects), K2 −0.114,
TESS −0.086. Threshold effect, not ranking; the canonical protocol fixes the pooled
threshold.

**3. OOF calibration (fold-wise, Platt/isotonic, global/per-mission).** Pooled R@P99:

| variant | ALL | Kepler | K2 | TESS | Δ ALL | ROC Δ |
|---|---|---|---|---|---|---|
| baseline | 0.5257 | 0.5211 | 0.9672 | 0.2833 | — | — |
| Platt global | 0.5316 | 0.5062 | 0.9672 | 0.2762 | +0.0059 | −0.0001 |
| isotonic global | 0.4793 | 0.4446 | 0.9655 | 0.2755 | −0.0464 | −0.0009 |
| Platt per-mission | 0.5226 | 0.5219 | 0.9655 | 0.2447 | −0.0031 | −0.0003 |
| isotonic per-mission | 0.4497 | 0.5069 | 0.9620 | 0.1152 | −0.0607 | −0.0013 |

Platt-global's +0.0059 is inside the pooled seed std and costs Kepler/TESS recall (per-seed
+0.0039/+0.0009/+0.0046). Isotonic is harmful. **Nothing beats baseline beyond seed spread.**

**4. Calibration quality (mean vector).** Baseline ECE/Brier: ALL 0.0158/0.0522, Kepler
0.0146/0.0411, K2 0.0139/0.0137, TESS 0.0266/0.0974. Platt-global ECE ALL 0.0056, Platt
per-mission 0.0037, isotonic similar; Brier ~0.052 either way. Baseline is already well
calibrated: calibrators buy ECE, not recall.

**Best configuration:** none. Keep the uncalibrated canonical model; for probabilities use
single-map per-mission Platt (per-mission metrics unchanged, pooled +0.0009).

**Leakage / untested:** none observed. Calibrators train on OOF scores whose base models saw
the eval fold in other folds (standard stacking caveat; fully nested variant not run). No
light-curve, pixel, Robovetter or agent 9/10 data touched.
