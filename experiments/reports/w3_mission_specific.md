# W3 — Mission-specific learning

**Verdict: no challenger beats pooled. A wins.** Seeds 42/1337/2023, fixed GroupKFold(5),
harness `evaluate`; A reproduces the reference baseline (pooled R@P99 0.5257 vs 0.5253).

Variants:
- **A** canonical 110-feature LightGBM.
- **B** A + mission one-hot + mission×(period, depth, snr, duration, star_radius), 122 features.
- **C** independent per-mission LightGBM inside the same global folds, stitched.
- **D** pooled OOF score (logit) + 8 local features → per-mission calibrator (Dlog=LogReg, Dlgbm=7-leaf LGBM), fold-wise.
- **Hybrids** pooled except one mission.

R@P0.99 (mean-vector; Δ in thousandths):

| variant | pooled | Kepler | K2 | TESS |
|---|---|---|---|---|
| A | 0.5257 | 0.5211 | 0.9672 | 0.2833 |
| B | 0.5240 (−17) | 0.5178 (−33) | 0.9706 (+34) | 0.2581 (−252) |
| C | 0.5015 (−242) | 0.5117 (−94) | 0.9534 (−138) | 0.2526 (−307) |
| Dlog | 0.4756 (−501) | 0.5040 (−171) | 0.9724 (+52) | 0.1279 (−1554) |
| Dlgbm | 0.4227 (−1030) | 0.4195 (−1016) | 0.9620 (−52) | 0.0095 (−2738) |
| hyb_C_TESS | 0.5002 | 0.5211 | 0.9672 | 0.2526 |
| hyb_C_Kepler | 0.4490 | 0.5117 | 0.9672 | 0.2833 |
| hyb_Dlog_Kepler | 0.5279 (+22) | 0.5040 | 0.9672 | 0.2833 |

Pooled ROC: A .9808, B .9809, C .9806, Dlog .9797, Dlgbm .9770. Dlgbm is the only material
guardrail breach (−.0038 pooled).

**Beyond seed spread?** None. A's pooled R@P99 seed std is 0.0135. B's K2 gain (+0.0034) is
inside the K2 spread and TESS loses 0.0252 (beyond spread): net negative. C and D are worse
everywhere beyond spread (small per-mission data). `hyb_Dlog_Kepler` has the largest pooled
delta (+0.0100 per-seed mean, +0.0022 mean-vector) but it is inside A's spread, Kepler's own
recall drops (0.5211→0.5040) and pooled ROC falls — a score-scale artifact: logistic outputs
sit on a different scale than LGBM probabilities, shifting the pooled P≥0.99 threshold, not a
genuine gain.

**Best configuration:** A — canonical pooled LightGBM (`lgbm_factory()` defaults: 1500 trees,
lr 0.015, num_leaves 15, max_depth 5, subsample/colsample 0.8, balanced), 110 features,
GroupKFold(5).

**Leakage / untested:** mission columns are catalog-only; harness leak check passed. D is
standard stacking: fold-k calibrators train on other folds' OOF scores whose pooled models saw
fold k; scored rows are unseen by both, but mild feature contamination is possible (fully
nested 5×4 variant not run). Per-mission score harmonization before pooling was not tested.
No light-curve, pixel, Robovetter or agent 9/10 data touched.
