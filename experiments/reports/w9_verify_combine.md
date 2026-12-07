# W9 — Independent verification and combination of the five candidates

8 seeds; fixed GroupKFold(5); strict OOF. Selection seeds 42/1337/2023, unseen 7/314/101/2024/555. Paired per-seed gains vs the same-seed baseline; pass = paired mean > 2x SE.

## What was tried
- C1 hard-FN x5 weighting (W1); C2 class_weight {0:1,1:1.5}; C3 +5 depth features; C4 4-model mean blend; C5 W7 tuned LightGBM.
- Combinations: C3+C5; C3+C1; C1+C5; C4 with C5 replacing plain lgbm; four 3-vector means.

## Results — 8-seed per-seed mean (Δ vs baseline)

| variant | R99 (Δ) | Kepler (Δ) | K2 (Δ) | TESS (Δ) | ROC (Δ) | PR (Δ) | pass |
|---|---|---|---|---|---|---|---|
| C0_base | 0.5201 (0.0000) | 0.5213 (0.0000) | 0.9700 (0.0000) | 0.2857 (0.0000) | 0.9807 (0.0000) | 0.9727 (0.0000) | n/a |
| C1_hardfn | 0.5469 (0.0268) | 0.5152 (-0.0060) | 0.9786 (0.0086) | 0.3277 (0.0420) | 0.9807 (0.0001) | 0.9728 (0.0001) | yes |
| C2_posw | 0.5258 (0.0057) | 0.5293 (0.0080) | 0.9719 (0.0019) | 0.2885 (0.0028) | 0.9807 (0.0000) | 0.9728 (0.0001) | no |
| C3_depth | 0.5396 (0.0196) | 0.5356 (0.0143) | 0.9715 (0.0015) | 0.2612 (-0.0245) | 0.9808 (0.0001) | 0.9729 (0.0002) | no |
| C4_blend | 0.5593 (0.0392) | 0.5819 (0.0607) | 0.9808 (0.0108) | 0.2415 (-0.0442) | 0.9815 (0.0008) | 0.9739 (0.0012) | yes |
| C5_tuned | 0.5422 (0.0221) | 0.5654 (0.0442) | 0.9745 (0.0045) | 0.2452 (-0.0405) | 0.9806 (-0.0001) | 0.9721 (-0.0007) | yes |
| C3C5 | 0.5596 (0.0396) | 0.5861 (0.0649) | 0.9782 (0.0082) | 0.2461 (-0.0397) | 0.9806 (-0.0000) | 0.9721 (-0.0006) | yes |
| C3C1 | 0.5557 (0.0356) | 0.5219 (0.0006) | 0.9771 (0.0071) | 0.3262 (0.0404) | 0.9808 (0.0001) | 0.9729 (0.0002) | yes |
| C1C5 | 0.5019 (-0.0181) | 0.4900 (-0.0312) | 0.9767 (0.0067) | 0.2083 (-0.0774) | 0.9806 (-0.0001) | 0.9716 (-0.0012) | no |
| C4_blend_best | 0.5542 (0.0341) | 0.5853 (0.0640) | 0.9795 (0.0095) | 0.2591 (-0.0266) | 0.9815 (0.0008) | 0.9739 (0.0012) | yes |
| T_C3C5_C4best_C1C5 | 0.5619 (0.0418) | 0.5911 (0.0698) | 0.9791 (0.0091) | 0.2724 (-0.0133) | 0.9815 (0.0008) | 0.9737 (0.0010) | yes |

Tail-only gains show flat ranking: C1 PR +0.0001, C5 PR -0.0007/ROC -0.0001, C3C5 PR -0.0006 — pooled P>=0.99 threshold moves, not better ranking. Only C4 improves PR (+0.0012) and ROC (+0.0008).

## Combination vs its own best single component

| combination | best component | ΔR99 vs comp | t | ΔPR vs comp | beats comp? |
|---|---|---|---|---|---|
| C3C5 | C5_tuned | 0.0175 | +3.39 | +0.00004 | yes |
| C3C1 | C1_hardfn | 0.0088 | +1.06 | +0.00011 | no |
| C1C5 | C1_hardfn | -0.0450 | -3.70 | -0.00124 | no |
| C4_blend_best | C4_blend | -0.0051 | -1.81 | -0.00004 | no |
| T_C3C5_C4best_C1C5 | C3C5 | 0.0022 | +1.11 | +0.00157 | no |
| T_C3C5_C4best_C1 | C3C5 | 0.0012 | +0.38 | +0.00171 | no |
| T_C3C5_C4best_C5 | C3C5 | -0.0025 | -0.92 | +0.00142 | no |
| T_C5_C4best_C3 | C4_blend_best | -0.0100 | -3.44 | -0.00011 | no |

## Ranking and selection optimism

| rank | all 8 | selection 3 | unseen 5 |
|---|---|---|---|
| 1 | C4_blend 0.5593 | C1_hardfn 0.5616 | C4_blend 0.5597 |
| 2 | C1_hardfn 0.5469 | C4_blend 0.5585 | C1_hardfn 0.5381 |
| 3 | C5_tuned 0.5422 | C5_tuned 0.5560 | C3_depth 0.5355 |
| 4 | C3_depth 0.5396 | C3_depth 0.5466 | C5_tuned 0.5338 |
| 5 | C2_posw 0.5258 | C2_posw 0.5455 | C2_posw 0.5140 |

Selection optimism is large for config-searched variants. C2 collapses from 0.0276 (selection) to -0.0074 (unseen); C5 from 0.0381 to 0.0125. C4 (0.0384), C1 (0.0167) and C3+C1 (0.0323) hold.

## Verdict

Pass pooled beyond paired noise: C1, C4, C5 (and combinations built on them). Fail: C2 (noise, and it vanishes on unseen seeds) and C3 (t=1.98, just under). C4 is the only genuine ranking improvement and the strongest single candidate; it also beats every one of its four members on both R@P0.99 and PR-AUC (e.g. vs lgbm_leaves31: +0.031 R99, +0.0008 PR, t=4.4/21). It buys Kepler (+0.061) and K2 (+0.011) with a significant TESS loss (-0.044). C1 and C3+C1 are the opposite trade (TESS up, Kepler flat) and are the only candidates that improve TESS without losing Kepler. No candidate improves both significantly. C1+C5 is destructive; C3C5 beats C5 but regresses ranking. The 3-mean C3C5+C4_blend_best+C1C5 is the best pooled combination (+0.042) with a real PR gain (+0.0010) and only a small, non-significant TESS loss (-0.013).

**Ship:** the 4-model mean blend — strict-OOF vectors from `lgbm_factory(num_leaves=31)`, `xgboost_factory()`, `catboost_factory()`, `extratrees_factory(min_samples_leaf=1, n_estimators=1200)` on the canonical 110 features, averaged per seed. It is the best primary/secondary/guardrail result and the most stable across unseen seeds. Its TESS regression (-0.044) is the one real cost; if TESS recall is operationally required, ship the C3C5+C4_blend_best+C1C5 triple instead (similar pooled R99, TESS only -0.013). If neither trade is acceptable, the baseline stands.

## Leakage / untested

No leakage: harness checks passed, all vectors strict-OOF, C1 weights fold-local. C3+C1 and C1C5 reuse the canonical-110 inner OOF (feature/config mismatch, not a leak). Untested: external hold-out (none under the fixed protocol); mission-aware blending.
