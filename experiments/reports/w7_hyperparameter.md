# W7 — Hyper-parameter search targeting R@P0.99

Optuna TPE (seed 42) over the LightGBM meta space: 40 trials × 2 seeds (42/1337), then
top-3 × 3 seeds (42/1337/2023). Objective `r99 + 0.25·pr − 10·max(0, 0.9807−0.002−auc)`.
Metrics are harness mean-vector; pooled acceptance uses per-seed mean.

| variant | pooled R99 | Δ | Kepler | K2 | TESS | ROC-AUC | Δ |
|---|---|---|---|---|---|---|---|
| baseline | 0.5257 | — | 0.5211 | 0.9672 | 0.2833 | 0.9808 | — |
| top1 | 0.5453 | +0.0196 | 0.5878 | 0.9689 | 0.2384 | 0.9807 | −0.0001 |
| top2 | 0.5468 | +0.0211 | 0.5892 | 0.9775 | 0.2636 | 0.9807 | −0.0001 |
| top3 | 0.5481 | +0.0224 | 0.5149 | 0.9706 | 0.3197 | 0.9800 | −0.0008 |

Pooled R@P99 per-seed mean / std: baseline 0.5179 / 0.0135; top1 0.5486 / 0.0130;
top2 0.5469 / 0.0187; top3 0.5310 / 0.0168.

**Beyond seed spread.** top1 (+0.0307) and top2 (+0.0290) beat the baseline mean beyond
spread; all three top1 seeds (0.5436/0.5390/0.5634) exceed every
baseline seed (max 0.5261). top3 (+0.0131) is **within** the 0.0135 spread — noise. Guardrail
holds: top1/top2 ROC-AUC unchanged, top3 −0.0008. PR-AUC is flat-to-down (top1 −0.0006), so
the pooled win is a high-precision-tail/Kepler effect, not broad ranking: Kepler +0.067,
TESS −0.045. K2 never regresses.

Top-15 trials (score | r99 | pr | auc):

```
21 .7843 .5413 .9721 .9806 | 18 .7822 .5392 .9721 .9806 | 30 .7805 .5377 .9714 .9799
28 .7794 .5365 .9717 .9802 | 22 .7782 .5352 .9721 .9806 | 12 .7778 .5347 .9722 .9807
38 .7767 .5339 .9712 .9799 | 31 .7766 .5338 .9714 .9799 | 14 .7756 .5327 .9717 .9804
32 .7754 .5326 .9714 .9799 | 10 .7728 .5298 .9720 .9806 | 26 .7728 .5297 .9723 .9805
29 .7726 .5296 .9718 .9803 | 36 .7696 .5264 .9730 .9809 |  5 .7696 .5266 .9721 .9804
```

40 trials: score max/median/min 0.7843/0.7600/0.6052; incumbent ranked mid-pack (0.7570);
16/40 beat the baseline. Winners cluster: deep regularised trees, `class_weight=None`,
`reg_lambda=10`, `min_child_samples=40`, `colsample=0.6`.

**Best (reproduce):** `Harness()`; `lgbm_factory(num_leaves=63, max_depth=-1,
learning_rate=0.021278, n_estimators=1500, min_child_samples=40, subsample=0.7,
colsample_bytree=0.6, reg_alpha=0.5, reg_lambda=10, class_weight=None)`, seeds
(42,1337,2023).

**Caveats.** No leakage surface added. Selection bias is real: the
config was chosen on the same fixed folds later reported, and no independent holdout exists
under the fixed protocol, so the pooled gain is optimistic. The TESS drop is a
pooled-threshold tradeoff. No light-curve, pixel, Robovetter or
agent-9/10 data used.