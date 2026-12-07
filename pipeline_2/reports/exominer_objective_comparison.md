# ExoMiner-Style Objective Comparison

Reference target: the ExoMiner paper reports recall `0.936` at fixed precision `0.99` on its test set.

This project was re-optimized with `selection_objective=exominer_precision_guard`, `precision_floor=0.99`, and `recall_floor=0.969`.

## Agent 10 Decision

Agent 10 is kept active. It is weak as a standalone classifier, but it improves the ExoMiner-style precision-guard comparison and the ROC-AUC of the meta model.

| setup | selected model | precision | recall | f1 | roc_auc | fp | fn |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Agent10 active | mean_tree_meta | 0.990230 | 0.816638 | 0.895095 | 0.993532 | 37 | 842 |
| Agent10 excluded | mean_tree_meta | 0.990080 | 0.804225 | 0.887527 | 0.993275 | 37 | 899 |

## Practical Hunting Threshold

The ExoMiner-style precision guard is useful for strict validation, but it misses too many planets in this dataset. For discovery-oriented screening, the F2 threshold is better:

| setup | model | precision | recall | f1 | roc_auc | fp | fn |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Agent10 active, F2 threshold | mean_tree_meta | 0.907723 | 0.985409 | 0.944972 | 0.993532 | 460 | 67 |
| Agent10 excluded, F2 threshold | mean_tree_meta | 0.909823 | 0.984321 | 0.945607 | 0.993275 | 448 | 72 |

## Conclusion

The current catalog-feature + diagnostic-agent system does not reach ExoMiner's `0.936` recall at `0.99` precision. Agent10 does not close that gap, but it helps slightly, so it should remain as a weak spatial-contamination evidence branch rather than being removed.

The realistic next improvement is not another threshold tweak. The missing capability is stronger transit-level information: higher-fidelity light-curve tensors, odd/even/secondary morphology branches, and centroid/difference-image features with stronger signal than FITS header-derived proxies.
