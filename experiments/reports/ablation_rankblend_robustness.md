# Rank-blend robustness ablations

## full_110 (n_features=110)
ROC=0.9816  AP=0.9741  R98=0.6786  R99=0.5560  TP/FP=2553/25

## no_agent_94 (n_features=94)
ROC=0.9812  AP=0.9734  R98=0.6609  R99=0.5274  TP/FP=2422/24

## no_masks (n_features=100)
ROC=0.9811  AP=0.9732  R98=0.6712  R99=0.4998  TP/FP=2295/23

## common_feats (n_features=37)
ROC=0.9771  AP=0.9677  R98=0.6126  R99=0.4109  TP/FP=1887/19

## Paired Δ vs full_110 (ALL, 8-seed)
### no_agent_94
- roc_auc: -0.0003  2SE=0.0000  t=-17.45  pass=False
- pr_auc: -0.0007  2SE=0.0001  t=-17.14  pass=False
- recall_at_p980: -0.0165  2SE=0.0063  t=-5.22  pass=False
- recall_at_p990: -0.0380  2SE=0.0134  t=-5.68  pass=False

### no_masks
- roc_auc: -0.0005  2SE=0.0001  t=-19.42  pass=False
- pr_auc: -0.0009  2SE=0.0001  t=-20.09  pass=False
- recall_at_p980: -0.0116  2SE=0.0054  t=-4.27  pass=False
- recall_at_p990: -0.0522  2SE=0.0088  t=-11.90  pass=False

### common_feats
- roc_auc: -0.0045  2SE=0.0001  t=-172.55  pass=False
- pr_auc: -0.0064  2SE=0.0001  t=-103.46  pass=False
- recall_at_p980: -0.0640  2SE=0.0028  t=-45.57  pass=False
- recall_at_p990: -0.1421  2SE=0.0102  t=-27.85  pass=False
