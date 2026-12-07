# Superseded results

Result files from earlier protocols. Nothing in the pipeline reads them and the paper does not
use them. Moved here on 2026-09-16.

| File | Why superseded | Replaced by |
|---|---|---|
| `case_23_domain_adaptation/leave_one_mission_results.csv` | Leave-one-mission-out with agents A1–A8 fitted on all three missions, so the held-out mission was seen by the agent layer (Kepler 0.9719 / K2 0.9949 / TESS 0.8998, ExtraTrees meta). | `case_studies/case_23_domain_adaptation/results/clean_lomo_results.csv`, which refits the agents per split (Kepler 0.9027 / K2 0.9459 / TESS 0.7373) and keeps the shared-agent arm as a control. |
| `paper_materials/domain_adaptation_lomo.csv` | Older LOMO snapshot from the first paper-materials toolchain (Kepler 0.9645 / K2 0.9896 / TESS 0.9152). Never used. | Same as above. |
