# Where each table, figure and number of the paper comes from

The manuscript reports one evaluation: the **physical-host nested evaluation**
`runs/2026-12-07_catalog_v4_physical_host` (`REPORTED_RUN` in `scripts/run_registry.py`).

- Sample: the 10,966 labelled transit candidates of `processed_data/phase2_enriched.csv`; the
  10 K2 planets whose discovery method is not transit (`discovery_method` in
  `processed_data/phase1_all_candidates.csv`) are excluded.
- Outer validation: `GroupKFold(5)` on `physical_host_group_id` (9,537 reconciled host groups;
  test folds of 2,194 / 2,193 / 2,193 / 2,193 / 2,193 rows, positive rates 0.411–0.424,
  zero physical hosts shared with the training partition).
- Host context: `num_planets_in_system` and the `sys_*` sibling features are computed over all
  transit candidates of the catalog (`phase1_all_candidates.csv`, adjudicated or not), so they
  do not depend on any disposition.
- Agents: the eight configured fixed-weight ensembles (Table 4) are rebuilt inside every outer
  training partition — inner `GroupKFold(5)` OOF on outer-train hosts supplies the
  meta-training features; each agent is then refit on all outer-train hosts and scores the
  outer-test fold once.
- Branch B hard-FN weights: inner `GroupKFold(3)` on outer-train physical hosts, with an inner
  LightGBM on the non-agent columns (the agent columns are themselves out-of-fold scores).
- Rank blend: each branch score is converted to a percentile against the inner
  `GroupKFold(3)` out-of-fold scores of the outer-train partition, then the two percentiles are
  averaged. No outer-test score enters the transform, so a single new candidate can be scored.
- Eight seeds {7, 42, 101, 314, 555, 1337, 2023, 2024}; selection seeds {42, 1337, 2023}.
- Host-blocked bootstrap: 400 resamples of whole physical host groups.
- Every ablation, every development-search family, the leakage sensitivity analysis, the
  leave-one-agent ablation and the shuffled-label control use the same outer folds and the
  same nested agent features.

`manuscript/numbers.json` (written by `manuscript/build_numbers.py`) collects every number of
Sections 4.1–4.4 from that run. `scripts/build_manuscript_tables.py` copies Tables 1, 2, 7–10
from it into `results/tables/`; `manuscript/generate_figures.py` draws Figures 1–11 from it.
`tests/test_reported_evaluation.py` recomputes the numbers from the stored score vectors and
checks the fold and agent-fit integrity; `tests/test_manuscript_tables.py` checks the tables
at the printed rounding.

| Paper item | Source file | Written by |
|---|---|---|
| Table 1, sample counts | `manuscript/numbers.json` (`sample`); per-mission host IDs counted from the run's `meta_model_oof_predictions.csv` | `manuscript/build_numbers.py`, `data_prep/build_dataset.py` |
| 9,537 physical host groups, 198 merged components (493 rows in merged groups before the 10 non-transit K2 planets are excluded; 489 in the evaluated sample); TIC 155 and 3″ 259 edges, Gaia 0 edges | `experiments/reports/physical_host_groups_summary.json`, `processed_data/physical_host_groups.csv` | `experiments/build_physical_host_groups.py` |
| §3.1 medians (period 8.07 / 5.82 / 3.65 d; radius TESS 9.53, Kepler 2.62 R⊕) | `processed_data/phase2_enriched.csv` (the table the models read), evaluated transit candidates | `data_prep/build_dataset.py` |
| Table 2, feature layers | `manuscript/numbers.json` (`features`) | `manuscript/build_numbers.py` |
| Tables 3–6 | method description | `pipeline_2/scripts/config.py`, `experiments/physical_host_full.py`, `experiments/harness/harness.py` |
| Table 7, rank blend and host-blocked CIs | `runs/2026-12-07_catalog_v4_physical_host/results/summary.json` → `numbers.json` (`mean_vector.rank_blend_v3`) | `experiments/physical_host_full.py --stage fit/report` |
| Baseline comparison (TP/FP at P ≥ 0.99), paired tests, seed ranges | same (`mean_vector.baseline_v2`, `paired_v3_vs_v2`, `seed_summary`, `selection_optimism_r99`) | same |
| Host-blocked CIs of the blend-minus-baseline and blend-minus-Branch-A differences | same (`rank_blend_host_blocked_delta_ci`, `rank_blend_host_blocked_delta_ci_vs_branch_a`) | same |
| Kepler+TESS results (K2 excluded) | same (`kepler_tess`) | same |
| K2 column availability by label | `runs/…/results/availability_by_label.csv` | `experiments/physical_host_full.py --stage report` |
| Table 8, standalone agent ROC-AUC | `numbers.json` (`agents_outer_oof_auc`): outer-test probabilities of the nested agents, eight-seed mean | same |
| Table 9, leakage sensitivity | `runs/…/results/leakage_audit.csv` → `numbers.json` (`flag_ablation`) | `experiments/leakage_audit_physical.py` |
| Table 10, ablation | `numbers.json` (`w9_variants`, `paired_v3_vs_v2`) | `experiments/physical_host_full.py --stage fit/report` |
| Agent-layer, availability-mask and common-coverage ablations (§4.4) | `numbers.json` (`feature_set_ablations`) | same |
| Availability-information and agent-layer controls (§4.4): masks removed with median-imputed missing values, with and without agents; agent columns permuted across candidates; agents alone | `runs/…/results/controls_summary.json` → `numbers.json` (`controls`) | `experiments/physical_host_full.py --stage controls/controls-report` (driver `experiments/run_controls.sh`) |
| Leave-one-agent (§4.4, seed 42) | `numbers.json` (`leave_one_agent`) | `experiments/physical_host_full.py --stage loo` |
| Mean inter-agent Spearman ρ | `numbers.json` (`agent_spearman_mean_offdiag`) | `experiments/physical_host_full.py --stage report` |
| Shuffled-label control | `numbers.json` (`protocol.shuffled_label_roc_auc`) | `experiments/physical_host_full.py --stage shuffle` |
| Development-search families (§3.6, §4.4: hard negatives, class weights, focal, mission models, specialists, calibration) | `runs/…/results/search_summary.json` → `numbers.json` (`development_families`) | `experiments/physical_host_full.py --stage search` |
| Table 11, this study | same values as Table 7 | same |
| Figures 1–11 | `manuscript/figures/` | `manuscript/generate_figures.py` (reads `numbers.json`; Figure 6 reads `runs/…/results/meta_model_oof_predictions.csv`) |

Reproduce everything (resumable; each stage, seed and outer fold is cached):

```bash
JOBS=8 VETTING_THREADS=3 bash experiments/run_physical_host_full.sh
JOBS=8 VETTING_THREADS=3 bash experiments/run_controls.sh
python manuscript/build_numbers.py
python -m pytest -q tests
```

## Development history

The recipe (Branch A, Branch B, percentile-rank blend) was selected during model development
(W1–W9, `experiments/w*.py`, reports in `experiments/reports/`) on `GroupKFold(5)` over
mission-native `host_star_id`, using agent OOF columns generated once on the full sample
(`runs/2026-09-17_catalog_v2`). Those development evaluations are kept as records:

| Run / file | What it is |
|---|---|
| `runs/2026-09-18_catalog_v3_rankblend`, `experiments/w9_cache/oof.npz`, `experiments/reports/mission_id_numbers.json` (`experiments/verify_mission_id_metrics.py`) | Development-stage rank blend on mission-native host-ID folds with full-sample agent columns |
| `runs/2026-09-19_catalog_v3_nested` | One-seed nested check on mission-native host-ID folds; highest-weight learner per agent |
| `runs/2026-09-19_catalog_v3_physical_host` | Physical-host nested check with the highest-weight learner per agent |
| `runs/2026-12-07_catalog_v3_physical_host_full` | The physical-host nested evaluation before three corrections: blend percentiles were taken within each outer-test fold, hard false negatives were flagged by an inner model that read the agent columns, and sibling counts used labelled rows only. It also kept the 10 non-transit K2 planets. Pooled R@P0.99 0.5523 (2,536 / 25) |
| `runs/2026-09-17_catalog_v2/results/agent_mission_summary.csv`, `label_adjacent_flag_ablation.csv` | Agent AUCs and flag sensitivity on mission-native host-ID folds |

None of these supplies a number of the manuscript.

## Additional checks

- The single-seed TESS temporal check in `case_studies/case_31_temporal_validation/` yielded
  ROC-AUC 0.9053 on 98 later-adjudicated candidates. Excluding one candidate on a labeled
  training TIC gives 0.9082 on 97 candidates. Follow-up selection limits generalization, and
  cross-mission physical-host overlap was untested for this subset.

## Historical absolute paths in archived result files

Some case-study and development result files (for example
`case_08_transit_diagnostic_agent/results/*.json`, `case_12_final_threshold_selection/results/*.json`,
`pipeline_2/reports/*.json`) recorded the absolute path at which the analysis ran. That
machine-specific prefix has been replaced by `<project>`; the remainder of each path and every
value in those files are unchanged. They are execution records, not live pointers.
