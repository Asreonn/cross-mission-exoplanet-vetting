# Cross-mission exoplanet candidate vetting from catalog data

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24959044.svg)](https://doi.org/10.5281/zenodo.24959044)

Code, data snapshots and results for the manuscript

> Yılmaz, A. G., Kumral, C. D., Aksoy, B., Ersoy, M. *A Cross-Mission Assessment of Catalog-Level
> Exoplanet Candidate Vetting Across Kepler, K2 and TESS.* Manuscript.

The model scores Kepler, K2 and TESS transit candidates as planet or false positive using only the
tabular columns of the NASA Exoplanet Archive tables. No light curves, pixels, centroids or
Robovetter/disposition products are used. Eight domain agents produce out-of-fold scores that are
stacked into a 110-column matrix. Two branches are trained on that matrix: a four-model mean, and
LightGBM with five depth features and up-weighted hard false negatives. The two branches are combined
by an equal-weight percentile-rank blend. All metrics are on the 10,966 labelled transit candidates
(the 10 K2 planets discovered by other methods are excluded).

## Layout

| Path | Content |
|---|---|
| `raw_data/` | The three archive tables as downloaded (`kepler.csv`, `k2pandc.csv`, `tess.csv`) |
| `data_prep/` | Merge, harmonise and clean the three tables (`build_dataset.py` is the entry point) |
| `processed_data/` | Merged tables and `physical_host_groups.csv`. The models read `phase2_enriched.csv`; `phase1_all_candidates.csv` is the full candidate catalog (adjudicated or not) from which the per-host sibling counts are taken; `phase3_final.csv` is a table-level imputed copy kept for the lineage check. |
| `pipeline_2/` | Domain agents, meta dataset, meta model; agent OOF predictions and summaries |
| `experiments/` | The reported evaluation (`physical_host_full.py`, `leakage_audit_physical.py`, driver `run_physical_host_full.sh`), physical host grouping, and the W1–W9 development search |
| `manuscript/` | `numbers.json` (every number of Section 4), `build_numbers.py` that writes it, `generate_figures.py` for Figures 1–11 |
| `results/tables/` | Tables 1, 2, 7, 8, 9 and 10 of the paper as CSV, written by `scripts/build_manuscript_tables.py` |
| `runs/` | Full model runs, one folder per run; see `runs/README.md` |
| `case_studies/` | Additional analyses (ablations, calibration, thresholds, explainability, temporal validation, ...); see `case_studies/README.md` |
| `scripts/` | Summary builders, table builder, number and manifest checks, run registry |
| `tests/` | Data schema, leakage and result checks |
| `archive/` | Earlier work kept for the record: the October 2025 prototype, the first agent models, superseded tables |
| `docs/provenance.md` | Which file and script each table and figure of the paper comes from |

The catalog-only evaluation uses the tracked tables and score vectors. Trained model files
(`*.pkl`) and light-curve FITS inputs from earlier experiments are excluded.

## Evaluation

All reported results come from one evaluation,
[`runs/2026-12-07_catalog_v4_physical_host`](runs/2026-12-07_catalog_v4_physical_host/results/REPORT.md):

- `GroupKFold(5)` on 9,537 reconciled physical host groups; no physical star appears in both
  the training and the test partition of a fold, under any mission identifier;
- the eight agent ensembles are rebuilt inside every outer training partition (nested
  stacking), so outer-test hosts never reach agent fitting, meta training or Branch B weights;
- the Branch B hard-false-negative mask comes from an inner model on the non-agent columns,
  and each branch score is converted to a percentile against reference scores from the outer
  training partition only, so the blend can score a single new candidate;
- per-host sibling counts are taken from the full candidate catalog, adjudicated or not, so
  they carry no disposition information;
- eight seeds; every ablation, the leakage analysis, the leave-one-agent ablation, the
  availability and agent-layer controls, the development-search families and the
  shuffled-label control use the same outer folds.

Pooled eight-seed mean-vector results of the rank blend: ROC-AUC 0.9817 [0.9795, 0.9838],
PR-AUC 0.9740, R@P0.98 0.6853, R@P0.99 0.5044 [0.4221, 0.6148], with 2,311 true positives and
23 false positives at the pooled P ≥ 0.99 point (single LightGBM baseline: 2,204 / 22). On
Kepler and TESS together (10,147 candidates) the blend reaches ROC-AUC 0.9793 and R@P0.99
0.4363. The shuffled-label control gives ROC-AUC 0.4931. K2 results are reported separately:
the availability of several K2 archive columns differs strongly between planets and false
positives (`results/availability_by_label.csv` in the run folder), so K2 scores partly reflect
catalog provenance. Every number, its source file and the script that writes it are listed in
[the provenance notes](docs/provenance.md).

## Reproducing

Python 3.12.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
source .venv/bin/activate

# check the frozen input files and processed table structure (writes nothing)
python data_prep/build_dataset.py --check

# tables and figures from the stored score vectors (fast)
python manuscript/build_numbers.py              # -> manuscript/numbers.json
python scripts/build_manuscript_tables.py       # -> results/tables/*.csv
python manuscript/generate_figures.py           # -> manuscript/figures/
python -m pytest -q tests
```

The full evaluation refits every model; it is resumable (each stage, seed and outer fold is
cached under `runs/2026-12-07_catalog_v4_physical_host/results/cache`). With the cache
present it only rebuilds the reports. On 28 cores it takes about three hours from scratch;
`VETTING_THREADS` sets the threads per model fit.

```bash
python experiments/build_physical_host_groups.py   # physical host groups (already stored)
JOBS=8 VETTING_THREADS=3 bash experiments/run_physical_host_full.sh  # all stages, then numbers, tables, figures
JOBS=8 VETTING_THREADS=3 bash experiments/run_controls.sh            # availability and agent controls
python manuscript/build_numbers.py
```

To rebuild just the four processed catalog tables from the frozen raw inputs, run
`python data_prep/build_dataset.py --build --yes` in a separate checkout and compare their
SHA-256 checksums against `data_manifest.csv`.

The recipe was selected during model development on mission-native host-ID folds; those
development runs, and the earlier physical-host run that preceded the corrections above
(`runs/2026-12-07_catalog_v3_physical_host_full`), are kept for the record and described in `runs/README.md` and
[the provenance notes](docs/provenance.md). They supply no number of the manuscript.

## Data

All inputs are public NASA Exoplanet Archive tables:

- Kepler Objects of Interest, cumulative table, doi:10.26133/NEA4
- K2 Planets and Candidates, doi:10.26133/NEA19
- TESS Objects of Interest, https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=TOI

The tables change over time. The snapshots used here are in `raw_data/` and are identified by their
SHA-256 checksums in `data_manifest.csv` (`kepler.csv` f7c23dc0…, `k2pandc.csv` 41fc961d…,
`tess.csv` f11b7dac…). This research has made use of the NASA Exoplanet Archive, which is operated by
the California Institute of Technology, under contract with the National Aeronautics and Space
Administration under the Exoplanet Exploration Program.

## License

Code: MIT (see `LICENSE`). Derived tables and results: CC BY 4.0. The archive tables in `raw_data/`
are NASA data and are redistributed unchanged.

## Citation

See `CITATION.cff`. Please cite the paper, this archive (doi:10.5281/zenodo.24959044) and the NASA
Exoplanet Archive tables above.
