# Case 08 Transit Diagnostic Agent Summary

Agent 9 is modeled as a runtime light-curve expert, not as a replacement for the catalog-agent system.

Raw light-curve files detected: `False`

## Literature-Inspired Design

| method | adaptation |
| --- | --- |
| AstroNet-style folded light-curve CNN | Separate global and local phase-folded flux encoders. |
| TESS vetting CNN | Secondary-eclipse view for eclipsing-binary rejection. |
| ExoMiner-style diagnostic branches | Odd/even, centroid, and morphology scores exposed as expert evidence. |

## Required Inputs

| field | description |
| --- | --- |
| candidate_id | Stable candidate identifier. |
| global_phase | 1D global phase coordinates covering the full orbital period. |
| global_flux | 1D normalized global folded light-curve flux array. |
| local_phase | 1D local phase coordinates around the primary transit. |
| local_flux | 1D normalized local transit-window flux array. |
| secondary_flux | Optional 1D local view around the strongest secondary-eclipse location. |
| odd_flux | Optional 1D odd-transit folded flux array. |
| even_flux | Optional 1D even-transit folded flux array. |
| centroid_x | Optional 1D centroid x-shift array during transit. |
| centroid_y | Optional 1D centroid y-shift array during transit. |
| diagnostic_scalars | Optional non-label vetting scalars such as odd/even delta and centroid shift. |

## Agent Outputs

| field | description |
| --- | --- |
| agent_9_transit_diagnostic_oof_probability | OOF probability used for validation-time meta training. |
| agent_9_transit_diagnostic_full_probability | Runtime-style probability produced by the final diagnostic model. |
| transit_morphology_score | Probability that morphology is planet-like. |
| odd_even_consistency_score | Consistency of odd/even transit depths. |
| secondary_eclipse_risk | Risk score for binary-like secondary eclipse. |
| centroid_shift_risk | Risk score for off-target source, when centroid exists. |
| diagnostic_embedding | Dense vector consumed by the meta-reasoning layer. |

## Real Data Discovery

_No rows._

## Synthetic CNN Proof of Concept

| experiment | strategy | threshold | n_samples | global_bins | local_bins | epochs_ran | train_eval_seconds | accuracy | precision | recall | f1 | roc_auc | avg_precision | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| synthetic_multiview_transit_diagnostic_cnn | default_0_5 | 0.5000 | 6000 | 201 | 61 | 80 | 49.3120 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 600 | 0 | 0 | 600 |
| synthetic_multiview_transit_diagnostic_cnn | best_f1_validation | 1.0000 | 6000 | 201 | 61 | 80 | 49.3160 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 600 | 0 | 0 | 600 |

## Scientific Framing

Use this agent for transit morphology evidence only when raw or phase-folded flux arrays exist.
Without real light curves, CNN results should be described as a prototype, not as validation evidence.
