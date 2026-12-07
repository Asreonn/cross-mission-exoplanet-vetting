# Reasoning Graph Rules

The reasoning layer converts calibrated agent scores into explanations without reading labels.

## Score Buckets

- `>= 0.75`: strong support
- `0.55-0.75`: weak support
- `0.45-0.55`: uncertain
- `0.25-0.45`: weak concern
- `< 0.25`: strong concern

## Runtime Constraints

- Do not use target labels, disposition labels, or post-validation fields.
- Treat Agent 6 as multiplicity evidence, not a standalone final classifier.
- Treat Agent 8 as false-positive risk evidence, not a simple planet classifier.
- Add `agent_9_transit_diagnostic` when raw light-curve branch outputs exist.
