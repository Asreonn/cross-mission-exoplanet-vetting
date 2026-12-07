# Case 34: measured contribution of the light-curve (A9) and pixel (A10) agents

Adds the two agents that need data outside the catalogs to the catalog-only
configuration and measures the difference with the same data, split and
meta-model family.

Both archived runs predate the removal of the Kepler Robovetter flags from the meta
input (see `runs/README.md`); their absolute values are not comparable to the
reported evaluation. Only the A8-to-A10 difference is of interest here.

Agent-layer check: the 8 shared agent probabilities are identical in both runs.

## Configurations

| | Catalog-A8 | Full-A10 |
|---|---|---|
| Agents | 8 | 10 |
| Meta input features | 78 | 146 |
| of which light-curve / pixel derived | 0 | 53 |
| Additional data | none | light curves + difference images |

## Results

| Metric | Catalog-A8 | Full-A10 | Δ |
|---|---|---|---|
| ROC-AUC | **0.99106** | 0.99384 | +0.0028 |
| Best F1 | **0.9459** | 0.9565 | +0.0106 |
| Brier | **0.0348** | 0.0290 | -0.0058 |
| R@P0.99 (pooled) | **0.7191** | 0.8230 | +0.1039 |

### By mission

| Mission | n | AUC (A8) | AUC (A10) | ΔAUC | R@P0.99 (A8) | R@P0.99 (A10) | ΔR@P0.99 |
|---|---|---|---|---|---|---|---|
| Kepler | 7,585 | 0.9973 | 0.9977 | +0.0004 | 0.9268 | 0.9388 | **+0.0120** |
| K2 | 829 | 0.9950 | 0.9955 | +0.0005 | 0.9136 | 0.9430 | **+0.0294** |
| TESS | 2,562 | 0.9363 | 0.9637 | +0.0274 | 0.0876 | 0.4759 | **+0.3883** |

## Interpretation

**1. Ranking quality is almost unchanged without light curves.** The pooled ROC-AUC difference is +0.00278; Kepler +0.0004, K2 +0.0005, i.e. at the level of measurement noise.

**2. The gain is concentrated in TESS at high precision.** TESS R@P0.99 0.0876 -> 0.4759 (+0.3883, **5.4x**). Kepler and K2 change by +0.0120 and +0.0294.

**3. Physical reading.** A TESS sector (~27 d) leaves few transits for long-period candidates, so the catalog quantities are weakly constrained; light-curve morphology and centroid evidence cannot be replaced by catalog values in that regime. Kepler's four-year continuous coverage leaves little for them to add.

**4. Consistency with the TCE-level measurement (case 32).** At the DR25 TCE level the light curve adds about 0.30 recall at P = 0.99. This KOI/TOI-level measurement points the same way: pooled +0.1039, TESS +0.3883.

Full-A10 requires downloading light curves and difference images for every target (6.29 MB per target measured, against 2.79 KB of catalog data per object).

> **Figure:** `fig34_lightcurve_pixel_contribution.png`

> **Runs:** `runs/2026-08-17_catalog_A8/`, `runs/2026-07-19_full_A10/` (see `runs/README.md`).
