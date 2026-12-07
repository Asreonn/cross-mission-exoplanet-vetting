"""
lightcurve_synth.py — Canonical synthetic light-curve generator for Agent 9.

This module is the single authoritative Python reference for transit light-curve
synthesis.  The GDScript file `light_curve.gd` must replicate every formula
here exactly.  Keep all expressions simple and branchless so the port is
unambiguous.

Phase convention
----------------
  Global view : phase in [-0.5, 0.5]  (full orbit, primary at 0.0)
  Local view  : phase in [-0.08, 0.08] (transit window, primary at 0.0)
  Secondary   : placed at phase +0.5 in the global view, centred in its
                own local window.

Normalisation
-------------
  out-of-transit baseline = 1.0
  in-transit dip          < 1.0
  All output arrays clipped to [0.0, 1.0] and cast to float32.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Phase-grid constants — must match the CNN input layer sizes exactly.
# ---------------------------------------------------------------------------

GLOBAL_BINS: int = 201  # np.linspace(-0.5, 0.5, 201)
LOCAL_BINS: int = 61  # np.linspace(-0.08, 0.08, 61)

_GLOBAL_PHASE: np.ndarray = np.linspace(-0.5, 0.5, GLOBAL_BINS, dtype=np.float64)
_LOCAL_PHASE: np.ndarray = np.linspace(-0.08, 0.08, LOCAL_BINS, dtype=np.float64)


# ---------------------------------------------------------------------------
# Core profile
# ---------------------------------------------------------------------------


def transit_profile(
    phase: np.ndarray,
    depth: float,
    width: float,
    shape_power: float = 8.0,
) -> np.ndarray:
    """
    Generalised transit dip evaluated on an arbitrary phase grid.

    Formula (GDScript-portable, no branches):
        dip = depth * exp(-0.5 * |phase / width| ^ shape_power)

    Parameters
    ----------
    phase : array-like
        Phase values (same units as ``width``).
    depth : float
        Transit depth as a fractional flux loss (e.g. 0.01 for 1 %).
    width : float
        Half-width of the transit expressed in the same units as ``phase``.
        In global coordinates this is the transit duration / period.
    shape_power : float
        Super-Gaussian exponent.  8.0 produces a flat-bottomed box-like dip
        (planet-like).  2.0 gives a softer, more V-shaped profile.

    Returns
    -------
    np.ndarray
        Dip values with the same shape as ``phase``.  Values are positive
        (amount subtracted from baseline flux).
    """
    phase = np.asarray(phase, dtype=np.float64)
    # Guard against zero-width to avoid divide-by-zero in the GDScript port.
    safe_width = max(float(width), 1e-9)
    return depth * np.exp(-0.5 * np.abs(phase / safe_width) ** shape_power)


# ---------------------------------------------------------------------------
# Multi-view generator
# ---------------------------------------------------------------------------


def generate_views(
    depth: float,
    duration_hours: float,
    period_days: float,
    impact_parameter: float = 0.0,
    eccentricity: float = 0.0,
    secondary_depth: float | None = None,
    add_odd_even: bool = True,
    noise_scale: float = 0.002,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """
    Build the five CNN input views from physical transit parameters.

    The function is intentionally deterministic when ``noise_scale=0`` so
    that the GDScript port produces bit-identical results for the same
    parameter set.

    Parameters
    ----------
    depth : float
        Fractional flux depth of the primary transit (e.g. 0.01 = 1 %).
    duration_hours : float
        Full transit duration from first to fourth contact, in hours.
    period_days : float
        Orbital period in days.
    impact_parameter : float
        Transit impact parameter b in [0, 1].  Currently modulates
        ``shape_power``: higher b gives a softer, more V-shaped profile.
    eccentricity : float
        Orbital eccentricity [0, 1).  Currently unused in the profile shape
        but reserved so the signature matches PhysicsModel output.
    secondary_depth : float or None
        Fractional depth of the secondary eclipse.  If None, estimated as
        ``depth * 0.08`` (typical hot-Jupiter secondary ratio).
    add_odd_even : bool
        When True, inject a small ±(depth * 0.03) depth offset between odd
        and even transits to simulate real photometric variations.
    noise_scale : float
        Standard deviation of Gaussian noise added to each view.
        Set to 0.0 (default=0.002; use 0.0 for GDScript parity).
    rng : np.random.Generator or None
        Random generator used for noise.  Created internally if None and
        ``noise_scale > 0``.

    Returns
    -------
    dict with keys
        'global_flux'    float32 (201,)  full-orbit view, baseline = 1.0
        'local_flux'     float32  (61,)  primary transit window
        'secondary_flux' float32  (61,)  secondary eclipse window
        'odd_flux'       float32  (61,)  odd-transit view
        'even_flux'      float32  (61,)  even-transit view
    """
    # ------------------------------------------------------------------
    # 1.  Derive width in global phase units
    # ------------------------------------------------------------------
    # width_global is the transit half-duration as a fraction of the period.
    # Dividing by 2 is NOT done here — transit_profile uses |phase/width|
    # so 'width' already acts as the half-width of the dip.
    width_global: float = (duration_hours / 24.0) / period_days

    # Local view spans ±0.08 in phase, so scale width proportionally so the
    # dip occupies the same fraction of its window.
    # local window full-width = 0.16, global full-width = 1.0
    # => local_width = width_global / 0.16
    local_width: float = width_global / 0.16

    # ------------------------------------------------------------------
    # 2.  Shape power modulated by impact parameter
    #     b=0 -> perfectly flat bottom (power=8), b->1 -> more V-shaped (power~2)
    # ------------------------------------------------------------------
    b = float(np.clip(impact_parameter, 0.0, 1.0))
    shape_power: float = 8.0 - 6.0 * b  # maps [0,1] -> [8, 2]

    # ------------------------------------------------------------------
    # 3.  Secondary depth
    # ------------------------------------------------------------------
    if secondary_depth is None:
        secondary_depth = depth * 0.08

    # ------------------------------------------------------------------
    # 4.  Odd / even depth offsets
    # ------------------------------------------------------------------
    odd_depth_offset: float = depth * 0.03 if add_odd_even else 0.0
    even_depth_offset: float = -depth * 0.03 if add_odd_even else 0.0

    # ------------------------------------------------------------------
    # 5.  Build noise arrays (zeros when noise_scale == 0)
    # ------------------------------------------------------------------
    if noise_scale > 0.0:
        if rng is None:
            rng = np.random.default_rng()
        g_noise = rng.normal(0.0, noise_scale, size=GLOBAL_BINS)
        l_noise = rng.normal(0.0, noise_scale, size=LOCAL_BINS)
        s_noise = rng.normal(0.0, noise_scale, size=LOCAL_BINS)
        o_noise = rng.normal(0.0, noise_scale, size=LOCAL_BINS)
        e_noise = rng.normal(0.0, noise_scale, size=LOCAL_BINS)
    else:
        g_noise = np.zeros(GLOBAL_BINS)
        l_noise = np.zeros(LOCAL_BINS)
        s_noise = np.zeros(LOCAL_BINS)
        o_noise = np.zeros(LOCAL_BINS)
        e_noise = np.zeros(LOCAL_BINS)

    # ------------------------------------------------------------------
    # 6.  Global view  (phase grid: _GLOBAL_PHASE, range [-0.5, 0.5])
    #     Primary dip at phase 0; secondary dip at phase ±0.5 (edge).
    #     The secondary is injected at phase +0.5; because the grid ends
    #     at +0.5 the dip will only be partially visible — this is
    #     intentional and matches folded real data.
    # ------------------------------------------------------------------
    primary_global = transit_profile(_GLOBAL_PHASE, depth, width_global, shape_power)

    # Secondary placed at phase +0.5 (secondary eclipse at half-orbit).
    # Use shape_power=2 (softer) as secondaries are often less box-shaped.
    secondary_global = transit_profile(
        _GLOBAL_PHASE - 0.5,
        secondary_depth,
        width_global * 0.9,
        2.0,
    )

    global_dip = primary_global + secondary_global
    global_flux_raw = 1.0 - global_dip + g_noise

    # ------------------------------------------------------------------
    # 7.  Local primary view  (phase grid: _LOCAL_PHASE, range [-0.08, 0.08])
    # ------------------------------------------------------------------
    local_dip = transit_profile(_LOCAL_PHASE, depth, local_width, shape_power)
    local_flux_raw = 1.0 - local_dip + l_noise

    # ------------------------------------------------------------------
    # 8.  Secondary eclipse view  (same local grid, dip centred at 0)
    # ------------------------------------------------------------------
    secondary_local_dip = transit_profile(
        _LOCAL_PHASE,
        secondary_depth,
        local_width * 0.9,
        2.0,
    )
    secondary_flux_raw = 1.0 - secondary_local_dip + s_noise

    # ------------------------------------------------------------------
    # 9.  Odd / even views
    # ------------------------------------------------------------------
    odd_dip = transit_profile(
        _LOCAL_PHASE,
        depth + odd_depth_offset,
        local_width,
        shape_power,
    )
    odd_flux_raw = 1.0 - odd_dip + o_noise

    even_dip = transit_profile(
        _LOCAL_PHASE,
        depth + even_depth_offset,
        local_width,
        shape_power,
    )
    even_flux_raw = 1.0 - even_dip + e_noise

    # ------------------------------------------------------------------
    # 10.  Clip to [0, 1] and cast to float32
    # ------------------------------------------------------------------
    def _finalise(arr: np.ndarray) -> np.ndarray:
        return np.clip(arr, 0.0, 1.0).astype(np.float32)

    return {
        "global_flux": _finalise(global_flux_raw),
        "local_flux": _finalise(local_flux_raw),
        "secondary_flux": _finalise(secondary_flux_raw),
        "odd_flux": _finalise(odd_flux_raw),
        "even_flux": _finalise(even_flux_raw),
    }


# ---------------------------------------------------------------------------
# Convenience wrapper for PhysicsModel integration
# ---------------------------------------------------------------------------


def from_physics(derived: dict) -> dict[str, np.ndarray]:
    """
    Convenience wrapper that accepts the ``derived`` dict produced by
    ``PhysicsModel`` and returns the five CNN input views with no noise
    (deterministic, for game / real-time inference use).

    Expected keys in ``derived``
    ----------------------------
    depth            : float  fractional transit depth
    duration         : float  transit duration in hours
    period           : float  orbital period in days
    impact_parameter : float  (optional, default 0.0)
    eccentricity     : float  (optional, default 0.0)

    Returns
    -------
    dict[str, np.ndarray]
        Same structure as :func:`generate_views`.
    """
    return generate_views(
        depth=float(derived["depth"]),
        duration_hours=float(derived["duration"]),
        period_days=float(derived["period"]),
        impact_parameter=float(derived.get("impact_parameter", 0.0)),
        eccentricity=float(derived.get("eccentricity", 0.0)),
        secondary_depth=None,  # auto-estimate
        add_odd_even=True,
        noise_scale=0.0,  # deterministic for GDScript parity
        rng=None,
    )


# ---------------------------------------------------------------------------
# Sanity-check entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    print("lightcurve_synth.py — sanity check")
    print(f"  GLOBAL_BINS = {GLOBAL_BINS}")
    print(f"  LOCAL_BINS  = {LOCAL_BINS}")
    print()

    # Earth-like planet transiting a Sun-like star
    DEPTH = 0.0084  # ~Earth/Sun depth
    DURATION = 13.0  # hours
    PERIOD = 365.25  # days

    views = generate_views(
        depth=DEPTH,
        duration_hours=DURATION,
        period_days=PERIOD,
        noise_scale=0.0,
    )

    width_global = (DURATION / 24.0) / PERIOD
    print(f"  depth        = {DEPTH}")
    print(f"  duration     = {DURATION} h")
    print(f"  period       = {PERIOD} d")
    print(f"  width_global = {width_global:.6f}  (fraction of period)")
    print(f"  secondary_depth (auto) = {DEPTH * 0.08:.6f}")
    print()

    for name, arr in views.items():
        print(
            f"  {name:<20s}  shape={arr.shape}  "
            f"dtype={arr.dtype}  "
            f"min={arr.min():.6f}  max={arr.max():.6f}"
        )

    # Determinism check: same call must return identical arrays.
    views2 = generate_views(
        depth=DEPTH,
        duration_hours=DURATION,
        period_days=PERIOD,
        noise_scale=0.0,
    )
    all_equal = all(np.array_equal(views[k], views2[k]) for k in views)
    print()
    print(f"  Determinism check (noise_scale=0): {'PASS' if all_equal else 'FAIL'}")

    # from_physics convenience wrapper
    derived = {
        "depth": DEPTH,
        "duration": DURATION,
        "period": PERIOD,
        "impact_parameter": 0.0,
        "eccentricity": 0.0,
    }
    views3 = from_physics(derived)
    physics_match = all(np.array_equal(views[k], views3[k]) for k in views)
    print(
        f"  from_physics() matches generate_views(): {'PASS' if physics_match else 'FAIL'}"
    )

    sys.exit(0 if (all_equal and physics_match) else 1)
