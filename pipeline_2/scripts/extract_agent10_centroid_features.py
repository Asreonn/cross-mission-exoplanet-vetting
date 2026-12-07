#!/usr/bin/env python3.12
"""Create Agent 10 centroid/crowding predictions from local FITS files.

Agent 10 is intentionally label-free. It produces a planet-consistency score
from centroid/crowding diagnostics so it can be merged as an external agent
without training on disposition labels.
"""

from __future__ import annotations

import argparse
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from astropy.io import fits


PIPELINE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PIPELINE_DIR.parent
PHASE3_PATH = REPO_ROOT / "processed_data" / "phase3_final.csv"
AGENT9_MANIFEST_PATH = (
    REPO_ROOT / "case_studies" / "case_08_transit_diagnostic_agent" / "results" / "agent9_manifest.csv"
)
AGENT10_DIR = PIPELINE_DIR / "agents" / "agent_10_centroid_pixel_contamination"
RESULTS_DIR = AGENT10_DIR / "results"


EXTRA_FEATURES = [
    "agent_10_has_local_centroid",
    "agent_10_local_raw_fits_count",
    "agent_10_crowdsap_mean",
    "agent_10_flfrcsap_mean",
    "agent_10_quality_bad_fraction",
    "agent_10_in_transit_points",
    "agent_10_centroid_shift_px",
    "agent_10_centroid_shift_sigma",
    "agent_10_centroid_scatter_px",
    "agent_10_off_target_risk",
    "agent_10_pixel_contamination_score",
    "agent_10_centroid_consistency_score",
    "agent_10_difference_image_confidence",
    "agent_10_missing_raw_fits_flag",
]


def norm_id(value: object) -> str:
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase3", type=Path, default=PHASE3_PATH)
    parser.add_argument("--agent9-manifest", type=Path, default=AGENT9_MANIFEST_PATH)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--mode",
        choices=["header", "timeseries"],
        default="header",
        help="header is fast and uses CROWDSAP/FLFRCSAP; timeseries also estimates centroid shift.",
    )
    parser.add_argument(
        "--max-fits-per-candidate",
        type=int,
        default=None,
        help="Optional cap for timeseries mode. Header mode always reads one representative file.",
    )
    parser.add_argument(
        "--no-index",
        action="store_true",
        help="Disable the prebuilt local FITS index and fall back to per-host filesystem searches.",
    )
    parser.add_argument(
        "--no-fallback-search",
        action="store_true",
        help="When the prebuilt index has no hit, do not run slow per-host rglob fallback searches.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000,
        help="Print progress every N candidates. Use 0 to disable.",
    )
    return parser.parse_args()


@lru_cache(maxsize=None)
def fallback_fits_for_host(mission: str, host_id: str) -> tuple[Path, ...]:
    host = norm_id(host_id)
    if mission == "Kepler":
        roots = [
            REPO_ROOT / "raw_data" / "light_curves" / "agent9" / "fits" / "kepler" / host.zfill(9),
            REPO_ROOT / "raw_data" / "kepler_lightcurves",
            REPO_ROOT / "raw_data" / "light_curves" / "mast_downloads" / "Kepler",
            REPO_ROOT / "raw_data" / "light_curves" / "mast_lc_missing_downloads" / "Kepler",
        ]
        patterns = [f"*{host.zfill(9)}*llc.fits*", f"*{host}*lc.fits*"]
        return tuple(sorted({path for root in roots if root.exists() for pattern in patterns for path in root.rglob(pattern)}))
    if mission == "K2":
        roots = [
            REPO_ROOT / "raw_data" / "k2_lightcurves",
            REPO_ROOT / "raw_data" / "light_curves" / "mast_downloads" / "K2",
            REPO_ROOT / "raw_data" / "light_curves" / "mast_lc_missing_downloads" / "K2",
        ]
        patterns = [f"ktwo{host}-c*_llc.fits*", f"*{host}*lc.fits*"]
        return tuple(sorted({path for root in roots if root.exists() for pattern in patterns for path in root.rglob(pattern)}))
    if mission == "TESS":
        roots = [
            REPO_ROOT / "raw_data" / "light_curves" / "agent9" / "fits" / "tess",
            REPO_ROOT / "raw_data" / "tess_lightcurves",
            REPO_ROOT / "raw_data" / "light_curves" / "mast_downloads" / "TESS",
            REPO_ROOT / "raw_data" / "light_curves" / "mast_lc_missing_downloads" / "TESS",
        ]
        matches: list[Path] = []
        patterns = [
            f"*{host}*.fits",
            f"*tic{host}*.fits",
            f"*tic{int(host):016d}*.fits" if host.isdigit() else f"*{host}*.fits",
        ]
        for root in roots:
            if root.exists():
                for pattern in patterns:
                    matches.extend(root.rglob(pattern))
        return tuple(sorted(set(matches)))
    return ()


def normalized_index_keys(value: str) -> set[str]:
    keys = {norm_id(value)}
    if value.isdigit():
        keys.add(str(int(value)))
        keys.add(value.zfill(9))
        keys.add(value.zfill(16))
    return {key for key in keys if key}


def host_keys_from_fits_path(mission: str, path: Path) -> set[str]:
    name = path.name.lower()
    keys: set[str] = set()
    if mission == "Kepler":
        for match in re.finditer(r"kplr(\d{9})", name):
            keys.update(normalized_index_keys(match.group(1)))
    elif mission == "K2":
        for match in re.finditer(r"ktwo(\d+)", name):
            keys.update(normalized_index_keys(match.group(1)))
    elif mission == "TESS":
        for match in re.finditer(r"tic(\d+)", name):
            keys.update(normalized_index_keys(match.group(1)))
        for match in re.finditer(r"(?<!\d)(\d{16})(?!\d)", name):
            keys.update(normalized_index_keys(match.group(1)))
    return keys


@lru_cache(maxsize=1)
def build_fits_index() -> dict[str, dict[str, tuple[Path, ...]]]:
    roots_by_mission = {
        "Kepler": [
            REPO_ROOT / "raw_data" / "light_curves" / "agent9" / "fits" / "kepler",
            REPO_ROOT / "raw_data" / "kepler_lightcurves",
            REPO_ROOT / "raw_data" / "light_curves" / "mast_downloads" / "Kepler",
            REPO_ROOT / "raw_data" / "light_curves" / "mast_lc_missing_downloads" / "Kepler",
        ],
        "K2": [
            REPO_ROOT / "raw_data" / "k2_lightcurves",
            REPO_ROOT / "raw_data" / "light_curves" / "mast_downloads" / "K2",
            REPO_ROOT / "raw_data" / "light_curves" / "mast_lc_missing_downloads" / "K2",
        ],
        "TESS": [
            REPO_ROOT / "raw_data" / "light_curves" / "agent9" / "fits" / "tess",
            REPO_ROOT / "raw_data" / "tess_lightcurves",
            REPO_ROOT / "raw_data" / "light_curves" / "mast_downloads" / "TESS",
            REPO_ROOT / "raw_data" / "light_curves" / "mast_lc_missing_downloads" / "TESS",
        ],
    }
    staging: dict[str, dict[str, set[Path]]] = {mission: {} for mission in roots_by_mission}
    for mission, roots in roots_by_mission.items():
        for root in roots:
            if not root.exists():
                continue
            for path in root.rglob("*.fits*"):
                if not path.is_file():
                    continue
                for key in host_keys_from_fits_path(mission, path):
                    staging[mission].setdefault(key, set()).add(path)
    return {
        mission: {key: tuple(sorted(paths)) for key, paths in mission_map.items()}
        for mission, mission_map in staging.items()
    }


def fits_for_host(
    mission: str,
    host_id: str,
    index: dict[str, dict[str, tuple[Path, ...]]] | None,
    allow_fallback: bool,
) -> tuple[Path, ...]:
    host = norm_id(host_id)
    if index is not None:
        paths: list[Path] = []
        mission_index = index.get(mission, {})
        for key in normalized_index_keys(host):
            paths.extend(mission_index.get(key, ()))
        if paths:
            return tuple(sorted(set(paths)))
        if not allow_fallback:
            return ()
    return fallback_fits_for_host(mission, host_id)


def numeric_header_value(headers: list[fits.Header], key: str) -> float:
    values = []
    for header in headers:
        value = header.get(key)
        if value is not None:
            values.append(pd.to_numeric(value, errors="coerce"))
    clean = [float(value) for value in values if np.isfinite(value)]
    return float(np.mean(clean)) if clean else np.nan


@lru_cache(maxsize=None)
def representative_header_features(paths: tuple[Path, ...]) -> dict[str, float]:
    if not paths:
        return {
            "crowdsap": np.nan,
            "flfrcsap": np.nan,
            "has_centroid": 0.0,
            "has_quality": 0.0,
        }
    try:
        with fits.open(paths[0], memmap=False) as hdul:
            headers = [hdu.header for hdu in hdul]
            cols: set[str] = set()
            for hdu in hdul:
                if getattr(hdu, "columns", None) is not None and hdu.columns.names:
                    cols.update(str(name).upper() for name in hdu.columns.names)
            return {
                "crowdsap": numeric_header_value(headers, "CROWDSAP"),
                "flfrcsap": numeric_header_value(headers, "FLFRCSAP"),
                "has_centroid": float(bool({"MOM_CENTR1", "MOM_CENTR2", "PSF_CENTR1", "PSF_CENTR2"} & cols)),
                "has_quality": float(bool({"SAP_QUALITY", "QUALITY"} & cols)),
            }
    except Exception:
        return {
            "crowdsap": np.nan,
            "flfrcsap": np.nan,
            "has_centroid": 0.0,
            "has_quality": 0.0,
        }


def epoch_on_fits_scale(epoch: float, time: np.ndarray) -> float:
    if not np.isfinite(epoch):
        return np.nan
    median_time = float(np.nanmedian(time)) if len(time) else np.nan
    if epoch > 2_400_000 and np.isfinite(median_time) and median_time < 100_000:
        if median_time < 3_000:
            return epoch - 2_454_833.0
        return epoch - 2_457_000.0
    return epoch


def phase_distance_days(time: np.ndarray, period: float, epoch: float) -> np.ndarray:
    if not np.isfinite(period) or period <= 0 or not np.isfinite(epoch):
        return np.full_like(time, np.nan, dtype=float)
    return ((time - epoch + 0.5 * period) % period) - 0.5 * period


def robust_scatter(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    if len(values) < 5:
        return np.nan
    med = np.nanmedian(values)
    return float(1.4826 * np.nanmedian(np.abs(values - med)))


def read_timeseries_features(
    paths: tuple[Path, ...],
    period_days: float,
    duration_hours: float,
    epoch_time: float,
    max_fits: int | None,
) -> dict[str, float]:
    if not paths:
        return {}
    selected = paths[:max_fits] if max_fits else paths
    all_time: list[np.ndarray] = []
    all_c1: list[np.ndarray] = []
    all_c2: list[np.ndarray] = []
    all_quality: list[np.ndarray] = []
    crowdsap: list[float] = []
    flfrcsap: list[float] = []

    for path in selected:
        try:
            with fits.open(path, memmap=False) as hdul:
                headers = [hdu.header for hdu in hdul]
                data = hdul[1].data if len(hdul) > 1 else None
                names = {str(name).upper(): name for name in (data.names if data is not None and data.names else [])}
                if data is None or "TIME" not in names:
                    continue
                c1_name = names.get("MOM_CENTR1") or names.get("PSF_CENTR1")
                c2_name = names.get("MOM_CENTR2") or names.get("PSF_CENTR2")
                if c1_name is None or c2_name is None:
                    continue
                time = np.asarray(data[names["TIME"]], dtype=float)
                c1 = np.asarray(data[c1_name], dtype=float)
                c2 = np.asarray(data[c2_name], dtype=float)
                quality_name = names.get("SAP_QUALITY") or names.get("QUALITY")
                quality = np.asarray(data[quality_name], dtype=float) if quality_name else np.zeros(len(time))
                good = np.isfinite(time) & np.isfinite(c1) & np.isfinite(c2)
                if good.sum() < 10:
                    continue
                all_time.append(time[good])
                all_c1.append(c1[good])
                all_c2.append(c2[good])
                all_quality.append(quality[good])
                crowdsap.append(numeric_header_value(headers, "CROWDSAP"))
                flfrcsap.append(numeric_header_value(headers, "FLFRCSAP"))
        except Exception:
            continue

    if not all_time:
        return {
            "crowdsap": np.nanmean(crowdsap) if crowdsap else np.nan,
            "flfrcsap": np.nanmean(flfrcsap) if flfrcsap else np.nan,
            "quality_bad_fraction": np.nan,
        }

    time = np.concatenate(all_time)
    c1 = np.concatenate(all_c1)
    c2 = np.concatenate(all_c2)
    quality = np.concatenate(all_quality)
    epoch = epoch_on_fits_scale(float(epoch_time), time)
    duration_days = float(duration_hours) / 24.0 if np.isfinite(duration_hours) else np.nan
    phase = phase_distance_days(time, float(period_days), epoch)
    in_transit = np.isfinite(phase) & np.isfinite(duration_days) & (np.abs(phase) <= max(duration_days / 2.0, 1e-6))
    out_transit = np.isfinite(phase) & np.isfinite(duration_days) & (np.abs(phase) >= max(duration_days * 1.5, 1e-6))

    centroid_scatter = np.hypot(robust_scatter(c1), robust_scatter(c2))
    if in_transit.sum() >= 3 and out_transit.sum() >= 10:
        shift_px = float(
            np.hypot(
                np.nanmedian(c1[in_transit]) - np.nanmedian(c1[out_transit]),
                np.nanmedian(c2[in_transit]) - np.nanmedian(c2[out_transit]),
            )
        )
    else:
        shift_px = np.nan
    shift_sigma = shift_px / max(centroid_scatter, 1e-9) if np.isfinite(shift_px) and np.isfinite(centroid_scatter) else np.nan

    return {
        "crowdsap": float(np.nanmean(crowdsap)) if crowdsap else np.nan,
        "flfrcsap": float(np.nanmean(flfrcsap)) if flfrcsap else np.nan,
        "quality_bad_fraction": float(np.mean(quality != 0)) if len(quality) else np.nan,
        "in_transit_points": float(in_transit.sum()),
        "centroid_shift_px": shift_px,
        "centroid_shift_sigma": shift_sigma,
        "centroid_scatter_px": centroid_scatter,
    }


def risk_from_features(features: dict[str, float], has_raw: bool) -> dict[str, float]:
    if not has_raw:
        return {
            "off_target_risk": 0.5,
            "pixel_contamination_score": 0.5,
            "centroid_consistency_score": 0.5,
            "difference_image_confidence": 0.0,
            "probability": 0.5,
        }

    crowdsap = features.get("crowdsap", np.nan)
    flfrcsap = features.get("flfrcsap", np.nan)
    quality_bad = features.get("quality_bad_fraction", np.nan)
    shift_sigma = features.get("centroid_shift_sigma", np.nan)
    in_points = features.get("in_transit_points", np.nan)
    has_centroid = features.get("has_centroid", 1.0)

    crowd_values = [value for value in [crowdsap, flfrcsap] if np.isfinite(value)]
    crowd_score = float(np.clip(np.mean(crowd_values), 0, 1)) if crowd_values else 0.75
    quality_score = 1.0 - float(np.clip(quality_bad, 0, 1)) if np.isfinite(quality_bad) else 0.75
    if np.isfinite(shift_sigma):
        off_target_risk = float(np.clip(shift_sigma / (shift_sigma + 8.0), 0, 1))
    else:
        off_target_risk = 0.35 if has_centroid else 0.5
    in_point_confidence = float(np.clip(in_points / 20.0, 0, 1)) if np.isfinite(in_points) else 0.25
    confidence = float(np.clip(0.25 + 0.75 * in_point_confidence * has_centroid, 0, 1))
    contamination_score = float(np.clip(1.0 - crowd_score, 0, 1))
    centroid_consistency = float(np.clip(1.0 - off_target_risk, 0, 1))
    clean_evidence = 0.45 * crowd_score + 0.35 * centroid_consistency + 0.20 * quality_score
    probability = float(np.clip(0.5 + confidence * (clean_evidence - 0.5), 0.01, 0.99))
    return {
        "off_target_risk": off_target_risk,
        "pixel_contamination_score": contamination_score,
        "centroid_consistency_score": centroid_consistency,
        "difference_image_confidence": confidence,
        "probability": probability,
    }


def build_rows(
    phase: pd.DataFrame,
    manifest: pd.DataFrame,
    mode: str,
    max_fits: int | None,
    *,
    use_index: bool = True,
    allow_fallback: bool = True,
    progress_every: int = 1000,
) -> pd.DataFrame:
    base = phase.reset_index(names="row_index").merge(
        manifest[["row_index", "period_days", "duration_hours", "epoch_time"]],
        on="row_index",
        how="left",
    )
    fits_index = build_fits_index() if use_index else None
    rows: list[dict[str, float | int]] = []
    total = len(base)
    for offset, item in enumerate(base.itertuples(index=False), start=1):
        if progress_every > 0 and (offset == 1 or offset % progress_every == 0 or offset == total):
            print(f"Agent 10 extract {offset}/{total}", flush=True)
        paths = fits_for_host(str(item.source_mission), str(item.host_star_id), fits_index, allow_fallback)
        has_raw = bool(paths)
        header = representative_header_features(paths)
        ts_features: dict[str, float] = {}
        if mode == "timeseries" and has_raw:
            ts_features = read_timeseries_features(
                paths,
                float(item.period_days),
                float(item.duration_hours),
                float(item.epoch_time),
                max_fits,
            )
        features = {
            "crowdsap": ts_features.get("crowdsap", header.get("crowdsap", np.nan)),
            "flfrcsap": ts_features.get("flfrcsap", header.get("flfrcsap", np.nan)),
            "quality_bad_fraction": ts_features.get("quality_bad_fraction", np.nan),
            "in_transit_points": ts_features.get("in_transit_points", 0.0),
            "centroid_shift_px": ts_features.get("centroid_shift_px", np.nan),
            "centroid_shift_sigma": ts_features.get("centroid_shift_sigma", np.nan),
            "centroid_scatter_px": ts_features.get("centroid_scatter_px", np.nan),
            "has_centroid": header.get("has_centroid", 0.0),
        }
        risk = risk_from_features(features, has_raw)
        rows.append(
            {
                "row_index": int(item.row_index),
                "agent_10_centroid_pixel_contamination_oof_probability": risk["probability"],
                "agent_10_centroid_pixel_contamination_full_probability": risk["probability"],
                "agent_10_has_local_centroid": float(features["has_centroid"] if has_raw else 0.0),
                "agent_10_local_raw_fits_count": float(len(paths)),
                "agent_10_crowdsap_mean": features["crowdsap"],
                "agent_10_flfrcsap_mean": features["flfrcsap"],
                "agent_10_quality_bad_fraction": features["quality_bad_fraction"],
                "agent_10_in_transit_points": features["in_transit_points"],
                "agent_10_centroid_shift_px": features["centroid_shift_px"],
                "agent_10_centroid_shift_sigma": features["centroid_shift_sigma"],
                "agent_10_centroid_scatter_px": features["centroid_scatter_px"],
                "agent_10_off_target_risk": risk["off_target_risk"],
                "agent_10_pixel_contamination_score": risk["pixel_contamination_score"],
                "agent_10_centroid_consistency_score": risk["centroid_consistency_score"],
                "agent_10_difference_image_confidence": risk["difference_image_confidence"],
                "agent_10_missing_raw_fits_flag": float(not has_raw),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    phase = pd.read_csv(args.phase3)
    manifest = pd.read_csv(args.agent9_manifest)
    predictions = build_rows(
        phase,
        manifest,
        args.mode,
        args.max_fits_per_candidate,
        use_index=not args.no_index,
        allow_fallback=not args.no_fallback_search,
        progress_every=args.progress_every,
    )

    oof_cols = ["row_index", "agent_10_centroid_pixel_contamination_oof_probability", *EXTRA_FEATURES]
    full_cols = ["row_index", "agent_10_centroid_pixel_contamination_full_probability", *EXTRA_FEATURES]
    oof_path = args.results_dir / "oof_predictions.csv"
    full_path = args.results_dir / "full_model_predictions.csv"
    metrics_path = args.results_dir / "metrics.json"
    predictions[oof_cols].to_csv(oof_path, index=False)
    predictions[full_cols].to_csv(full_path, index=False)

    summary = {
        "mode": args.mode,
        "rows": int(len(predictions)),
        "rows_with_local_raw_fits": int((predictions["agent_10_local_raw_fits_count"] > 0).sum()),
        "rows_with_local_centroid": int((predictions["agent_10_has_local_centroid"] > 0).sum()),
        "neutral_missing_rows": int((predictions["agent_10_missing_raw_fits_flag"] > 0).sum()),
        "note": "Label-free external diagnostic score; not trained on target labels.",
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Agent 10 OOF predictions: {oof_path}")
    print(f"Saved Agent 10 full predictions: {full_path}")
    print(f"Saved Agent 10 metrics: {metrics_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
