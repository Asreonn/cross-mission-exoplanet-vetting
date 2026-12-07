#!/usr/bin/env python3.12
"""Prospective triage of unresolved NASA Exoplanet Archive candidates.

Implements ``docs/plan/PROSPEKTIF_SKORLAMA_UYGULAMA_PLANI.md`` end to end:

    download (TAP) -> standardize -> enrich -> leakage-free impute
    -> feature engineering -> deployable-model OOF check -> score -> outputs

The training snapshot (``processed_data/phase3_final.csv``, 10,976 resolved
objects) is never modified. Imputation medians always come from the training
snapshot, never from the candidate pool -- otherwise the candidate distribution
leaks into the scores.

Run:
    python3.12 case_studies/case_27_prospective_triage/scripts/run_prospective_triage.py

    --refresh            re-download from NASA (default: reuse cached raw CSVs)
    --skip-staleness     skip the live label-staleness cross-check (step 6b)
    --no-figure          skip figure generation
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

CASE_STUDIES = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CASE_STUDIES))

from research_extension_utils import PHASE3, REPO_ROOT, ensure_results  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "pipeline_2" / "scripts"))

import feature_engineering as fe  # noqa: E402
from config import RANDOM_STATE  # noqa: E402

# The shared figure standard: one resolution, and type scaled to each
# figure's width so every figure prints at the same size (see
# paper_figures_english/scripts/figure_style.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[3]
                       / "case_studies"))
from figure_style import DPI, pt, size  # noqa: E402

CASE_DIR = Path(__file__).resolve().parents[1]
RESULTS = ensure_results(CASE_DIR)
RAW_CACHE = RESULTS / "raw"
FIGURE_DIR = REPO_ROOT / "paper_figures_english"

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

# Every raw column the training pipeline consumed, per mission.
KEPLER_COLUMNS = (
    "kepid,koi_period,koi_period_err1,koi_duration,koi_depth,koi_prad,koi_teq,"
    "koi_insol,koi_sma,koi_impact,koi_ror,koi_dor,koi_eccen,koi_steff,koi_slogg,"
    "koi_srad,koi_smass,koi_smet,koi_srho,koi_jmag,koi_hmag,koi_kmag,koi_gmag,"
    "koi_rmag,koi_fpflag_co,koi_fpflag_ss,koi_model_snr,koi_disposition,"
    "kepoi_name,kepler_name"
)
TESS_COLUMNS = (
    "tid,pl_orbper,pl_orbpererr1,pl_trandurh,pl_trandep,pl_rade,pl_eqt,pl_insol,"
    "st_teff,st_logg,st_rad,st_dist,tfopwg_disp,toi"
)
K2_COLUMNS = (
    "epic_hostname,pl_orbper,pl_orbpererr1,pl_trandur,pl_trandep,pl_rade,pl_eqt,"
    "pl_insol,pl_orbsmax,pl_imppar,pl_ratror,pl_ratdor,pl_orbeccen,st_teff,st_logg,"
    "st_rad,st_mass,st_met,st_dens,disposition,pl_name"
)

# phase1_merge_standardize.py column mapping, reproduced verbatim.
COLUMN_MAPPING = {
    "Kepler": {
        "kepid": "host_star_id",
        "koi_period": "period",
        "koi_period_err1": "period_error",
        "koi_duration": "duration",
        "koi_depth": "depth",
        "koi_prad": "planet_radius",
        "koi_teq": "equilibrium_temp",
        "koi_insol": "insolation_flux",
        "koi_sma": "semi_major_axis",
        "koi_impact": "impact_parameter",
        "koi_ror": "rp_rs_ratio",
        "koi_dor": "a_rs_ratio",
        "koi_eccen": "eccentricity",
        "koi_steff": "star_temp",
        "koi_slogg": "star_logg",
        "koi_srad": "star_radius",
        "koi_smass": "star_mass",
        "koi_smet": "star_metallicity",
        "koi_srho": "star_density",
        "koi_jmag": "j_magnitude",
        "koi_hmag": "h_magnitude",
        "koi_kmag": "k_magnitude",
        "koi_gmag": "g_magnitude",
        "koi_rmag": "r_magnitude",
        "koi_fpflag_co": "fp_flag_co",
        "koi_fpflag_ss": "fp_flag_ss",
        "koi_model_snr": "snr",
    },
    "K2": {
        "epic_hostname": "host_star_id",
        "pl_orbper": "period",
        "pl_orbpererr1": "period_error",
        "pl_trandur": "duration",
        "pl_trandep": "depth",
        "pl_rade": "planet_radius",
        "pl_eqt": "equilibrium_temp",
        "pl_insol": "insolation_flux",
        "pl_orbsmax": "semi_major_axis",
        "pl_imppar": "impact_parameter",
        "pl_ratror": "rp_rs_ratio",
        "pl_ratdor": "a_rs_ratio",
        "pl_orbeccen": "eccentricity",
        "st_teff": "star_temp",
        "st_logg": "star_logg",
        "st_rad": "star_radius",
        "st_mass": "star_mass",
        "st_met": "star_metallicity",
        "st_dens": "star_density",
    },
    "TESS": {
        "tid": "host_star_id",
        "pl_orbper": "period",
        "pl_orbpererr1": "period_error",
        "pl_trandurh": "duration",
        "pl_trandep": "depth",
        "pl_rade": "planet_radius",
        "pl_eqt": "equilibrium_temp",
        "pl_insol": "insolation_flux",
        "st_teff": "star_temp",
        "st_logg": "star_logg",
        "st_rad": "star_radius",
        "st_dist": "distance",
    },
}

# phase2_enrich.py: columns whose missingness is itself informative. The
# ``<col>_available`` flag records it, and the column is then filled with 0.
AVAILABILITY_BACKED = [
    "impact_parameter",
    "eccentricity",
    "star_mass",
    "star_metallicity",
    "ttv_flag",
    "fp_flag_co",
    "fp_flag_ss",
    "snr",
    "semi_major_axis",
    "rp_rs_ratio",
    "a_rs_ratio",
    "star_density",
]

ID_COLUMNS = {"host_star_id", "target", "source_mission"}

HIGH_PRIORITY_THRESHOLD = 0.9
VERY_HIGH_CONFIDENCE_THRESHOLD = 0.99


# --------------------------------------------------------------------- download


def tap(query: str, timeout: int = 300) -> pd.DataFrame:
    """Run a synchronous ADQL query against the NASA Exoplanet Archive."""
    url = f"{TAP_URL}?" + urllib.parse.urlencode({"query": query, "format": "csv"})
    with urllib.request.urlopen(url, timeout=timeout) as response:
        payload = response.read().decode()
    return pd.read_csv(io.StringIO(payload), low_memory=False)


def _cached_query(name: str, query: str, refresh: bool) -> pd.DataFrame:
    """Query NASA, caching the raw response so later runs work offline."""
    RAW_CACHE.mkdir(parents=True, exist_ok=True)
    path = RAW_CACHE / f"{name}.csv"
    if path.exists() and not refresh:
        print(f"  {name:<22} cached  {path.relative_to(REPO_ROOT)}")
        return pd.read_csv(path, low_memory=False)
    frame = tap(query)
    frame.to_csv(path, index=False)
    print(f"  {name:<22} fetched {frame.shape}")
    return frame


def download_open_candidates(refresh: bool) -> dict[str, pd.DataFrame]:
    """Unresolved candidates: still awaiting a disposition in each catalog."""
    print("[1/7] Downloading open candidates (NASA Exoplanet Archive TAP)")
    return {
        "Kepler": _cached_query(
            "kepler_candidates",
            f"select {KEPLER_COLUMNS} from cumulative where koi_disposition='CANDIDATE'",
            refresh,
        ),
        "TESS": _cached_query(
            "tess_candidates",
            f"select {TESS_COLUMNS} from toi where tfopwg_disp='PC'",
            refresh,
        ),
        "K2": _cached_query(
            "k2_candidates",
            f"select {K2_COLUMNS} from k2pandc where disposition='CANDIDATE'",
            refresh,
        ),
    }


def download_resolved_dispositions(refresh: bool) -> dict[str, pd.DataFrame]:
    """Live dispositions for objects the catalogs have already decided."""
    return {
        "Kepler": _cached_query(
            "kepler_resolved",
            "select kepid,koi_period,koi_disposition,kepoi_name,kepler_name "
            "from cumulative where koi_disposition in ('CONFIRMED','FALSE POSITIVE')",
            refresh,
        ),
        "TESS": _cached_query(
            "tess_resolved",
            "select tid,pl_orbper,tfopwg_disp,toi from toi "
            "where tfopwg_disp in ('CP','KP','FP','FA')",
            refresh,
        ),
        "K2": _cached_query(
            "k2_resolved",
            "select epic_hostname,pl_orbper,disposition,pl_name from k2pandc "
            "where disposition in ('CONFIRMED','FALSE POSITIVE','REFUTED')",
            refresh,
        ),
    }


# ---------------------------------------------------------------- standardize


def _epic_digits(series: pd.Series) -> pd.Series:
    """'EPIC 201238110' -> 201238110 (phase1 strips the catalog prefix)."""
    return pd.to_numeric(series.astype(str).str.extract(r"(\d+)")[0], errors="coerce")


def standardize(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Apply the phase-1 column mapping and unit conventions to each mission."""
    print("[2/7] Standardizing to the phase-1 schema")
    frames = []
    for mission in ("Kepler", "TESS", "K2"):
        source = raw.get(mission)
        # Callers may pass a subset of missions (case 31 scores TESS alone).
        if source is None or source.empty:
            continue
        mapping = COLUMN_MAPPING[mission]
        frame = source[[c for c in mapping if c in source.columns]].rename(
            columns=mapping
        )

        # Candidate identity, kept out of the feature matrix but carried to the CSV.
        if mission == "Kepler":
            frame["candidate_name"] = source["kepler_name"].fillna(source["kepoi_name"])
            frame["nasa_id"] = source["kepid"].astype("string")
            frame["disposition"] = source["koi_disposition"]
        elif mission == "TESS":
            frame["candidate_name"] = "TOI-" + source["toi"].astype("string")
            frame["nasa_id"] = source["tid"].astype("string")
            frame["disposition"] = source["tfopwg_disp"]
        else:
            frame["candidate_name"] = source["pl_name"]
            frame["nasa_id"] = source["epic_hostname"].astype("string")
            frame["disposition"] = source["disposition"]

        # Transit depth: Kepler and TESS report ppm, K2 already reports percent.
        if mission in ("Kepler", "TESS"):
            frame["depth"] = frame["depth"] / 10000.0

        if mission == "K2":
            frame["host_star_id"] = _epic_digits(frame["host_star_id"])
        frame["host_star_id"] = pd.to_numeric(frame["host_star_id"], errors="coerce")

        frame["source_mission"] = mission
        frames.append(frame)
        print(f"  {mission:<8} {len(frame):>6,} candidates")

    merged = pd.concat(frames, ignore_index=True)
    merged = merged[merged["host_star_id"].notna()].reset_index(drop=True)
    print(f"  merged   {merged.shape}")
    return merged


# -------------------------------------------------------------------- enrich


def enrich(candidates: pd.DataFrame) -> pd.DataFrame:
    """phase2_enrich.py: colour indices, system multiplicity, availability flags."""
    print("[3/7] Enriching (phase-2 logic)")
    out = candidates.copy()

    for name, left, right in (
        ("g_minus_r", "g_magnitude", "r_magnitude"),
        ("j_minus_h", "j_magnitude", "h_magnitude"),
        ("h_minus_k", "h_magnitude", "k_magnitude"),
    ):
        if left in out.columns and right in out.columns:
            out[name] = out[left] - out[right]
        else:
            out[name] = np.nan

    out["num_planets_in_system"] = out.groupby("host_star_id")[
        "host_star_id"
    ].transform("size")

    # TTV information is not exposed by these TAP tables; the flag stays unknown
    # and is imputed like any other missing measurement.
    if "ttv_flag" not in out.columns:
        out["ttv_flag"] = np.nan

    for column in AVAILABILITY_BACKED:
        if column not in out.columns:
            out[column] = np.nan
        out[f"{column}_available"] = out[column].notna().astype(int)

    return out


def impute(candidates: pd.DataFrame, training: pd.DataFrame) -> pd.DataFrame:
    """phase3_impute.py, with every median taken from the TRAINING snapshot.

    Taking medians from the candidate pool instead would leak the candidate
    distribution into the scores, so the training frame is the only source.
    """
    print("[4/7] Imputing (training-set medians only -- no candidate leakage)")
    feature_columns = [c for c in training.columns if c != "target"]
    out = candidates.reindex(columns=feature_columns).copy()

    for column in AVAILABILITY_BACKED:
        if column in out.columns:
            out[column] = out[column].fillna(0)

    for column in feature_columns:
        if column in ("host_star_id", "source_mission"):
            continue
        if out[column].isna().any():
            median = training[column].median()
            out[column] = out[column].fillna(0 if pd.isna(median) else median)

    remaining = int(out.isna().sum().sum())
    if remaining:
        raise RuntimeError(f"{remaining} NaNs survived imputation")
    print(f"  imputed  {out.shape}, 0 NaN")
    return out


# ------------------------------------------------------------------ features


def build_features(
    candidates: pd.DataFrame, training: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Run both sides through the same catalog-based feature transforms."""
    print("[5/7] Engineering features")
    candidate_fe = fe.add_system_context_features(
        fe.add_engineered_features(candidates.copy())
    )
    training_fe = fe.add_system_context_features(
        fe.add_engineered_features(training.copy())
    )

    feature_columns = [
        c
        for c in training_fe.columns
        if c not in ID_COLUMNS and training_fe[c].dtype != object
    ]
    missing = [c for c in feature_columns if c not in candidate_fe.columns]
    if missing:
        raise RuntimeError(
            f"candidate frame is missing {len(missing)} features: {missing[:5]}"
        )
    print(
        f"  {len(feature_columns)} features, {len(feature_columns)}/{len(feature_columns)} present on candidates"
    )
    return candidate_fe, training_fe, feature_columns


# --------------------------------------------------------------------- model


def _matrix(frame: pd.DataFrame, columns: list[str], medians: pd.Series | None = None):
    matrix = frame[columns].replace([np.inf, -np.inf], np.nan)
    if medians is None:
        medians = matrix.median()
    return matrix.fillna(medians), medians


def evaluate_and_score(
    training_fe: pd.DataFrame, candidate_fe: pd.DataFrame, feature_columns: list[str]
) -> tuple[float, np.ndarray]:
    """Honest OOF performance of the deployable model, then score candidates.

    The deployable model is catalog-only: the light-curve agents are excluded
    because light curves are not reliably available for open candidates, which
    makes this the realistic deployment configuration. Grouping by host star
    keeps sibling planets out of each other's folds.
    """
    print("[6/7] Deployable model: host-grouped OOF, then scoring")
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

    x_train, medians = _matrix(training_fe, feature_columns)
    y_train = training_fe["target"].astype(int).to_numpy()
    groups = training_fe["host_star_id"].to_numpy()

    model = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.05, random_state=RANDOM_STATE
    )
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(
        model,
        x_train,
        y_train,
        cv=splitter,
        groups=groups,
        method="predict_proba",
        n_jobs=2,
    )[:, 1]
    oof_auc = float(roc_auc_score(y_train, oof))
    print(f"  deployable OOF ROC-AUC: {oof_auc:.4f}")

    model.fit(x_train, y_train)
    x_candidates, _ = _matrix(candidate_fe, feature_columns, medians)
    scores = model.predict_proba(x_candidates)[:, 1]
    print(
        f"  scored {len(scores):,} candidates, range {scores.min():.4f}-{scores.max():.4f}"
    )
    return oof_auc, scores


# ------------------------------------------------------- label staleness check


_DISPOSITION_TO_TARGET = {
    "CONFIRMED": 1,
    "CP": 1,
    "KP": 1,
    "FALSE POSITIVE": 0,
    "FP": 0,
    "FA": 0,
    "REFUTED": 0,
}


def check_label_staleness(
    training: pd.DataFrame, resolved: dict[str, pd.DataFrame], tolerance: float = 0.01
) -> pd.DataFrame:
    """Re-derive every training label from today's catalog and count conflicts.

    Matching is on host star AND orbital period. Host-only matching is wrong:
    a star with several KOIs would compare a training row against a sibling's
    disposition and manufacture a disagreement that does not exist.
    """
    print("[6b] Label-staleness cross-check against the live catalog")
    rows = []
    for mission, frame in resolved.items():
        if mission == "Kepler":
            live = pd.DataFrame(
                {
                    "host_star_id": pd.to_numeric(frame["kepid"], errors="coerce"),
                    "period": pd.to_numeric(frame["koi_period"], errors="coerce"),
                    "disposition": frame["koi_disposition"],
                }
            )
        elif mission == "TESS":
            live = pd.DataFrame(
                {
                    "host_star_id": pd.to_numeric(frame["tid"], errors="coerce"),
                    "period": pd.to_numeric(frame["pl_orbper"], errors="coerce"),
                    "disposition": frame["tfopwg_disp"],
                }
            )
        else:
            live = pd.DataFrame(
                {
                    "host_star_id": _epic_digits(frame["epic_hostname"]),
                    "period": pd.to_numeric(frame["pl_orbper"], errors="coerce"),
                    "disposition": frame["disposition"],
                }
            )
        live["live_target"] = live["disposition"].map(_DISPOSITION_TO_TARGET)
        live = live.dropna(subset=["host_star_id", "period", "live_target"])

        ours = training[training["source_mission"] == mission].reset_index(names="_row")
        merged = ours.merge(
            live, on="host_star_id", how="inner", suffixes=("", "_live")
        )
        close = (merged["period_live"] - merged["period"]).abs() <= tolerance * merged[
            "period"
        ].abs()
        merged = merged[close]

        # One training row can match several live rows (a host with siblings at
        # similar periods). Count rows, not pairs, and call a row conflicting
        # only when no live disposition agrees with our label.
        agrees = merged.assign(_agrees=merged["live_target"] == merged["target"])
        per_row = agrees.groupby("_row")["_agrees"].max()
        matched_rows = int(len(per_row))
        conflicts = int((~per_row.astype(bool)).sum())

        rows.append(
            {
                "mission": mission,
                "training_rows": int(len(ours)),
                "matched_rows": matched_rows,
                "label_conflicts": conflicts,
            }
        )
        print(
            f"  {mission:<8} matched {matched_rows:>6,}/{len(ours):>6,}"
            f"   conflicts: {conflicts}"
        )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- outputs


def build_triage_table(
    standardized: pd.DataFrame,
    scores: np.ndarray,
    snapshot: str,
    training: pd.DataFrame,
) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "source_mission": standardized["source_mission"],
            "candidate_name": standardized["candidate_name"],
            "nasa_id": standardized["nasa_id"],
            "disposition": standardized["disposition"],
            "planet_score": scores,
            "period_days": standardized["period"],
            "planet_radius_re": standardized["planet_radius"],
            "snr": standardized.get("snr"),
        }
    )
    table["in_training_snapshot"] = _flag_training_overlap(table, training)
    table = table.sort_values("planet_score", ascending=False).reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    table["snapshot_date"] = snapshot
    return table


def _flag_training_overlap(table: pd.DataFrame, training: pd.DataFrame) -> pd.Series:
    """Mark candidates that match a training object on host star AND period.

    A handful of objects are expected to trip this, for two distinct reasons,
    and both are worth flagging rather than hiding:

    1. TFOPWG sometimes *reverts* a TESS object from CP/KP/FP back to PC. Our
       training snapshot holds the older resolved label, so the model has seen
       that object -- it is not a blind prediction.
    2. The Kepler catalog can list two KOIs on one star at nearly the same
       period (one confirmed, one still a candidate) -- the same transit signal
       detected twice.

    Either way the score is not fully prospective for those rows, so the column
    flags them so that aggregate figures can exclude them.
    """
    host_ids = pd.to_numeric(table["nasa_id"], errors="coerce")
    flags = pd.Series(False, index=table.index)
    candidates = pd.DataFrame(
        {
            "_row": table.index,
            "host_star_id": host_ids,
            "period": table["period_days"],
        }
    ).dropna(subset=["host_star_id", "period"])

    merged = candidates.merge(
        training[["host_star_id", "period"]],
        on="host_star_id",
        how="inner",
        suffixes=("", "_train"),
    )
    same_object = (merged["period_train"] - merged["period"]).abs() <= 0.01 * merged[
        "period"
    ].abs()
    flags.loc[merged.loc[same_object, "_row"].unique()] = True
    return flags


def make_figure(table: pd.DataFrame, oof_auc: float, snapshot: str) -> Path:
    print("[7/7] Figure")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mission_colors = {"Kepler": "#2b6cb0", "TESS": "#dd6b20", "K2": "#38a169"}
    # Single panel. The former panel (b) ranked the top 15 candidates over a
    # 0.001-wide score range, which magnified differences too small to mean
    # anything; that list is a table, and it is written to
    # prospective_candidate_triage.csv.
    fig, left = plt.subplots(1, 1, figsize=size(9, 5.4))

    bins = np.linspace(0, 1, 21)
    bottom = np.zeros(len(bins) - 1)
    centers = (bins[:-1] + bins[1:]) / 2
    for mission in ("Kepler", "TESS", "K2"):
        counts, _ = np.histogram(
            table.loc[table["source_mission"] == mission, "planet_score"], bins=bins
        )
        left.bar(
            centers,
            counts,
            width=0.045,
            bottom=bottom,
            color=mission_colors[mission],
            label=f"{mission} (n={counts.sum():,})",
        )
        bottom += counts

    left.axvline(
        HIGH_PRIORITY_THRESHOLD, color="#c53030", linestyle="--", linewidth=1.6
    )
    high = int((table["planet_score"] > HIGH_PRIORITY_THRESHOLD).sum())
    left.annotate(
        f"score > {HIGH_PRIORITY_THRESHOLD}\nhigh priority: {high:,}",
        xy=(HIGH_PRIORITY_THRESHOLD, bottom.max() * 0.72),
        xytext=(0.52, bottom.max() * 0.82),
        color="#c53030",
        fontsize=pt(10),
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#c53030"},
    )
    left.set_xlabel("Predicted planet score")
    left.set_ylabel("Open candidates")
    left.set_title(f"Score distribution of {len(table):,} unresolved candidates")
    left.legend(frameon=False, loc="upper center")
    left.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "Prospective triage of unresolved NASA candidates\n"
        f"deployable catalog-only model, host-grouped OOF ROC-AUC = {oof_auc:.4f}; "
        f"catalog snapshot {snapshot}",
        fontsize=pt(11),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    png = FIGURE_DIR / "fig23_prospective_triage.png"
    fig.savefig(png, dpi=DPI, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "fig23_prospective_triage.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {png.relative_to(REPO_ROOT)}")
    return png


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="re-download from NASA")
    parser.add_argument("--skip-staleness", action="store_true")
    parser.add_argument("--no-figure", action="store_true")
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="redraw the figure from the saved results without refitting",
    )
    args = parser.parse_args()
    # Redrawing must not go through training: a rerun would shift numbers that
    # the manuscript quotes and the tests pin, for the sake of a font size.
    if args.figures_only:
        summary = RESULTS / "prospective_summary.json"
        triage = RESULTS / "prospective_candidate_triage.csv"
        if not (summary.exists() and triage.exists()):
            print("no saved results to redraw from -- run without --figures-only")
            return 1
        saved = json.loads(summary.read_text(encoding="utf-8"))
        make_figure(pd.read_csv(triage), saved["deployable_oof_roc_auc"],
                    saved["snapshot_date"])
        return 0


    snapshot = date.today().isoformat()
    training = pd.read_csv(PHASE3, low_memory=False)
    print(f"Training snapshot: {training.shape} from {PHASE3.relative_to(REPO_ROOT)}")

    raw = download_open_candidates(args.refresh)
    standardized = standardize(raw)
    enriched = enrich(standardized)
    imputed = impute(enriched, training)
    candidate_fe, training_fe, feature_columns = build_features(imputed, training)
    oof_auc, scores = evaluate_and_score(training_fe, candidate_fe, feature_columns)

    table = build_triage_table(standardized, scores, snapshot, training)
    triage_path = RESULTS / "prospective_candidate_triage.csv"
    table.to_csv(triage_path, index=False)
    print(f"  wrote {triage_path.relative_to(REPO_ROOT)}")

    staleness_path = RESULTS / "label_staleness_check.csv"
    if args.skip_staleness:
        # Keep the last recorded result rather than blanking it in the summary.
        staleness = pd.read_csv(staleness_path) if staleness_path.exists() else None
    else:
        resolved = download_resolved_dispositions(args.refresh)
        staleness = check_label_staleness(training, resolved)
        staleness.to_csv(staleness_path, index=False)

    if not args.no_figure:
        make_figure(table, oof_auc, snapshot)

    high = table[table["planet_score"] > HIGH_PRIORITY_THRESHOLD]
    summary = {
        "snapshot_date": snapshot,
        "n_features": len(feature_columns),
        "deployable_oof_roc_auc": round(oof_auc, 4),
        "n_candidates": int(len(table)),
        "n_candidates_by_mission": table["source_mission"].value_counts().to_dict(),
        "n_high_priority": int(len(high)),
        "n_high_priority_by_mission": high["source_mission"].value_counts().to_dict(),
        "n_very_high_confidence": int(
            (table["planet_score"] > VERY_HIGH_CONFIDENCE_THRESHOLD).sum()
        ),
        "score_min": round(float(table["planet_score"].min()), 6),
        "score_max": round(float(table["planet_score"].max()), 6),
        "n_in_training_snapshot": int(table["in_training_snapshot"].sum()),
        "in_training_snapshot_names": sorted(
            table.loc[table["in_training_snapshot"], "candidate_name"].astype(str)
        ),
        "label_conflicts_total": (
            None if staleness is None else int(staleness["label_conflicts"].sum())
        ),
    }
    (RESULTS / "prospective_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print("\n" + json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
