#!/usr/bin/env python3
"""Eleven journal figures: methods (1-5) + results (6-11). No literature chart."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from run_registry import reported_results  # noqa: E402
HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
NUM = json.loads((HERE / "numbers.json").read_text())
DPI = 300

NAVY = "#1F4E79"
STEEL = "#5B7C99"
OCHRE = "#B86A1A"
TEAL = "#2A6F6F"
BRICK = "#8B3A3A"
KEP = "#1F4E79"
K2C = "#2A6F6F"
TES = "#8B3A3A"
POOL = "#222222"
ACC = "#1F4E79"
REJ = "#9A9A9A"
INK = "#1A1A1A"
MUTED = "#5A5A5A"


def rc(width: float, height: float):
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 8.5,
        "axes.titlesize": 9.4,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.6,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "mathtext.fontset": "dejavuserif",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    return width, height


def save(fig, name: str) -> Path:
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    print("wrote", path.name)
    return path


def rounded(ax, x, y, w, h, fc, ec, lw=1.05, rad=0.10, z=2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.016,rounding_size={rad}",
        linewidth=lw, facecolor=fc, edgecolor=ec, clip_on=False, zorder=z,
    ))


def accent_card(ax, x, y, w, h, title, lines, fc, ec, fs=7.4, title_fs=8.2, line_h=0.30):
    rounded(ax, x, y, w, h, fc, ec)
    ax.add_patch(Rectangle((x, y), 0.11, h, facecolor=ec, edgecolor="none",
                           zorder=3, clip_on=False))
    pad_l, pad_r = 0.32, 0.18
    cx = x + pad_l + (w - pad_l - pad_r) / 2
    n = 1 + len(lines)
    block = (n - 1) * line_h
    y0 = y + h / 2 + block / 2
    ax.text(cx, y0, title, ha="center", va="center", fontsize=title_fs,
            fontweight="bold", color=INK, zorder=4, clip_on=True)
    for i, line in enumerate(lines, start=1):
        ax.text(cx, y0 - i * line_h, line, ha="center", va="center",
                fontsize=fs, color="#222222", zorder=4, clip_on=True)


def arrow(ax, x1, y1, x2, y2, lw=1.15):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=10, lw=lw,
        color="#333333", shrinkA=1.2, shrinkB=1.2, clip_on=False, zorder=5,
    ))


def chip(ax, x, y, w, h, text, fc, ec, fs=7.6):
    rounded(ax, x, y, w, h, fc, ec, rad=0.12)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold", color=INK, zorder=4, clip_on=True)


def load_scores():
    path = reported_results() / "meta_model_oof_predictions.csv"
    y, mission, score = [], [], []
    with path.open() as fh:
        for row in csv.DictReader(fh):
            y.append(int(row["target"]))
            mission.append(row["source_mission"])
            score.append(float(row["rank_blend_oof"]))
    return np.asarray(y), np.asarray(mission), np.asarray(score)


def roc_curve_np(y, s):
    """ROC points at distinct score thresholds (ties handled as one step)."""
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(np.asarray(y, int), np.asarray(s, float))
    return fpr, tpr


def pr_curve_np(y, s):
    """Precision-recall points at distinct score thresholds (ties handled as one step)."""
    from sklearn.metrics import precision_recall_curve
    prec, rec, _ = precision_recall_curve(np.asarray(y, int), np.asarray(s, float))
    return prec, rec


def load_phase2():
    path = REPO / "processed_data" / "phase2_enriched.csv"
    mission, period = [], []
    avail = {
        "SNR": [], "impact": [], "Rp/Rstar": [], "a/Rstar": [],
        "star density": [], "star mass": [], "metallicity": [], "eccentricity": [],
    }
    keys = [
        ("SNR", "snr_available"),
        ("impact", "impact_parameter_available"),
        ("Rp/Rstar", "rp_rs_ratio_available"),
        ("a/Rstar", "a_rs_ratio_available"),
        ("star density", "star_density_available"),
        ("star mass", "star_mass_available"),
        ("metallicity", "star_metallicity_available"),
        ("eccentricity", "eccentricity_available"),
    ]
    evaluated = set()
    with (reported_results() / "meta_model_oof_predictions.csv").open() as fh:
        for row in csv.DictReader(fh):
            evaluated.add(int(row["row_index"]))
    with path.open() as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            if i not in evaluated:
                continue
            mission.append(row["source_mission"])
            v = row["period"]
            period.append(float(v) if v else float("nan"))
            for name, col in keys:
                avail[name].append(int(float(row[col])))
    return np.asarray(mission), np.asarray(period), avail, keys


def fig01_sample() -> None:
    w, h = rc(7.1, 3.35)
    fig, axes = plt.subplots(1, 2, figsize=(w, h))
    missions = ["Kepler", "K2", "TESS"]
    sample = NUM["sample"]["missions"]
    pos = [sample[m]["n_positive"] for m in missions]
    n = [sample[m]["n"] for m in missions]
    neg = [ni - pi for ni, pi in zip(n, pos)]
    rate = [pi / ni for pi, ni in zip(pos, n)]
    y = np.arange(len(missions))

    ax = axes[0]
    ax.barh(y, pos, color=TEAL, label="Planet")
    ax.barh(y, neg, left=pos, color=BRICK, label="False positive")
    for yi, ni in zip(y, n):
        ax.text(max(ni + 220, 1400), yi, f"{ni:,}", va="center", ha="left",
                fontsize=7.6, color="#333")
    ax.set_yticks(y, missions)
    ax.invert_yaxis()
    ax.set_xlabel("Candidates")
    ax.set_xlim(0, 9400)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("(a) Sample size")

    ax = axes[1]
    ax.barh(y, rate, color=[KEP, K2C, TES])
    ax.axvline(NUM["sample"]["positive_rate"], color="#555", ls="--", lw=0.8)
    for yi, r in zip(y, rate):
        ax.text(r + 0.015, yi, f"{100 * r:.1f}%", va="center", fontsize=7.6)
    ax.set_yticks(y, missions)
    ax.invert_yaxis()
    ax.set_xlabel("Positive rate")
    ax.set_xlim(0, 0.88)
    ax.set_title("(b) Class balance")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig01_sample.png")


def fig02_coverage() -> None:
    mission, period, avail, keys = load_phase2()
    order = ["Kepler", "K2", "TESS"]
    names = [k[0] for k in keys]
    mat = np.zeros((3, len(names)))
    for i, m in enumerate(order):
        mask = mission == m
        for j, name in enumerate(names):
            mat[i, j] = np.mean(np.asarray(avail[name])[mask])

    w, h = rc(7.1, 3.65)
    fig, axes = plt.subplots(1, 2, figsize=(w, h),
                             gridspec_kw={"width_ratios": [1.15, 1.0]})

    ax = axes[0]
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
    ax.set_yticks(range(3), order)
    for i in range(3):
        for j in range(len(names)):
            ax.text(j, i, f"{100 * mat[i, j]:.0f}%", ha="center", va="center",
                    fontsize=6.6, color="#fff" if mat[i, j] > 0.55 else INK)
    ax.set_title("(a) Reported catalog fields")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Availability")

    ax = axes[1]
    colors = {"Kepler": KEP, "K2": K2C, "TESS": TES}
    finite = np.log10(period[np.isfinite(period) & (period > 0)])
    bins = np.linspace(np.floor(finite.min() * 5) / 5, np.ceil(finite.max() * 5) / 5, 32)
    for m in order:
        x = np.log10(period[(mission == m) & ~np.isnan(period)])
        ax.hist(x, bins=bins, density=True, histtype="step", lw=1.6,
                color=colors[m], label=m)
    ax.set_xlabel(r"$\log_{10}$ period (days)")
    ax.set_ylabel("Density")
    ax.set_title("(b) Orbital period")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout(w_pad=1.4)
    save(fig, "fig02_coverage.png")


def fig03_preprocess() -> None:
    w, h = rc(7.2, 5.70)
    fig = plt.figure(figsize=(w, h))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.00], hspace=0.22)
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0.0, 12.6)
    ax.set_ylim(0.0, 3.10)
    ax.axis("off")
    steps = [
        (0.20, "1", "Archives", "KOI, K2, TOI\nrow per candidate"),
        (2.68, "2", "Harmonize", "Shared schema\ndrop CANDIDATE/PC"),
        (5.16, "3", "Masks", "Availability=1\nif the field exists"),
        (7.64, "4", "Impute", "Median (agent fold)\n\u22121 sentinel (meta)"),
        (10.12, "5", "Allow-list", "110 columns\n+5 depth on B"),
    ]
    for x, num, title, body in steps:
        rounded(ax, x, 0.20, 2.28, 2.72, "#F7F9FC", NAVY, rad=0.12)
        cx = x + 1.14
        ax.add_patch(Circle((cx, 2.48), 0.22, facecolor=NAVY, edgecolor="none", zorder=4))
        ax.text(cx, 2.48, num, ha="center", va="center", fontsize=8.2,
                color="white", fontweight="bold", zorder=5)
        ax.text(cx, 1.95, title, ha="center", va="center", fontsize=8.0,
                fontweight="bold", color=NAVY, zorder=4)
        ax.text(cx, 1.05, body, ha="center", va="center", fontsize=6.8,
                color="#222", linespacing=1.35, zorder=4)
    for x1, x2 in ((2.48, 2.68), (4.96, 5.16), (7.44, 7.64), (9.92, 10.12)):
        arrow(ax, x1, 1.56, x2, 1.56, lw=1.0)

    axb = fig.add_subplot(gs[1])
    layers = [
        ("Raw catalog + masks", 40, NAVY),
        ("Engineered catalog", 33, STEEL),
        ("System context", 18, TEAL),
        ("Domain evidence", 3, OCHRE),
        ("Agent OOF probabilities", 8, BRICK),
        ("Agent OOF evidence", 8, "#6B4C7A"),
        ("Depth extras (Branch B only)", 5, REJ),
    ]
    y = np.arange(len(layers))
    axb.barh(y, [r[1] for r in layers], color=[r[2] for r in layers], height=0.72)
    axb.set_yticks(y, [r[0] for r in layers])
    axb.invert_yaxis()
    for yi, v in zip(y, [r[1] for r in layers]):
        axb.text(v + 0.5, yi, str(v), va="center", fontsize=7.6, color="#333")
    axb.set_xlim(0, 48)
    axb.set_xlabel("Columns")
    # Span panel (a) across the full figure width (bar panel incl. its tick labels)
    # and center both panel titles on that width, in the same style.
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    tb = inv.transform(axb.get_tightbbox(fig.canvas.get_renderer()))
    x0, x1 = tb[0][0], tb[1][0]
    pa, pb = ax.get_position(), axb.get_position()
    ax.set_position([x0, pa.y0, x1 - x0, pa.height])
    ax.set_title("(a) Catalog processing")
    axb.set_title("(b) After processing: feature stack  (Branch A = 110; Branch B adds last row)",
                  x=((x0 + x1) / 2 - pb.x0) / pb.width)
    save(fig, "fig03_preprocess.png")


def fig04_architecture() -> None:
    w, h = rc(7.2, 6.05)
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0.0, 12.6)
    ax.set_ylim(0.0, 10.15)
    ax.axis("off")
    ax.text(0.30, 9.78, "Catalog-only scoring architecture", fontsize=11.2,
            fontweight="bold", color=NAVY)
    ax.text(12.30, 9.78, "No light curves, pixels, or disposition flags",
            fontsize=7.1, color=MUTED, ha="right", style="italic")

    chip(ax, 0.30, 8.55, 2.35, 0.85, "KOI", "#E8EEF4", NAVY, fs=8.4)
    chip(ax, 2.80, 8.55, 2.35, 0.85, "K2", "#E8EEF4", NAVY, fs=8.4)
    chip(ax, 5.30, 8.55, 2.35, 0.85, "TOI", "#E8EEF4", NAVY, fs=8.4)
    arrow(ax, 7.65, 8.97, 8.35, 8.97)
    smp = NUM["sample"]
    accent_card(ax, 8.40, 8.30, 3.90, 1.35, f"{smp['n']:,} labeled rows",
                [f"{smp['n_physical_host_groups']:,} physical host groups",
                 f"{smp['n_hosts']:,} mission-native host IDs"],
                "#E8EEF4", NAVY, fs=7.0, title_fs=8.3, line_h=0.30)

    arrow(ax, 6.30, 8.30, 6.30, 7.78)
    accent_card(ax, 0.30, 6.35, 12.00, 1.35, "110-column tabular matrix",
                ["40 raw + 33 engineered + 18 system + 3 domain + 16 agent-derived features"],
                "#DCE7F3", NAVY, fs=7.5, title_fs=8.6, line_h=0.34)

    arrow(ax, 3.20, 6.35, 3.20, 5.78)
    arrow(ax, 9.40, 6.35, 9.40, 5.78)
    accent_card(ax, 0.30, 3.55, 5.70, 2.15, "Branch A",
                ["four-model mean on 110 columns",
                 "LightGBM  ·  XGBoost  ·  CatBoost  ·  ExtraTrees",
                 r"$A=(p_{\mathrm{LGB}}+p_{\mathrm{XGB}}+p_{\mathrm{CB}}+p_{\mathrm{ET}})/4$"],
                "#F6E6D0", OCHRE, fs=7.2, title_fs=8.8, line_h=0.36)
    accent_card(ax, 6.60, 3.55, 5.70, 2.15, "Branch B",
                ["LightGBM on 115 columns",
                 "five depth-derived residuals",
                 "weight 5 on inner-OOF hard FNs"],
                "#D9EBE6", TEAL, fs=7.2, title_fs=8.8, line_h=0.36)

    arrow(ax, 3.20, 3.55, 3.20, 2.95)
    arrow(ax, 9.40, 3.55, 9.40, 2.95)
    accent_card(ax, 1.55, 1.40, 9.50, 1.45, "Percentile-rank blend",
                [r"$z^{(s)}=\frac{1}{2}\,\mathrm{rank}(A^{(s)})+\frac{1}{2}\,\mathrm{rank}(B^{(s)})$",
                 r"$\bar{z}=\frac{1}{8}\sum_{s\in\mathcal{S}} z^{(s)}$"],
                "#F3E0E0", BRICK, fs=8.0, title_fs=8.6, line_h=0.36)

    rounded(ax, 0.30, 0.18, 12.00, 0.95, "#F4F4F4", "#B8B8B8", lw=0.9)
    ax.text(6.30, 0.78, "16 agent columns rebuilt inside every outer training partition (nested; physical-host folds)",
            ha="center", va="center", fontsize=7.5, color=INK, zorder=4)
    ax.text(6.30, 0.44, r"Seeds $\mathcal{S}=\{7,\,42,\,101,\,314,\,555,\,1337,\,2023,\,2024\}$",
            ha="center", va="center", fontsize=7.3, color="#333", zorder=4)
    save(fig, "fig04_architecture.png")


def fig05_protocol() -> None:
    w, h = rc(7.2, 5.05)
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0.0, 12.6)
    ax.set_ylim(0.0, 7.75)
    ax.axis("off")
    ax.text(0.30, 7.45, "Nested physically host-grouped validation", fontsize=11.0,
            fontweight="bold", color=NAVY)
    ax.text(0.30, 7.10, "Test physical hosts never enter agent or meta training",
            fontsize=7.0, color=MUTED, style="italic")

    steps = [
        (0.25, "1", "Outer split", "GroupKFold(5)\non physical_host\ngroup_id"),
        (3.40, "2", "Nested agents", "Inner OOF on\nouter-train hosts;\nrefit → outer-test"),
        (6.55, "3", "Fit branches", "Branch A mean\nBranch B + hard-FN\n(inner GKFold 3)"),
        (9.70, "4", "Score OOF", "Once per seed on\nouter-test hosts;\n8 seeds → mean"),
    ]
    for x, num, title, body in steps:
        rounded(ax, x, 3.55, 2.70, 3.20, "#F7F9FC", NAVY, rad=0.12)
        cx = x + 1.35
        circ = Circle((cx, 6.35), 0.24, facecolor=NAVY, edgecolor="none", zorder=4)
        ax.add_patch(circ)
        ax.text(cx, 6.35, num, ha="center", va="center", fontsize=8.4,
                color="white", fontweight="bold", zorder=5)
        ax.text(cx, 5.82, title, ha="center", va="center", fontsize=8.3,
                fontweight="bold", color=NAVY, zorder=4)
        ax.text(cx, 4.75, body, ha="center", va="center", fontsize=7.2,
                color="#222", linespacing=1.45, zorder=4)
    for x1, x2 in ((2.95, 3.40), (6.10, 6.55), (9.25, 9.70)):
        arrow(ax, x1, 5.15, x2, 5.15)

    rounded(ax, 0.30, 0.25, 12.00, 2.95, "#FBF7F0", OCHRE, rad=0.12)
    ax.text(6.30, 2.80, "Confirmation rule (eight seeds)", ha="center", fontsize=8.4,
            fontweight="bold", color=OCHRE)
    ax.text(6.30, 2.25, "Selection seeds  {42, 1337, 2023}     Confirmation seeds  {7, 101, 314, 555, 2024}",
            ha="center", fontsize=7.2, color=INK)
    ax.text(6.30, 1.65,
            f"Same {NUM['sample']['n']:,} candidates / "
            f"{NUM['sample']['n_physical_host_groups']:,} physical host groups;\n"
            "seeds are independent RNG draws, not a new sample",
            ha="center", fontsize=7.1, color=INK, linespacing=1.35)
    ax.text(6.30, 0.95, r"Accept if paired $\Delta$ R@P0.99 vs LightGBM $> 2\,\mathrm{SE}$ and PR/ROC also move.",
            ha="center", fontsize=7.2, color="#333")
    save(fig, "fig05_protocol.png")


def fig06_roc_pr() -> None:
    y, mission, score = load_scores()
    w, h = rc(7.1, 3.55)
    fig, axes = plt.subplots(1, 2, figsize=(w, h))
    # Color + linestyle so curves remain separable in grayscale / CVD print.
    series = [
        ("Pooled", np.ones(len(y), dtype=bool), POOL, 1.9, "-"),
        ("Kepler", mission == "Kepler", KEP, 1.4, "--"),
        ("K2", mission == "K2", K2C, 1.4, "-."),
        ("TESS", mission == "TESS", TES, 1.4, ":"),
    ]
    ax = axes[0]
    for lab, mask, c, lw, ls in series:
        fpr, tpr = roc_curve_np(y[mask], score[mask])
        roc = NUM["mean_vector"]["rank_blend_v3"]["ALL" if lab == "Pooled" else lab]["roc_auc"]
        ax.plot(fpr, tpr, color=c, lw=lw, ls=ls, label=f"{lab}  {roc:.4f}")
    ax.plot([0, 1], [0, 1], color="#BBBBBB", ls="--", lw=0.7)
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.set_title("ROC")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="lower right")

    ax = axes[1]
    for lab, mask, c, lw, ls in series:
        prec, rec = pr_curve_np(y[mask], score[mask])
        ap = NUM["mean_vector"]["rank_blend_v3"]["ALL" if lab == "Pooled" else lab]["pr_auc"]
        ax.plot(rec, prec, color=c, lw=lw, ls=ls, label=f"{lab}  {ap:.4f}")
    ax.axhline(0.99, color="#777777", ls=":", lw=0.8)
    ax.axhline(0.98, color="#777777", ls="--", lw=0.7)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall")
    ax.set_xlim(0, 1)
    ax.set_ylim(0.40, 1.02)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig06_roc_pr.png")


def fig07_operating() -> None:
    """TP/FP counts at the pooled P=0.99 operating point (headline result)."""
    mv = NUM["mean_vector"]["rank_blend_v3"]
    labels = ["Pooled", "Kepler", "K2", "TESS"]
    scopes = ["ALL", "Kepler", "K2", "TESS"]
    tp = [mv[s]["p99_tp"] for s in scopes]
    fp = [mv[s]["p99_fp"] for s in scopes]
    w, h = rc(7.1, 3.55)
    fig, axes = plt.subplots(1, 2, figsize=(w, h))

    ax = axes[0]
    x = np.arange(len(labels))
    width = 0.36
    b1 = ax.bar(x - width / 2, tp, width, color=NAVY, label="True positives")
    b2 = ax.bar(x + width / 2, fp, width, color=BRICK, label="False positives")
    b2[3].set_hatch("///")
    b2[3].set_edgecolor("white")
    for bar in list(b1) + list(b2):
        hgt = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, hgt + max(40, 0.02 * max(tp)),
                f"{int(hgt)}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Count")
    ax.set_ylim(0, 3100)
    ax.set_title(r"(a) Counts at $P\geq 0.99$")
    ax.legend(frameon=False, loc="upper right")

    ax = axes[1]
    # recovered planets / total planets
    n_pos = [NUM["sample"]["n_positive"]] + [NUM["sample"]["missions"][m]["n_positive"]
                                             for m in ("Kepler", "K2", "TESS")]
    frac = [t / n for t, n in zip(tp, n_pos)]
    cols = [POOL, KEP, K2C, TES]
    bars = ax.bar(x, frac, color=cols, width=0.62)
    bars[3].set_hatch("///")
    bars[3].set_edgecolor("white")
    for xi, f, t, n in zip(x, frac, tp, n_pos):
        ax.text(xi, f + 0.03, f"{t}/{n}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Planet recovery")
    ax.set_ylim(0, 1.15)
    ax.set_title(r"(b) Fraction of planets recovered")
    fig.tight_layout(w_pad=1.8)
    save(fig, "fig07_operating.png")


def fig08_tess_ceiling() -> None:
    scopes = ["ALL", "Kepler", "K2", "TESS"]
    labels = ["Pooled", "Kepler", "K2", "TESS"]
    mv = NUM["mean_vector"]["rank_blend_v3"]
    paired = NUM["paired_v3_vs_v2"]
    w, h = rc(7.1, 3.55)
    fig, axes = plt.subplots(1, 2, figsize=(w, h))

    ax = axes[0]
    r98 = [mv[s]["recall_at_p980"] for s in scopes]
    r99 = [mv[s]["recall_at_p990"] for s in scopes]
    x = np.arange(len(scopes))
    width = 0.36
    b98 = ax.bar(x - width / 2, r98, width, color=NAVY, label=r"R@P$\,\geq\,$0.98")
    b99 = ax.bar(x + width / 2, r99, width, color=BRICK, label=r"R@P$\,\geq\,$0.99")
    b99[3].set_hatch("///")
    b99[3].set_edgecolor("white")
    b99[3].set_linewidth(0.4)
    for bars in (b98, b99):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.025,
                    f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Recall")
    ax.set_ylim(0.0, 1.28)
    ax.set_title("(a) Rank blend")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.8)

    ax = axes[1]
    d98 = [paired[s]["recall_at_p980"]["mean"] for s in scopes]
    d99 = [paired[s]["recall_at_p990"]["mean"] for s in scopes]
    e98 = [paired[s]["recall_at_p980"]["two_se"] for s in scopes]
    e99 = [paired[s]["recall_at_p990"]["two_se"] for s in scopes]
    y = np.arange(len(labels))
    ax.barh(y + 0.18, d98, 0.32, xerr=e98, color=NAVY, ecolor="#333",
            capsize=2.0, label=r"$\Delta$ R@P0.98")
    ax.barh(y - 0.18, d99, 0.32, xerr=e99, color=BRICK, ecolor="#333",
            capsize=2.0, label=r"$\Delta$ R@P0.99")
    ax.axvline(0, color="#222", lw=0.8)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Paired vs LightGBM")
    lo = min(min(a - b for a, b in zip(d98, e98)), min(a - b for a, b in zip(d99, e99)))
    hi = max(max(a + b for a, b in zip(d98, e98)), max(a + b for a, b in zip(d99, e99)))
    ax.set_xlim(min(-0.01, lo - 0.005), hi + 0.012)
    ax.set_title(r"(b) Eight-seed paired $\Delta$")
    ax.legend(frameon=False, loc="upper right", fontsize=6.8)
    fig.tight_layout(w_pad=1.8)
    save(fig, "fig08_tess_ceiling.png")


def fig09_leakage() -> None:
    labels = [
        "Flat 40\nno flags",
        "Flat 44\nwith flags",
        "Agent stack 110\nno flags",
        "Agent stack 114\nwith flags",
    ]
    values = {(row["scope"], row["architecture"], row["arm"]): float(row["recall_at_p99"])
              for row in NUM["flag_ablation"]}

    def recall(scope):
        return [values[scope, architecture, arm]
                for architecture in ("flat_baseline", "agent_stack")
                for arm in ("without_flags", "with_flags")]

    pooled, kepler, tess = (recall(scope) for scope in ("ALL", "Kepler", "TESS"))
    w, h = rc(7.1, 3.55)
    fig, ax = plt.subplots(figsize=(w, h))
    x = np.arange(len(labels))
    width = 0.27
    groups = [
        ax.bar(x - width, pooled, width, color=POOL, label="Pooled"),
        ax.bar(x, kepler, width, color=KEP, label="Kepler"),
        ax.bar(x + width, tess, width, color=TES, label="TESS"),
    ]
    for group in groups:
        group[1].set_hatch("///")
        group[1].set_edgecolor("white")
        group[3].set_hatch("///")
        group[3].set_edgecolor("white")
    ax.set_xticks(x, labels)
    ax.set_ylabel("R@P0.99")
    ax.set_ylim(0, 1.12)
    ax.set_title("Leakage sensitivity on the physical-host outer folds (one seed)", fontsize=8.5,
                 color=MUTED, loc="left", pad=6)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    save(fig, "fig09_leakage.png")


def fig10_ablation() -> None:
    rows = [
        ("Hard-FN weights", "C1_hardfn", False),
        ("Class weight 1.5", "C2_posw", False),
        ("Depth features", "C3_depth", False),
        ("Four-model mean", "C4_blend", True),
        ("Tuned LightGBM", "C5_tuned", False),
        ("Depth + hard-FN", "C3C1", True),
        ("Depth + tuned", "C3C5", False),
        ("Hard-FN + tuned", "C1C5", False),
        ("Rank blend", None, True),
    ]
    w, h = rc(7.1, 3.85)
    fig, ax = plt.subplots(figsize=(w, h))
    names, deltas, colors = [], [], []
    for label, key, keep in rows:
        names.append(label)
        if key is None:
            d = NUM["paired_v3_vs_v2"]["ALL"]["recall_at_p990"]["mean"]
        else:
            d = NUM["w9_variants"][key]["paired_r99"]["ALL"]["paired_mean"]
        deltas.append(d)
        colors.append(ACC if keep and d > 0 else REJ)
    y = np.arange(len(names))
    ax.barh(y, deltas, color=colors, height=0.66, edgecolor="none")
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.axvline(0, color="#222222", lw=0.8)
    ax.set_xlabel(r"Paired $\Delta$ R@P0.99 versus single LightGBM baseline")
    ax.set_xlim(min(-0.01, min(deltas) - 0.012), max(deltas) + 0.016)
    for yi, d in zip(y, deltas):
        offset = 0.0022 if d >= 0 else -0.0022
        ax.text(d + offset, yi, f"{d:+.3f}" if abs(d) >= 0.001 else f"{d:+.4f}",
                ha="left" if d >= 0 else "right", va="center", fontsize=7.4)
    save(fig, "fig10_ablation.png")


def fig11_branch() -> None:
    names = ["Single\nLightGBM", "Four-model\nmean (A)", "Depth +\nhard-FN (B)", "Rank\nblend"]
    models = [NUM["mean_vector"][key] for key in ("baseline_v2", "C4_blend", "C3C1", "rank_blend_v3")]
    kep = [model["Kepler"]["recall_at_p990"] for model in models]
    tes98 = [model["TESS"]["recall_at_p980"] for model in models]
    tes99 = [model["TESS"]["recall_at_p990"] for model in models]
    w, h = rc(7.1, 3.55)
    fig, ax = plt.subplots(figsize=(w, h))
    x = np.arange(len(names))
    width = 0.26
    ax.bar(x - width, kep, width, color=KEP, label="Kepler R@P0.99")
    ax.bar(x, tes98, width, color=TES, label="TESS R@P0.98")
    b99 = ax.bar(x + width, tes99, width, color="#C4A484", label="TESS R@P0.99")
    for i, model in enumerate(models):
        if model["TESS"]["p99_fp"] <= 3:
            b99[i].set_hatch("///")
            b99[i].set_edgecolor("white")
    ax.set_xticks(x, names)
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 0.78)
    ax.legend(frameon=False, loc="upper right", ncol=3)
    save(fig, "fig11_branch.png")


def main() -> None:
    if FIG.exists():
        for old in FIG.glob("fig*.png"):
            old.unlink()
    fig01_sample()
    fig02_coverage()
    fig03_preprocess()
    fig04_architecture()
    fig05_protocol()
    fig06_roc_pr()
    fig07_operating()
    fig08_tess_ceiling()
    fig09_leakage()
    fig10_ablation()
    fig11_branch()


if __name__ == "__main__":
    main()
