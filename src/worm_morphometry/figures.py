"""Shipped figure builders, moved verbatim from the original analysis scripts."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "worm-morphometry"

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Ellipse, Patch
import numpy as np
import pandas as pd
from scipy import stats

from .arm import plate_25x_layout
from .config import FIGURES_DIR, control_conditions, dpy_strain_pairs
from .statistics import holm, kruskal, mannwhitney

COL_EV = "#4c78a8"
COL_DPY = "#d95f02"
_SVG_RC = {"svg.hashsalt": "worm-morphometry"}


def _out_dir(out_dir: Path | str | None) -> Path:
    path = Path(out_dir) if out_dir is not None else FIGURES_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def _draw_cov_ellipse(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    color: str,
    n_std: float = 1.5,
) -> None:
    if len(x) < 4:
        return
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * n_std * np.sqrt(np.maximum(vals, 1e-9))
    ell = Ellipse(
        xy=(float(np.mean(x)), float(np.mean(y))),
        width=float(w),
        height=float(h),
        angle=float(theta),
        facecolor=color,
        alpha=0.14,
        edgecolor=color,
        linewidth=1.4,
        linestyle="-",
    )
    ax.add_patch(ell)


def _p_label(p: float) -> str:
    if p < 1e-3:
        return f"*** (p={p:.1e})"
    if p < 1e-2:
        return f"** (p={p:.4f})"
    if p < 0.05:
        return f"* (p={p:.3f})"
    return f"ns (p={p:.2f})"


def _stars(p: float) -> str:
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def figure_body_length_gallery(
    df: pd.DataFrame,
    out_dir: Path | str | None = None,
) -> list[Path]:
    """2-panel gallery figure on all blinded-QC 2.5x worms (was 07_make_final_dpy_figure)."""
    dest = _out_dir(out_dir)
    order, meta, pair_tuples = plate_25x_layout(ev_label="EV")
    pal = {"control": "#4c78a8", "spec_ctrl": "#8c8c8c", "dpy": "#d95f02"}

    pairs = [(a, b) for a, b, _ in pair_tuples]
    groups = [
        df.loc[df["condition"] == c, "width_length_ratio"].values
        for c in order
        if (df["condition"] == c).sum() >= 3
    ]
    kw_h, kw_p = kruskal(groups)

    p_raws = [
        mannwhitney(
            df.loc[df["condition"] == a, "width_length_ratio"].values,
            df.loc[df["condition"] == b, "width_length_ratio"].values,
        )[1]
        for a, b in pairs
    ]
    p_holm = holm(p_raws)
    p_map = {pairs[i]: float(p_holm[i]) for i in range(len(pairs))}

    rc = {
        **_SVG_RC,
        "font.family": "DejaVu Sans",
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
    }
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(12.0, 8.6))
        gs = GridSpec(2, 3, height_ratios=[1.05, 1.0], hspace=0.36, wspace=0.18)

        # --- Panel A: Width:Length distributions across all 2.5x conditions ---
        axA = fig.add_subplot(gs[0, :])
        xpos: dict[str, float] = {}
        x_cur = 0.0
        prev_strain = None
        for c in order:
            st = meta[c][0]
            if prev_strain is not None:
                x_cur += 0.95 if st == prev_strain else 1.5
            xpos[c] = round(x_cur, 4)
            prev_strain = st
        rng = np.random.default_rng(7)

        for c in order:
            vals = df.loc[df["condition"] == c, "width_length_ratio"].values
            x = xpos[c]
            col = pal[meta[c][2]]
            axA.boxplot(
                [vals],
                positions=[x],
                widths=0.52,
                showfliers=False,
                patch_artist=True,
                boxprops=dict(facecolor=col, alpha=0.30, edgecolor=col, linewidth=1.3),
                medianprops=dict(color="#111111", linewidth=2.0),
                whiskerprops=dict(color=col, linewidth=1.2),
                capprops=dict(color=col, linewidth=1.2),
            )
            axA.scatter(
                x + rng.normal(0, 0.09, size=len(vals)),
                vals,
                s=22,
                alpha=0.72,
                color=col,
                edgecolors="white",
                linewidths=0.3,
                zorder=3,
            )

        y_max = float(df["width_length_ratio"].max())
        for _, b, a in dpy_strain_pairs():
            y_bump = 0.008
            x1, x2 = xpos[b], xpos[a]
            y_top = (
                max(
                    float(df.loc[df["condition"].isin([a, b]), "width_length_ratio"].max()),
                    0.125,
                )
                + y_bump
            )
            h = 0.0045
            axA.plot(
                [x1, x1, x2, x2],
                [y_top, y_top + h, y_top + h, y_top],
                color="#333333",
                lw=1.1,
            )
            p = p_map[(a, b)]
            axA.text(
                (x1 + x2) / 2,
                y_top + h * 1.25,
                _p_label(p),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold" if p < 0.05 else "normal",
                color="#222222",
            )

        axA.set_xticks([xpos[c] for c in order])
        axA.set_xticklabels(
            [f"{meta[c][1]}\n({c}, n={int((df['condition'] == c).sum())})" for c in order],
            fontsize=8.8,
        )

        for st in dict.fromkeys(meta[c][0] for c in order):
            conds = [c for c in order if meta[c][0] == st]
            xc = float(np.mean([xpos[c] for c in conds]))
            has_ctrl = any(meta[c][2] == "control" for c in conds)
            label = f"{st} (wild type)" if st == "N2" else (st if has_ctrl else f"{st}*")
            axA.text(
                xc,
                -0.18,
                label,
                transform=axA.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=9.8,
                fontweight="bold",
                color="#222222",
            )

        axA.set_ylabel("Width : length ratio\n(central midbody / geodesic length)", fontsize=10)
        axA.set_ylim(0.035, y_max + 0.032)
        axA.set_title(
            f"A. Stage-robust dumpy metric across strains (2.5x, n={len(df)} blinded-QC animals; Kruskal-Wallis H={kw_h:.1f}, p={kw_p:.2e})",
            loc="left",
            fontsize=10.5,
            fontweight="bold",
            pad=10,
        )
        axA.spines["top"].set_visible(False)
        axA.spines["right"].set_visible(False)
        axA.grid(axis="y", alpha=0.25, linestyle="--")

        # --- Panel B: 3 side-by-side 2D Width vs Length scatter facets ---
        facet_style = {
            "control": ("EV (L4440)", "#4c78a8", "o"),
            "spec_ctrl": ("GFP", "#8c8c8c", "^"),
            "dpy": ("dpy-5", "#d95f02", "s"),
        }
        facets = [
            (
                f"{st} (wild type)" if st == "N2" else st,
                [(c, *facet_style[meta[c][2]]) for c in order if meta[c][0] == st],
            )
            for st, _, _ in dpy_strain_pairs()
        ]

        ev_all = df[df["condition"].isin(control_conditions())]
        ev_slope = float(ev_all["width_length_ratio"].median())
        xmax = float(df["length_um"].max()) * 1.06
        ymax = float(df["width_um"].max()) * 1.10
        xs = np.linspace(40, xmax, 100)

        for j, (st_title, series) in enumerate(facets):
            ax = fig.add_subplot(gs[1, j])
            ax.plot(
                xs,
                ev_slope * xs,
                ":",
                color="#666666",
                lw=1.1,
                alpha=0.75,
                label=f"EV median slope ({ev_slope:.3f})" if j == 0 else None,
            )
            for cond, lbl, col, mk in series:
                sub = df[df["condition"] == cond]
                x, y = sub["length_um"].values, sub["width_um"].values
                _draw_cov_ellipse(ax, x, y, col, n_std=1.5)
                ax.scatter(
                    x,
                    y,
                    c=col,
                    marker=mk,
                    s=36,
                    alpha=0.80,
                    edgecolors="white",
                    linewidths=0.4,
                    label=f"{lbl} (n={len(sub)})",
                    zorder=3,
                )
            ax.set_title(st_title, fontsize=10.5, fontweight="bold")
            ax.set_xlim(45, xmax)
            ax.set_ylim(5, ymax)
            ax.set_xlabel("Geodesic length (um, derived 2.5x)", fontsize=9.2)
            if j == 0:
                ax.set_ylabel("Central width (um)", fontsize=9.8)
            else:
                ax.set_yticklabels([])
            ax.grid(alpha=0.22, linestyle="--")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(loc="lower right", fontsize=8, framealpha=0.9)

        fig.text(
            0.06,
            0.455,
            "B. 2D morphometry (Width vs Length; 1.5-SD covariance ellipses show EV vs dpy-5 demixing in Strain A only)",
            fontsize=10.5,
            fontweight="bold",
        )

        out_png = dest / "fig_dpy_final.png"
        out_svg = dest / "fig_dpy_final.svg"
        fig.savefig(out_png, dpi=300, bbox_inches="tight")
        fig.savefig(out_svg, bbox_inches="tight", metadata={"Date": None})
        plt.close(fig)

    return [out_png, out_svg]


def figure_body_length_clean(
    df: pd.DataFrame,
    p_holm: Sequence[float] | None = None,
    out_dir: Path | str | None = None,
) -> list[Path]:
    """Minimal 2-panel EV vs dpy-5 figure across N2, Strain A, Strain B (was 08_make_clean_dpy_figure)."""
    dest = _out_dir(out_dir)
    strains = dpy_strain_pairs()

    if p_holm is None:
        p_raws = [
            mannwhitney(
                df.loc[df["condition"] == c_dpy, "width_length_ratio"].values,
                df.loc[df["condition"] == c_ev, "width_length_ratio"].values,
            )[1]
            for _, c_ev, c_dpy in strains
        ]
        p_holm_arr = holm(p_raws)
    else:
        p_holm_arr = np.asarray(p_holm, dtype=np.float64)

    rc = {
        **_SVG_RC,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.linewidth": 1.0,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
    }
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(10.5, 7.6), facecolor="white")
        gs = GridSpec(2, 3, height_ratios=[1.05, 1.0], hspace=0.42, wspace=0.16)

        axA = fig.add_subplot(gs[0, :])
        rng = np.random.default_rng(7)
        xticks, xlabels = [], []

        for s_idx, (st, c_ev, c_dpy) in enumerate(strains):
            x_ev = s_idx * 2.4
            x_dpy = x_ev + 0.85
            for x, cond, col, lbl in [(x_ev, c_ev, COL_EV, "EV"), (x_dpy, c_dpy, COL_DPY, "dpy-5")]:
                vals = df.loc[df["condition"] == cond, "width_length_ratio"].values
                axA.boxplot(
                    [vals],
                    positions=[x],
                    widths=0.50,
                    showfliers=False,
                    patch_artist=True,
                    boxprops=dict(facecolor=col, alpha=0.25, edgecolor=col, linewidth=1.3),
                    medianprops=dict(color="#111111", linewidth=2.0),
                    whiskerprops=dict(color=col, linewidth=1.2),
                    capprops=dict(color=col, linewidth=1.2),
                )
                axA.scatter(
                    x + rng.normal(0, 0.08, size=len(vals)),
                    vals,
                    s=24,
                    alpha=0.78,
                    color=col,
                    edgecolors="white",
                    linewidths=0.35,
                    zorder=3,
                )
                xticks.append(x)
                xlabels.append(lbl)

            y_top = (
                max(
                    float(df.loc[df["condition"].isin([c_ev, c_dpy]), "width_length_ratio"].max()),
                    0.125,
                )
                + 0.008
            )
            h = 0.0045
            axA.plot(
                [x_ev, x_ev, x_dpy, x_dpy],
                [y_top, y_top + h, y_top + h, y_top],
                color="#222222",
                lw=1.1,
            )
            ph = float(p_holm_arr[s_idx])
            axA.text(
                (x_ev + x_dpy) / 2,
                y_top + h * 1.2,
                _stars(ph),
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold" if ph < 0.05 else "normal",
                color="#222222",
            )
            axA.text(
                (x_ev + x_dpy) / 2,
                -0.15,
                st,
                transform=axA.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=10.5,
                fontweight="bold",
                color="#111111",
            )

        axA.set_xticks(xticks)
        axA.set_xticklabels(xlabels, fontsize=9.5)
        axA.set_ylabel("Width/length ratio", fontsize=10.5)
        axA.set_ylim(0.035, float(df["width_length_ratio"].max()) + 0.032)
        axA.set_title("Width/length ratio", loc="left", fontsize=11.5, fontweight="bold", pad=10)
        axA.spines["top"].set_visible(False)
        axA.spines["right"].set_visible(False)

        ev_slope = float(
            df.loc[df["condition"].isin(control_conditions()), "width_length_ratio"].median()
        )
        xmax = float(df["length_um"].max()) * 1.06
        xs = np.linspace(45, xmax, 100)

        for j, (st, c_ev, c_dpy) in enumerate(strains):
            ax = fig.add_subplot(gs[1, j])
            ax.plot(xs, ev_slope * xs, ":", color="#888888", lw=1.0, alpha=0.8)
            for cond, col, mk, lbl in [(c_ev, COL_EV, "o", "EV"), (c_dpy, COL_DPY, "s", "dpy-5")]:
                sub = df[df["condition"] == cond]
                ax.scatter(
                    sub["length_um"],
                    sub["width_um"],
                    c=col,
                    marker=mk,
                    s=36,
                    alpha=0.82,
                    edgecolors="white",
                    linewidths=0.4,
                    label=lbl,
                    zorder=3,
                )
            ax.set_title(st, fontsize=11, fontweight="bold", pad=6)
            ax.set_xlim(50, 250)
            ax.set_ylim(4, 18)
            ax.set_xlabel("Length (µm)", fontsize=10)
            if j == 0:
                ax.set_ylabel("Width (µm)", fontsize=10.5)
            else:
                ax.set_yticklabels([])
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if j == 2:
                ax.legend(loc="lower right", frameon=False, fontsize=9.5)

        out_png = dest / "fig_dpy_clean.png"
        out_svg = dest / "fig_dpy_clean.svg"
        fig.savefig(out_png, dpi=300, bbox_inches="tight")
        fig.savefig(out_svg, bbox_inches="tight", metadata={"Date": None})
        plt.close(fig)

    return [out_png, out_svg]


def figure_cho2021_comparison(
    df: pd.DataFrame,
    p_holm: Sequence[float] | None = None,
    out_dir: Path | str | None = None,
) -> list[Path]:
    """2-panel Cho et al. (2021) BL/BW D (%) figure (was 09_make_cho2021_figure)."""
    dest = _out_dir(out_dir)
    strains = dpy_strain_pairs()

    work = df.copy()
    if "bl_bw" not in work.columns:
        work["bl_bw"] = work["length_px"] / work["width_px"]
    if "bl_bw_d" not in work.columns:
        work["bl_bw_d"] = np.nan
        for _, c_ev, c_dpy in strains:
            ev_med = work.loc[work["condition"] == c_ev, "bl_bw"].median()
            mask = work["condition"].isin([c_ev, c_dpy])
            work.loc[mask, "bl_bw_d"] = 100.0 * (work.loc[mask, "bl_bw"] - ev_med) / ev_med

    if p_holm is None:
        p_raws = [
            mannwhitney(
                work.loc[work["condition"] == c_dpy, "bl_bw_d"].values,
                work.loc[work["condition"] == c_ev, "bl_bw_d"].values,
            )[1]
            for _, c_ev, c_dpy in strains
        ]
        p_holm_arr = holm(p_raws)
    else:
        p_holm_arr = np.asarray(p_holm, dtype=np.float64)

    rc = {
        **_SVG_RC,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.linewidth": 1.0,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
    }
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(10.5, 7.6), facecolor="white")
        gs = GridSpec(2, 3, height_ratios=[1.05, 1.0], hspace=0.42, wspace=0.16)

        axA = fig.add_subplot(gs[0, :])
        axA.axhline(0, color="#999999", lw=0.9, ls=":", zorder=0)
        axA.axhline(-25, color="#b2182b", lw=1.1, ls="--", alpha=0.85, zorder=1)
        axA.text(6.18, -26.5, "dpy (-25%)", color="#b2182b", fontsize=8.5, ha="right", va="top")

        rng = np.random.default_rng(7)
        xticks, xlabels = [], []

        for s_idx, (st, c_ev, c_dpy) in enumerate(strains):
            x_ev = s_idx * 2.4
            x_dpy = x_ev + 0.85
            for x, cond, col, lbl in [(x_ev, c_ev, COL_EV, "EV"), (x_dpy, c_dpy, COL_DPY, "dpy-5")]:
                vals = work.loc[work["condition"] == cond, "bl_bw_d"].values
                axA.boxplot(
                    [vals],
                    positions=[x],
                    widths=0.50,
                    showfliers=False,
                    patch_artist=True,
                    boxprops=dict(facecolor=col, alpha=0.25, edgecolor=col, linewidth=1.3),
                    medianprops=dict(color="#111111", linewidth=2.0),
                    whiskerprops=dict(color=col, linewidth=1.2),
                    capprops=dict(color=col, linewidth=1.2),
                )
                axA.scatter(
                    x + rng.normal(0, 0.08, size=len(vals)),
                    vals,
                    s=24,
                    alpha=0.78,
                    color=col,
                    edgecolors="white",
                    linewidths=0.35,
                    zorder=3,
                )
                xticks.append(x)
                xlabels.append(lbl)

            y_top = (
                max(float(work.loc[work["condition"].isin([c_ev, c_dpy]), "bl_bw_d"].max()), 35)
                + 6
            )
            h = 3.5
            axA.plot(
                [x_ev, x_ev, x_dpy, x_dpy],
                [y_top, y_top + h, y_top + h, y_top],
                color="#222222",
                lw=1.1,
            )
            ph = float(p_holm_arr[s_idx])
            axA.text(
                (x_ev + x_dpy) / 2,
                y_top + h * 1.25,
                _stars(ph),
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold" if ph < 0.05 else "normal",
                color="#222222",
            )
            axA.text(
                (x_ev + x_dpy) / 2,
                -0.15,
                st,
                transform=axA.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=10.5,
                fontweight="bold",
                color="#111111",
            )

        axA.set_xticks(xticks)
        axA.set_xticklabels(xlabels, fontsize=9.5)
        axA.set_ylabel("BL/BW D (%)", fontsize=10.5)
        axA.set_ylim(-60, float(work["bl_bw_d"].max()) + 22)
        axA.set_title("BL/BW difference", loc="left", fontsize=11.5, fontweight="bold", pad=10)
        axA.spines["top"].set_visible(False)
        axA.spines["right"].set_visible(False)

        ev_slope = float(
            work.loc[work["condition"].isin(control_conditions()), "width_length_ratio"].median()
        )
        xs = np.linspace(50, 250, 100)

        for j, (st, c_ev, c_dpy) in enumerate(strains):
            ax = fig.add_subplot(gs[1, j])
            ax.plot(xs, ev_slope * xs, ":", color="#888888", lw=1.0, alpha=0.8)
            for cond, col, mk, lbl in [(c_ev, COL_EV, "o", "EV"), (c_dpy, COL_DPY, "s", "dpy-5")]:
                sub = work[work["condition"] == cond]
                ax.scatter(
                    sub["length_um"],
                    sub["width_um"],
                    c=col,
                    marker=mk,
                    s=36,
                    alpha=0.82,
                    edgecolors="white",
                    linewidths=0.4,
                    label=lbl,
                    zorder=3,
                )
            ax.set_title(st, fontsize=11, fontweight="bold", pad=6)
            ax.set_xlim(50, 250)
            ax.set_ylim(4, 18)
            ax.set_xlabel("Length (µm)", fontsize=10)
            if j == 0:
                ax.set_ylabel("Width (µm)", fontsize=10.5)
            else:
                ax.set_yticklabels([])
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if j == 2:
                ax.legend(loc="lower right", frameon=False, fontsize=9.5)

        out_png = dest / "fig_dpy_cho2021.png"
        out_svg = dest / "fig_dpy_cho2021.svg"
        fig.savefig(out_png, dpi=300, bbox_inches="tight")
        fig.savefig(out_svg, bbox_inches="tight", metadata={"Date": None})
        plt.close(fig)

    return [out_png, out_svg]


def figure_length_width_gating(
    df: pd.DataFrame,
    gate_slope: float,
    med_slope: float,
    out_dir: Path | str | None = None,
) -> list[Path]:
    """Flow-cytometry-style 2D Width vs Length gating figure (was 05_dpy_flow_gating)."""
    dest = _out_dir(out_dir)
    order, meta, _ = plate_25x_layout(ev_label="EV (L4440)")
    style = {
        "control": ("EV (L4440)", "#4c78a8", "o"),
        "spec_ctrl": ("GFP (spec ctrl)", "#888888", "^"),
        "dpy": ("dpy-5", "#e45756", "s"),
    }
    ref_ev = next(c for c in order if meta[c][2] == "control")
    ref_st = meta[ref_ev][0]
    panels = []
    for st in dict.fromkeys(meta[c][0] for c in order):
        conds = [c for c in order if meta[c][0] == st]
        if any(meta[c][2] == "control" for c in conds):
            title = f"{st} (wild type)" if st == "N2" else f"{st} (unknown)"
            series = [(c, *style[meta[c][2]]) for c in conds]
        else:
            title = f"{st} (vs {ref_st} EV ref)"
            series = [(ref_ev, f"{ref_st} EV (ref)", "#4c78a8", "o")] + [
                (c, f"{st} {meta[c][1]}", style[meta[c][2]][1], style[meta[c][2]][2])
                for c in conds
            ]
        panels.append((title, series))

    xmax = max(230, float(df["length_um"].quantile(0.99)) * 1.08)
    ymax = max(20, float(df["width_um"].quantile(0.99)) * 1.15)
    xs = np.linspace(0, xmax, 200)

    with plt.rc_context(_SVG_RC):
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5), sharex=True, sharey=True)
        for ax, (title, series) in zip(axes.flat, panels):
            ax.fill_between(xs, gate_slope * xs, ymax, color="#fde0dd", alpha=0.35, zorder=0)
            ax.plot(
                xs,
                gate_slope * xs,
                "--",
                color="#b2182b",
                lw=1.3,
                label=f"Dpy gate (W/L > {gate_slope:.3f}, EV 90th pct)",
            )
            ax.plot(
                xs,
                med_slope * xs,
                ":",
                color="#4c78a8",
                lw=1.1,
                alpha=0.8,
                label=f"EV median slope ({med_slope:.3f})",
            )

            gate_lines = []
            for cond, lbl, col, mk in series:
                sub = df[df["condition"] == cond]
                in_gate = (sub["width_length_ratio"] > gate_slope).mean() * 100
                ax.scatter(
                    sub["length_um"],
                    sub["width_um"],
                    c=col,
                    marker=mk,
                    s=42,
                    alpha=0.78,
                    edgecolors="white",
                    linewidths=0.4,
                    label=f"{cond} {lbl} (n={len(sub)})",
                    zorder=3,
                )
                gate_lines.append(f"{cond} {lbl}: {in_gate:4.1f}% in Dpy gate")

            ax.text(
                0.03,
                0.96,
                "\n".join(gate_lines),
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=8.5,
                family="monospace",
                bbox=dict(facecolor="white", alpha=0.88, edgecolor="#cccccc", pad=4),
            )
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_xlim(40, xmax)
            ax.set_ylim(4, ymax)
            ax.grid(alpha=0.25, linestyle="--")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(loc="lower right", fontsize=8, framealpha=0.9)

        axes[1, 0].set_xlabel("Geodesic body length (um, derived 2.5x scale)", fontsize=10)
        axes[1, 1].set_xlabel("Geodesic body length (um, derived 2.5x scale)", fontsize=10)
        axes[0, 0].set_ylabel("Central midbody width (um)", fontsize=10)
        axes[1, 0].set_ylabel("Central midbody width (um)", fontsize=10)

        fig.suptitle(
            "Flow-cytometry-style 2D morphometry gating: Width vs Length (2.5x dpy-5 dataset)",
            fontsize=12.5,
            fontweight="bold",
            y=0.995,
        )
        fig.tight_layout()
        out_png = dest / "fig_length_width_gating.png"
        fig.savefig(out_png, dpi=220, bbox_inches="tight")
        plt.close(fig)

    return [out_png]


def figure_heterogeneity(
    by: dict[str, np.ndarray],
    ref: dict[str, tuple[float, float, float]],
    summary: dict[tuple[str, str], dict],
    bf: dict[str, tuple[float, float, float]],
    gmm: dict[str, dict],
    out_dir: Path | str | None = None,
) -> list[Path]:
    """Six-panel heterogeneity figure with KDE, mixture, spread and variance ratio (was 12_phenotype_heterogeneity)."""
    dest = _out_dir(out_dir)
    strains = dpy_strain_pairs()

    rc = {**_SVG_RC, "font.family": "DejaVu Sans", "font.size": 10, "axes.linewidth": 1.0}
    with plt.rc_context(rc):
        lo_x = min(v.min() for v in by.values()) - 1.0
        hi_x = max(v.max() for v in by.values()) + 1.0
        grid = np.linspace(lo_x, hi_x, 600)

        fig = plt.figure(figsize=(12.4, 7.6), facecolor="white", constrained_layout=True)
        gs = GridSpec(2, 3, figure=fig, height_ratios=[1.15, 1.0])

        for j, (strain, c_ev, c_dpy) in enumerate(strains):
            ax = fig.add_subplot(gs[0, j])
            ev_med = ref[strain][0]
            ax.axvline(ev_med, color="#444444", lw=1.1, ls="--", zorder=0)
            ax.text(
                ev_med,
                ax.get_ylim()[1],
                " EV med",
                rotation=90,
                va="top",
                ha="left",
                fontsize=7.5,
                color="#444444",
            )
            for cond, col, lab in ((c_ev, COL_EV, "EV"), (c_dpy, COL_DPY, "dpy-5")):
                x = by.get(cond, np.array([]))
                if not len(x):
                    continue
                kde = stats.gaussian_kde(x, bw_method=0.35)
                ax.fill_between(grid, kde(grid), color=col, alpha=0.30)
                ax.plot(grid, kde(grid), color=col, lw=1.8, label=f"{lab} (n={len(x)})")
            if strain in gmm:
                g = gmm[strain]
                for i in range(2):
                    ax.plot(
                        grid,
                        g["w"][i] * stats.norm.pdf(grid, g["mu"][i], g["sd"][i]),
                        color="#8b0033" if g["mu"][i] < ev_med * 0.90 else "#999999",
                        lw=1.3,
                        ls="--",
                    )
                ax.text(
                    0.97,
                    0.95,
                    f"dumpy side {g['affected'] * 100:.0f}%\ndBIC {g['d_bic']:+.1f}",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=8.5,
                    family="monospace",
                    bbox=dict(facecolor="white", alpha=0.9, edgecolor="#cccccc", pad=3),
                )
            ax.set_title(strain, fontsize=11, fontweight="bold")
            ax.set_xlabel("BL/BW   (low = dumpy)", fontsize=9.5)
            ax.set_xlim(lo_x, hi_x)
            if j == 0:
                ax.set_ylabel("density", fontsize=10)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(fontsize=8.5, frameon=False, loc="upper left")

        ax = fig.add_subplot(gs[1, 0])
        labels, sds, los, his, cols = [], [], [], [], []
        for strain, c_ev, c_dpy in strains:
            for role, col in (("EV", COL_EV), ("dpy-5", COL_DPY)):
                s = summary.get((strain, role))
                if not s:
                    continue
                labels.append(f"{strain} {role}")
                sds.append(s["sd"])
                los.append(s["lo"])
                his.append(s["hi"])
                cols.append(col)
        ypos = np.arange(len(labels))
        ax.barh(ypos, sds, color=cols, alpha=0.72)
        ax.errorbar(
            sds,
            ypos,
            xerr=[np.array(sds) - np.array(los), np.array(his) - np.array(sds)],
            fmt="none",
            ecolor="#222222",
            elinewidth=1.2,
            capsize=3,
        )
        ax.set_yticks(ypos)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("SD of BL/BW (bootstrap 95% CI)", fontsize=9.5)
        ax.set_title("Spread", fontsize=11, fontweight="bold", loc="left")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax = fig.add_subplot(gs[1, 1])
        names = [s for s, _, _ in strains if s in bf]
        ratios = [bf[s][2] for s in names]
        ps = [bf[s][1] for s in names]
        xs = np.arange(len(names))
        ax.bar(xs, ratios, color=COL_DPY, alpha=0.72, width=0.55)
        ax.axhline(1.0, color="#555555", lw=1.0, ls="--")
        for i, (r, p) in enumerate(zip(ratios, ps)):
            ax.text(
                i,
                r + 0.03,
                f"p={p:.3f}" if p >= 1e-3 else f"p={p:.1e}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_xticks(xs)
        ax.set_xticklabels(names, fontsize=9)
        ax.set_ylim(0, max(ratios) * 1.25)
        ax.set_ylabel("variance ratio (dpy-5 / EV)", fontsize=9.5)
        ax.set_title("Variance inflation", fontsize=11, fontweight="bold", loc="left")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax = fig.add_subplot(gs[1, 2])
        bins = np.linspace(lo_x, hi_x, 22)
        hist_series = [(strains[0][1], COL_EV, f"{strains[0][0]} EV")] + [
            (c_dpy, col, f"{strain.removeprefix('Strain ')} dpy-5")
            for (strain, _, c_dpy), col in zip(strains, (COL_DPY, "#7b3294", "#1a9850"))
        ]
        for cond, col, lab in hist_series:
            x = by.get(cond, np.array([]))
            if len(x):
                ax.hist(
                    x,
                    bins=bins,
                    histtype="step",
                    lw=1.6,
                    color=col,
                    label=f"{lab} (n={len(x)})",
                )
        ax.set_xlabel("BL/BW   (low = dumpy)", fontsize=9.5)
        ax.set_ylabel("animals", fontsize=9.5)
        ax.set_title("Distributions", fontsize=11, fontweight="bold", loc="left")
        ax.legend(fontsize=8, frameon=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        fig.suptitle(
            "Phenotype heterogeneity (BL/BW, 215 blinded-QC worms, 2.5x; n=1 plate per condition)",
            fontsize=12,
            fontweight="bold",
        )
        out_png = dest / "fig_phenotype_heterogeneity.png"
        out_svg = dest / "fig_phenotype_heterogeneity.svg"
        fig.savefig(out_png, dpi=300)
        fig.savefig(out_svg, metadata={"Date": None})
        plt.close(fig)

    return [out_png, out_svg]


def figure_heterogeneity_rug(
    by: dict[str, np.ndarray],
    out_dir: Path | str | None = None,
) -> list[Path]:
    """3-panel Scott-bandwidth KDE + rug plot with EV p5 shading (was 17_heterogeneity_rug)."""
    dest = _out_dir(out_dir)
    strains = dpy_strain_pairs()

    rc = {**_SVG_RC, "font.family": "DejaVu Sans", "font.size": 10, "axes.linewidth": 1.0}
    with plt.rc_context(rc):
        lo_x = min(v.min() for v in by.values()) - 1.0
        hi_x = max(v.max() for v in by.values()) + 1.0
        grid = np.linspace(lo_x, hi_x, 600)

        fig, axes = plt.subplots(
            1, 3, figsize=(12.6, 4.3), facecolor="white", constrained_layout=True
        )

        for j, (strain, c_ev, c_dpy) in enumerate(strains):
            ax = axes[j]
            ev, dpy = by[c_ev], by[c_dpy]
            ev_med = float(np.median(ev))
            ev_p5 = float(np.percentile(ev, 5))
            pct_below = 100 * float((dpy < ev_p5).mean())

            ax.axvspan(lo_x, ev_p5, color="#bbbbbb", alpha=0.18, zorder=0)
            ax.axvline(ev_med, color="#333333", lw=1.2, ls="--", zorder=1)

            curves = {}
            for cond, col in ((c_ev, COL_EV), (c_dpy, COL_DPY)):
                x = by[cond]
                kde = stats.gaussian_kde(x)
                d = kde(grid)
                curves[cond] = d
                ax.fill_between(grid, d, color=col, alpha=0.15, zorder=2)
                ax.plot(
                    grid,
                    d,
                    color=col,
                    lw=1.8,
                    zorder=3,
                    label="EV (n=%d)" % len(x) if cond == c_ev else "dpy-5 (n=%d)" % len(x),
                )
            ymax = max(d.max() for d in curves.values())
            ax.set_ylim(0, ymax * 1.18)

            for cond, col, y0 in ((c_ev, COL_EV, 0.015), (c_dpy, COL_DPY, 0.105)):
                lo_y, hi_y = y0 * ymax, (y0 + 0.075) * ymax
                ax.vlines(by[cond], lo_y, hi_y, color="white", lw=2.6, zorder=7)
                ax.vlines(by[cond], lo_y, hi_y, color=col, lw=1.3, zorder=8)

            ax.text(
                0.015,
                0.97,
                "EV",
                transform=ax.transAxes,
                fontsize=7.5,
                color=COL_EV,
                va="top",
                fontweight="bold",
            )
            ax.text(
                0.015,
                0.885,
                "dpy-5",
                transform=ax.transAxes,
                fontsize=7.5,
                color=COL_DPY,
                va="top",
                fontweight="bold",
            )
            ax.text(
                0.985,
                0.97,
                "%.0f%% < EV p5" % pct_below,
                transform=ax.transAxes,
                fontsize=9,
                ha="right",
                va="top",
                family="monospace",
                color="#8b0033",
            )
            ax.text(
                ev_med + 0.12,
                ymax * 1.10,
                "EV med",
                fontsize=7.5,
                color="#333333",
                va="top",
                ha="left",
            )

            ax.set_title(strain, fontsize=12, fontweight="bold")
            ax.set_xlabel("BL/BW   (low = dumpy)", fontsize=9.5)
            ax.set_xlim(lo_x, hi_x)
            if j == 0:
                ax.set_ylabel("smoothed density", fontsize=9.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            h, l = ax.get_legend_handles_labels()
            h.append(Patch(facecolor="#bbbbbb", alpha=0.5))
            l.append("EV 5th pctile")
            ax.legend(
                h,
                l,
                fontsize=7.5,
                frameon=False,
                loc="upper left",
                bbox_to_anchor=(0.0, 0.87),
            )

        fig.suptitle(
            "Phenotype heterogeneity  |  215 blinded-QC worms, 2.5x, n=1 plate/condition  |  ticks = individual animals, Scott bandwidth, pen = % of dpy-5 animals below the EV 5th pctile",
            fontsize=9.5,
        )
        out_png = dest / "fig_heterogeneity_rug.png"
        out_svg = dest / "fig_heterogeneity_rug.svg"
        out_pdf = dest / "fig_heterogeneity_rug.pdf"
        fig.savefig(out_png, dpi=300)
        fig.savefig(out_svg, metadata={"Date": None})
        fig.savefig(out_pdf, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)

    return [out_png, out_svg, out_pdf]


__all__ = [
    "figure_body_length_clean",
    "figure_body_length_gallery",
    "figure_cho2021_comparison",
    "figure_heterogeneity",
    "figure_heterogeneity_rug",
    "figure_length_width_gating",
]
