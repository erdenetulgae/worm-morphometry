#!/usr/bin/env python3
"""
17_heterogeneity_rug.py

Corrected heterogeneity figure. Changes vs 12_phenotype_heterogeneity.py:

  * RUG PLOT: every animal is drawn as a tick, so the reader sees the 24-52 real
    points instead of only the smoothed curve.
  * Bandwidth set to SCOTT'S RULE (scipy default) instead of a hand-picked 0.35.
    0.35 is ~1.5x LESS smoothing than Scott and sits in the regime where spurious
    bumps appear: at bw=0.35 even the EV controls show 2-3 modes (C8 shows 2,
    C16 shows 3), so bump counting does not separate treatment from control.
  * The 2-component mixture overlays, the "dumpy side %" box and the dBIC box are
    REMOVED from the figure. A Silverman test for unimodality does not reject
    unimodality for ANY group (C13 p=0.24, C9 p=0.30, C8 p=0.16, C17 p=0.57),
    so bimodality must not be asserted graphically. At n=24-36 that test has low
    power, so the honest position is UNDETERMINED, not "unimodal".
  * Penetrance is reported as % of animals BELOW the EV 5th percentile, which is
    a distributional statement needing no mixture assumption. For C13 this gives
    58.3%, agreeing with the mixture's 65%, so the conclusion is robust to method.

Run: .venv/bin/python pipeline/17_heterogeneity_rug.py
"""
from __future__ import annotations
import csv
import sys
from pathlib import Path
import numpy as np
from scipy import stats
from scipy.signal import find_peaks
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "worm-morphometry"
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.paths import FIGURES_DIR, TABLES_DIR, dpy_conditions, dpy_strain_pairs

STRAINS = dpy_strain_pairs()
DPY_CONDS = set(dpy_conditions())
COL_EV, COL_DPY = "#4c78a8", "#d95f02"

def load():
    dec = {r["obj_id"]: r["decision"]
           for r in csv.DictReader((TABLES_DIR / "manual_qc_decisions.csv").open())}
    rows = list(csv.DictReader((TABLES_DIR / "dpy_25x_revised_per_object.csv").open()))
    out = []
    for r in rows:
        oid = r["filename"].rsplit(".", 1)[0] + "__obj" + str(int(r["object_label"])).zfill(2)
        if dec.get(oid) == "keep" and r["condition"] in DPY_CONDS:
            out.append((r["condition"], float(r["length_px"]) / float(r["width_px"])))
    return out


def silverman_p(x, k=1, reps=100, seed=20261127):
    """Silverman test for at most k modes. Returns (h_crit, p)."""
    std = x.std()
    grid = np.linspace(x.min() - 4 * std, x.max() + 4 * std, 1200)

    def nmodes(xx, bw):
        d = stats.gaussian_kde(xx, bw_method=bw)(grid)
        return len(find_peaks(d, prominence=0.005 * d.max())[0])

    lo, hi = 0.01, 3.0
    for _ in range(26):
        mid = (lo + hi) / 2
        if nmodes(x, mid) <= k:
            hi = mid
        else:
            lo = mid
    h0 = hi
    rng = np.random.default_rng(seed)
    kde0 = stats.gaussian_kde(x, bw_method=h0)
    cnt = 0
    for _ in range(reps):
        xs = kde0.resample(len(x), seed=rng)[0]
        if silverman_hcrit(xs, grid, k) > h0:
            cnt += 1
    return h0, (cnt + 1) / (reps + 1)


def silverman_hcrit(xx, grid, k):
    def nmodes(bw):
        d = stats.gaussian_kde(xx, bw_method=bw)(grid)
        return len(find_peaks(d, prominence=0.005 * d.max())[0])
    lo, hi = 0.01, 3.0
    for _ in range(26):
        mid = (lo + hi) / 2
        if nmodes(mid) <= k:
            hi = mid
        else:
            lo = mid
    return hi

def main():
    rows = load()
    by = {}
    for c, v in rows:
        by.setdefault(c, []).append(v)
    by = {k: np.array(sorted(v)) for k, v in by.items()}

    print("EV reference and dpy-5 tail load:")
    for strain, c_ev, c_dpy in STRAINS:
        ev, dpy = by[c_ev], by[c_dpy]
        p5 = float(np.percentile(ev, 5))
        print("  %-9s EV med=%.3f  p5=%.3f  |  dpy-5 min=%.3f  below p5 = %d/%d (%.1f%%)" % (
            strain, float(np.median(ev)), p5, float(dpy.min()),
            int((dpy < p5).sum()), len(dpy), 100 * float((dpy < p5).mean())))
    print()

    print("Silverman test for unimodality (H0: at most 1 mode), 100 bootstrap reps")
    print("%-5s %4s %10s %12s %10s" % ("cond", "n", "h_crit", "p_unimodal", "verdict"))
    for c in [STRAINS[0][1]] + [c_dpy for _, _, c_dpy in STRAINS]:
        x = by[c]
        h0, p = silverman_p(x, 1)
        print("%-5s %4d %10.3f %12.3f %10s" % (c, len(x), h0, p, "cannot reject" if p > 0.05 else "REJECT H0"))
    print()

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.linewidth": 1.0})
    lo_x = min(v.min() for v in by.values()) - 1.0
    hi_x = max(v.max() for v in by.values()) + 1.0
    grid = np.linspace(lo_x, hi_x, 600)

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.3), facecolor="white", constrained_layout=True)

    for j, (strain, c_ev, c_dpy) in enumerate(STRAINS):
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
            ax.plot(grid, d, color=col, lw=1.8, zorder=3, label="EV (n=%d)" % len(x) if cond == c_ev else "dpy-5 (n=%d)" % len(x))
        ymax = max(d.max() for d in curves.values())
        ax.set_ylim(0, ymax * 1.18)

        for cond, col, y0 in ((c_ev, COL_EV, 0.015), (c_dpy, COL_DPY, 0.105)):
            lo_y, hi_y = y0 * ymax, (y0 + 0.075) * ymax
            ax.vlines(by[cond], lo_y, hi_y, color="white", lw=2.6, zorder=7)
            ax.vlines(by[cond], lo_y, hi_y, color=col, lw=1.3, zorder=8)

        ax.text(0.015, 0.97, "EV", transform=ax.transAxes, fontsize=7.5, color=COL_EV, va="top", fontweight="bold")
        ax.text(0.015, 0.885, "dpy-5", transform=ax.transAxes, fontsize=7.5, color=COL_DPY, va="top", fontweight="bold")
        ax.text(0.985, 0.97, "%.0f%% < EV p5" % pct_below, transform=ax.transAxes,
                fontsize=9, ha="right", va="top", family="monospace", color="#8b0033")
        ax.text(ev_med + 0.12, ymax * 1.10, "EV med", fontsize=7.5, color="#333333", va="top", ha="left")

        ax.set_title(strain, fontsize=12, fontweight="bold")
        ax.set_xlabel("BL/BW   (low = dumpy)", fontsize=9.5)
        ax.set_xlim(lo_x, hi_x)
        if j == 0:
            ax.set_ylabel("smoothed density", fontsize=9.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        from matplotlib.patches import Patch
        h, l = ax.get_legend_handles_labels()
        h.append(Patch(facecolor="#bbbbbb", alpha=0.5))
        l.append("EV 5th pctile")
        ax.legend(h, l, fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.87))

    fig.suptitle("Phenotype heterogeneity  |  215 blinded-QC worms, 2.5x, n=1 plate/condition  |  ticks = individual animals, Scott bandwidth, pen = % of dpy-5 animals below the EV 5th pctile",
                 fontsize=9.5)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    png = FIGURES_DIR / "fig_heterogeneity_rug.png"
    fig.savefig(png, dpi=300)
    fig.savefig(FIGURES_DIR / "fig_heterogeneity_rug.svg", metadata={"Date": None})
    fig.savefig(FIGURES_DIR / "fig_heterogeneity_rug.pdf")
    print("wrote", png)


if __name__ == "__main__":
    main()
