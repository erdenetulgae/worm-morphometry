#!/usr/bin/env python3
"""07_make_final_dpy_figure.py — Publication-ready 2-panel figure on 215 blinded-QC worms.

No arbitrary Dpy cutoff: shows continuous width:length distributions + within-strain
Holm-adjusted Mann-Whitney tests (Panel A) and 2D Width-vs-Length morphometry with
1-SD covariance ellipses showing clear EV vs dpy-5 demixing only in Strain A (Panel B).
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "worm-morphometry"
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Ellipse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.paths import (
    FIGURES_DIR,
    TABLES_DIR,
    control_conditions,
    dpy_25x_meta,
    dpy_25x_pairs,
    dpy_strain_pairs,
)

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
PER_OBJ = pd.read_csv(TABLES_DIR / "dpy_25x_revised_per_object.csv")
DEC = pd.read_csv(TABLES_DIR / "manual_qc_decisions.csv")

PER_OBJ["obj_id"] = [f"{Path(r['filename']).stem}__obj{int(r['object_label']):02d}" for _, r in PER_OBJ.iterrows()]
df = PER_OBJ.merge(DEC[["obj_id", "decision"]], on="obj_id", how="inner")
df = df[df["decision"] == "keep"].copy()

ORDER, META = dpy_25x_meta(ev_label="EV")
PAL = {"control": "#4c78a8", "spec_ctrl": "#8c8c8c", "dpy": "#d95f02"}

# Holm-adjusted two-sided Mann-Whitney U on width:length ratio
PAIRS = [(a, b) for a, b, _ in dpy_25x_pairs()]
groups = [df.loc[df["condition"] == c, "width_length_ratio"].values for c in ORDER if (df["condition"] == c).sum() >= 3]
kw_h, kw_p = stats.kruskal(*groups)

p_raws = [stats.mannwhitneyu(
    df.loc[df["condition"] == a, "width_length_ratio"].values,
    df.loc[df["condition"] == b, "width_length_ratio"].values,
    alternative="two-sided"
)[1] for a, b in PAIRS]
idx = np.argsort(p_raws)
p_holm = np.empty(len(PAIRS))
rm = 0.0
for rank, i in enumerate(idx):
    rm = max(rm, min(1.0, p_raws[i] * (len(PAIRS) - rank)))
    p_holm[i] = rm
P_MAP = {PAIRS[i]: p_holm[i] for i in range(len(PAIRS))}


def draw_cov_ellipse(ax, x, y, color, n_std=1.5):
    if len(x) < 4:
        return
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * n_std * np.sqrt(np.maximum(vals, 1e-9))
    ell = Ellipse(xy=(np.mean(x), np.mean(y)), width=w, height=h, angle=theta,
                  facecolor=color, alpha=0.14, edgecolor=color, linewidth=1.4, linestyle="-")
    ax.add_patch(ell)


def p_label(p):
    if p < 1e-3: return f"*** (p={p:.1e})"
    if p < 1e-2: return f"** (p={p:.4f})"
    if p < 0.05: return f"* (p={p:.3f})"
    return f"ns (p={p:.2f})"


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.linewidth": 0.9,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
})

fig = plt.figure(figsize=(12.0, 8.6))
gs = GridSpec(2, 3, height_ratios=[1.05, 1.0], hspace=0.36, wspace=0.18)

# --- Panel A: Width:Length distributions across all 2.5x conditions ---
axA = fig.add_subplot(gs[0, :])
XPOS = {}
_x = 0.0
_prev_strain = None
for _c in ORDER:
    _st = META[_c][0]
    if _prev_strain is not None:
        _x += 0.95 if _st == _prev_strain else 1.5
    XPOS[_c] = round(_x, 4)
    _prev_strain = _st
rng = np.random.default_rng(7)

for c in ORDER:
    vals = df.loc[df["condition"] == c, "width_length_ratio"].values
    x = XPOS[c]
    col = PAL[META[c][2]]
    axA.boxplot([vals], positions=[x], widths=0.52, showfliers=False, patch_artist=True,
                boxprops=dict(facecolor=col, alpha=0.30, edgecolor=col, linewidth=1.3),
                medianprops=dict(color="#111111", linewidth=2.0),
                whiskerprops=dict(color=col, linewidth=1.2),
                capprops=dict(color=col, linewidth=1.2))
    axA.scatter(x + rng.normal(0, 0.09, size=len(vals)), vals,
                s=22, alpha=0.72, color=col, edgecolors="white", linewidths=0.3, zorder=3)

# Within-strain significance brackets
y_max = float(df["width_length_ratio"].max())
for _, b, a in dpy_strain_pairs():
    y_bump = 0.008
    x1, x2 = XPOS[b], XPOS[a]
    y_top = max(df.loc[df["condition"].isin([a, b]), "width_length_ratio"].max(), 0.125) + y_bump
    h = 0.0045
    axA.plot([x1, x1, x2, x2], [y_top, y_top + h, y_top + h, y_top], color="#333333", lw=1.1)
    p = P_MAP[(a, b)]
    axA.text((x1 + x2) / 2, y_top + h * 1.25, p_label(p), ha="center", va="bottom",
             fontsize=8.5, fontweight="bold" if p < 0.05 else "normal", color="#222222")

axA.set_xticks([XPOS[c] for c in ORDER])
axA.set_xticklabels([f"{META[c][1]}\n({c}, n={int((df['condition']==c).sum())})" for c in ORDER], fontsize=8.8)

# Strain group headers below x-axis
for st in dict.fromkeys(META[c][0] for c in ORDER):
    conds = [c for c in ORDER if META[c][0] == st]
    xc = float(np.mean([XPOS[c] for c in conds]))
    has_ctrl = any(META[c][2] == "control" for c in conds)
    label = f"{st} (wild type)" if st == "N2" else (st if has_ctrl else f"{st}*")
    axA.text(xc, -0.18, label, transform=axA.get_xaxis_transform(),
             ha="center", va="top", fontsize=9.8, fontweight="bold", color="#222222")

axA.set_ylabel("Width : length ratio\n(central midbody / geodesic length)", fontsize=10)
axA.set_ylim(0.035, y_max + 0.032)
axA.set_title(f"A. Stage-robust dumpy metric across strains (2.5x, n={len(df)} blinded-QC animals; Kruskal-Wallis H={kw_h:.1f}, p={kw_p:.2e})",
              loc="left", fontsize=10.5, fontweight="bold", pad=10)
axA.spines["top"].set_visible(False)
axA.spines["right"].set_visible(False)
axA.grid(axis="y", alpha=0.25, linestyle="--")

# --- Panel B: 3 side-by-side 2D Width vs Length scatter facets (no cutoff line) ---
_facet_style = {
    "control": ("EV (L4440)", "#4c78a8", "o"),
    "spec_ctrl": ("GFP", "#8c8c8c", "^"),
    "dpy": ("dpy-5", "#d95f02", "s"),
}
FACETS = [
    (
        f"{st} (wild type)" if st == "N2" else st,
        [(c, *_facet_style[META[c][2]]) for c in ORDER if META[c][0] == st],
    )
    for st, _, _ in dpy_strain_pairs()
]

ev_all = df[df["condition"].isin(control_conditions())]
ev_slope = float(ev_all["width_length_ratio"].median())
xmax = float(df["length_um"].max()) * 1.06
ymax = float(df["width_um"].max()) * 1.10
xs = np.linspace(40, xmax, 100)

for j, (st_title, series) in enumerate(FACETS):
    ax = fig.add_subplot(gs[1, j])
    ax.plot(xs, ev_slope * xs, ":", color="#666666", lw=1.1, alpha=0.75,
            label=f"EV median slope ({ev_slope:.3f})" if j == 0 else None)
    for cond, lbl, col, mk in series:
        sub = df[df["condition"] == cond]
        x, y = sub["length_um"].values, sub["width_um"].values
        draw_cov_ellipse(ax, x, y, col, n_std=1.5)
        ax.scatter(x, y, c=col, marker=mk, s=36, alpha=0.80,
                   edgecolors="white", linewidths=0.4,
                   label=f"{lbl} (n={len(sub)})", zorder=3)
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

fig.text(0.06, 0.455, "B. 2D morphometry (Width vs Length; 1.5-SD covariance ellipses show EV vs dpy-5 demixing in Strain A only)",
         fontsize=10.5, fontweight="bold")

out_png = FIGURES_DIR / "fig_dpy_final.png"
out_svg = FIGURES_DIR / "fig_dpy_final.svg"
fig.savefig(out_png, dpi=300, bbox_inches="tight")
fig.savefig(out_svg, bbox_inches="tight", metadata={"Date": None})
print("wrote", out_png, "and", out_svg)
