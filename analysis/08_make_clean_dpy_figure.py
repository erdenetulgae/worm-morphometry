#!/usr/bin/env python3
"""08_make_clean_dpy_figure.py — Clean, minimal 2-panel figure (N2, Strain A, Strain B; EV vs dpy-5)."""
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.paths import (
    FIGURES_DIR,
    TABLES_DIR,
    control_conditions,
    dpy_conditions,
    dpy_strain_pairs,
)

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
PER_OBJ = pd.read_csv(TABLES_DIR / "dpy_25x_revised_per_object.csv")
DEC = pd.read_csv(TABLES_DIR / "manual_qc_decisions.csv")

PER_OBJ["obj_id"] = [f"{Path(r['filename']).stem}__obj{int(r['object_label']):02d}" for _, r in PER_OBJ.iterrows()]
df = PER_OBJ.merge(DEC[["obj_id", "decision"]], on="obj_id", how="inner")
df = df[(df["decision"] == "keep") & (df["condition"].isin(dpy_conditions()))].copy()

STRAINS = dpy_strain_pairs()
COL_EV  = "#4c78a8"
COL_DPY = "#d95f02"

# Within-strain two-sided Mann-Whitney U + Holm-Bonferroni across the 3 pairs
p_raws = []
for _, c_ev, c_dpy in STRAINS:
    va = df.loc[df["condition"] == c_dpy, "width_length_ratio"].values
    vb = df.loc[df["condition"] == c_ev,  "width_length_ratio"].values
    p_raws.append(stats.mannwhitneyu(va, vb, alternative="two-sided")[1])
idx = np.argsort(p_raws)
p_holm = np.empty(len(STRAINS))
rm = 0.0
for rank, i in enumerate(idx):
    rm = max(rm, min(1.0, p_raws[i] * (len(STRAINS) - rank)))
    p_holm[i] = rm

for (st, c_ev, c_dpy), pr, ph in zip(STRAINS, p_raws, p_holm):
    n_ev = int((df["condition"] == c_ev).sum())
    n_dpy = int((df["condition"] == c_dpy).sum())
    print(f"{st:8s} (EV n={n_ev}, dpy-5 n={n_dpy}): p_raw={pr:.4g}, p_holm={ph:.4g}")

def stars(p):
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 0.05: return "*"
    return "ns"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.linewidth": 1.0,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
})

fig = plt.figure(figsize=(10.5, 7.6), facecolor="white")
gs = GridSpec(2, 3, height_ratios=[1.05, 1.0], hspace=0.42, wspace=0.16)

# --- Panel A: Width/length ratio ---
axA = fig.add_subplot(gs[0, :])
rng = np.random.default_rng(7)
xticks, xlabels = [], []

for s_idx, (st, c_ev, c_dpy) in enumerate(STRAINS):
    x_ev = s_idx * 2.4
    x_dpy = x_ev + 0.85
    for x, cond, col, lbl in [(x_ev, c_ev, COL_EV, "EV"), (x_dpy, c_dpy, COL_DPY, "dpy-5")]:
        vals = df.loc[df["condition"] == cond, "width_length_ratio"].values
        axA.boxplot([vals], positions=[x], widths=0.50, showfliers=False, patch_artist=True,
                    boxprops=dict(facecolor=col, alpha=0.25, edgecolor=col, linewidth=1.3),
                    medianprops=dict(color="#111111", linewidth=2.0),
                    whiskerprops=dict(color=col, linewidth=1.2),
                    capprops=dict(color=col, linewidth=1.2))
        axA.scatter(x + rng.normal(0, 0.08, size=len(vals)), vals,
                    s=24, alpha=0.78, color=col, edgecolors="white", linewidths=0.35, zorder=3)
        xticks.append(x)
        xlabels.append(lbl)

    y_top = max(df.loc[df["condition"].isin([c_ev, c_dpy]), "width_length_ratio"].max(), 0.125) + 0.008
    h = 0.0045
    axA.plot([x_ev, x_ev, x_dpy, x_dpy], [y_top, y_top + h, y_top + h, y_top], color="#222222", lw=1.1)
    ph = p_holm[s_idx]
    axA.text((x_ev + x_dpy) / 2, y_top + h * 1.2, stars(ph), ha="center", va="bottom",
             fontsize=10, fontweight="bold" if ph < 0.05 else "normal", color="#222222")
    axA.text((x_ev + x_dpy) / 2, -0.15, st, transform=axA.get_xaxis_transform(),
             ha="center", va="top", fontsize=10.5, fontweight="bold", color="#111111")

axA.set_xticks(xticks)
axA.set_xticklabels(xlabels, fontsize=9.5)
axA.set_ylabel("Width/length ratio", fontsize=10.5)
axA.set_ylim(0.035, float(df["width_length_ratio"].max()) + 0.032)
axA.set_title("Width/length ratio", loc="left", fontsize=11.5, fontweight="bold", pad=10)
axA.spines["top"].set_visible(False)
axA.spines["right"].set_visible(False)

# --- Panel B: Clean 2D Width vs Length scatter (no clouds) ---
ev_slope = float(df.loc[df["condition"].isin(control_conditions()), "width_length_ratio"].median())
xmax = float(df["length_um"].max()) * 1.06
ymax = float(df["width_um"].max()) * 1.10
xs = np.linspace(45, xmax, 100)

for j, (st, c_ev, c_dpy) in enumerate(STRAINS):
    ax = fig.add_subplot(gs[1, j])
    ax.plot(xs, ev_slope * xs, ":", color="#888888", lw=1.0, alpha=0.8)
    for cond, col, mk, lbl in [(c_ev, COL_EV, "o", "EV"), (c_dpy, COL_DPY, "s", "dpy-5")]:
        sub = df[df["condition"] == cond]
        ax.scatter(sub["length_um"], sub["width_um"], c=col, marker=mk, s=36, alpha=0.82,
                   edgecolors="white", linewidths=0.4, label=lbl, zorder=3)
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

out_png = FIGURES_DIR / "fig_dpy_clean.png"
out_svg = FIGURES_DIR / "fig_dpy_clean.svg"
fig.savefig(out_png, dpi=300, bbox_inches="tight")
fig.savefig(out_svg, bbox_inches="tight", metadata={"Date": None})
print("wrote", out_png, "and", out_svg)
