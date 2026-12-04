#!/usr/bin/env python3
"""Flow-cytometry-style 2D gating plot (Length vs Width) for the 2.5x dpy-5 dataset."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "worm-morphometry"
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.paths import FIGURES_DIR, TABLES_DIR, control_conditions, dpy_25x_meta

IN_CSV = TABLES_DIR / "dpy_25x_revised_per_object.csv"
OUT_PNG = FIGURES_DIR / "dpy_25x_flow_gating.png"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(IN_CSV)
df = df[df["qc_flag"].fillna("") == ""].copy()

# Fit the wild-type/EV growth trajectory & 90th-percentile diagonal Dpy gate from ALL 2.5x EV controls
ev = df[df["condition"].isin(control_conditions())]
gate_slope = float(np.percentile(ev["width_length_ratio"], 90))   # W / L cutoff (90th pct of EV)
# Also compute linear regression slope on EV for reference
med_slope = float(ev["width_length_ratio"].median())

ORDER, META = dpy_25x_meta(ev_label="EV (L4440)")
_style = {
    "control": ("EV (L4440)", "#4c78a8", "o"),
    "spec_ctrl": ("GFP (spec ctrl)", "#888888", "^"),
    "dpy": ("dpy-5", "#e45756", "s"),
}
_ref_ev = next(c for c in ORDER if META[c][2] == "control")
_ref_st = META[_ref_ev][0]
PANELS = []
for _st in dict.fromkeys(META[c][0] for c in ORDER):
    _conds = [c for c in ORDER if META[c][0] == _st]
    if any(META[c][2] == "control" for c in _conds):
        _title = f"{_st} (wild type)" if _st == "N2" else f"{_st} (unknown)"
        _series = [(c, *_style[META[c][2]]) for c in _conds]
    else:
        _title = f"{_st} (vs {_ref_st} EV ref)"
        _series = [(_ref_ev, f"{_ref_st} EV (ref)", "#4c78a8", "o")] + [
            (c, f"{_st} {META[c][1]}", _style[META[c][2]][1], _style[META[c][2]][2])
            for c in _conds
        ]
    PANELS.append((_title, _series))

xmax = max(230, float(df["length_um"].quantile(0.99)) * 1.08)
ymax = max(20, float(df["width_um"].quantile(0.99)) * 1.15)
xs = np.linspace(0, xmax, 200)

fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5), sharex=True, sharey=True)
for ax, (title, series) in zip(axes.flat, PANELS):
    # Shade the "Dumpy gate" above the 90th-percentile EV diagonal
    ax.fill_between(xs, gate_slope * xs, ymax, color="#fde0dd", alpha=0.35, zorder=0)
    ax.plot(xs, gate_slope * xs, "--", color="#b2182b", lw=1.3,
            label=f"Dpy gate (W/L > {gate_slope:.3f}, EV 90th pct)")
    ax.plot(xs, med_slope * xs, ":", color="#4c78a8", lw=1.1, alpha=0.8,
            label=f"EV median slope ({med_slope:.3f})")

    gate_lines = []
    for cond, lbl, col, mk in series:
        sub = df[df["condition"] == cond]
        in_gate = (sub["width_length_ratio"] > gate_slope).mean() * 100
        ax.scatter(sub["length_um"], sub["width_um"], c=col, marker=mk,
                   s=42, alpha=0.78, edgecolors="white", linewidths=0.4,
                   label=f"{cond} {lbl} (n={len(sub)})", zorder=3)
        gate_lines.append(f"{cond} {lbl}: {in_gate:4.1f}% in Dpy gate")

    ax.text(0.03, 0.96, "\n".join(gate_lines), transform=ax.transAxes,
            va="top", ha="left", fontsize=8.5, family="monospace",
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="#cccccc", pad=4))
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

fig.suptitle("Flow-cytometry-style 2D morphometry gating: Width vs Length (2.5x dpy-5 dataset)",
             fontsize=12.5, fontweight="bold", y=0.995)
fig.tight_layout()
fig.savefig(OUT_PNG, dpi=220, bbox_inches="tight")
print(f"EV 90th-pct Dpy gate: W/L > {gate_slope:.4f}")
for c in ORDER:
    sub = df[df["condition"] == c]
    pct = (sub["width_length_ratio"] > gate_slope).mean() * 100
    print(f"  {c:3s} (n={len(sub):2d}): {pct:5.1f}% in Dpy gate | med L={sub['length_um'].median():5.1f} um, med W={sub['width_um'].median():4.1f} um")
print("wrote", OUT_PNG)
