#!/usr/bin/env python3
"""Flow-cytometry-style 2D gating plot (Width vs Length) for the 2.5x dpy-5 dataset."""
from __future__ import annotations

import numpy as np

from worm_morphometry.arm import load_dpy_arm, plate_25x_layout
from worm_morphometry.config import FIGURES_DIR, control_conditions
from worm_morphometry.figures import figure_length_width_gating


def main() -> None:
    df = load_dpy_arm(reviewed=False, gated=True)
    order, _, _ = plate_25x_layout(ev_label="EV (L4440)")

    ev = df[df["condition"].isin(control_conditions())]
    gate_slope = float(np.percentile(ev["width_length_ratio"], 90))
    med_slope = float(ev["width_length_ratio"].median())

    paths = figure_length_width_gating(df, gate_slope=gate_slope, med_slope=med_slope, out_dir=FIGURES_DIR)

    print(f"EV 90th-pct Dpy gate: W/L > {gate_slope:.4f}")
    for c in order:
        sub = df[df["condition"] == c]
        pct = (sub["width_length_ratio"] > gate_slope).mean() * 100
        print(
            f"  {c:3s} (n={len(sub):2d}): {pct:5.1f}% in Dpy gate | "
            f"med L={sub['length_um'].median():5.1f} um, med W={sub['width_um'].median():4.1f} um"
        )
    print("wrote", paths[0])


if __name__ == "__main__":
    main()
