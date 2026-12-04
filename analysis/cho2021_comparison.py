#!/usr/bin/env python3
"""Comparison against Cho et al. (Mol Cells 2021) BL/BW D (%) metric."""
from __future__ import annotations

import numpy as np

from worm_morphometry.arm import load_dpy_arm
from worm_morphometry.config import FIGURES_DIR, dpy_strain_pairs
from worm_morphometry.figures import figure_cho2021_comparison
from worm_morphometry.statistics import holm, mannwhitney


def main() -> None:
    df = load_dpy_arm()
    df["bl_bw"] = df["length_px"] / df["width_px"]

    strains = dpy_strain_pairs()
    df["bl_bw_d"] = np.nan
    for _, c_ev, c_dpy in strains:
        ev_med = df.loc[df["condition"] == c_ev, "bl_bw"].median()
        mask = df["condition"].isin([c_ev, c_dpy])
        df.loc[mask, "bl_bw_d"] = 100.0 * (df.loc[mask, "bl_bw"] - ev_med) / ev_med

    p_raws = [
        mannwhitney(
            df.loc[df["condition"] == c_dpy, "bl_bw_d"].values,
            df.loc[df["condition"] == c_ev, "bl_bw_d"].values,
        )[1]
        for _, c_ev, c_dpy in strains
    ]
    p_holm = holm(p_raws)

    paths = figure_cho2021_comparison(df, p_holm=p_holm, out_dir=FIGURES_DIR)
    print("wrote", paths[0], "and", paths[1])


if __name__ == "__main__":
    main()
