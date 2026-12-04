#!/usr/bin/env python3
"""Headline 2.5x body-length phenotype: gallery & clean figures plus KW and per-strain Holm tests."""
from __future__ import annotations

from worm_morphometry.arm import load_25x_reviewed, load_dpy_arm, plate_25x_layout
from worm_morphometry.config import FIGURES_DIR, dpy_strain_pairs
from worm_morphometry.figures import figure_body_length_clean, figure_body_length_gallery
from worm_morphometry.statistics import holm, kruskal, mannwhitney


def main() -> None:
    arm = load_dpy_arm(write=True)
    all_25x = load_25x_reviewed(keep_only=True)

    order, _, _ = plate_25x_layout(ev_label="EV")
    groups = [
        all_25x.loc[all_25x["condition"] == c, "width_length_ratio"].values
        for c in order
        if (all_25x["condition"] == c).sum() >= 3
    ]
    kw_h, kw_p = kruskal(groups)
    print(f"2.5x Kruskal-Wallis across conditions (n={len(all_25x)}): H={kw_h:.2f}, p={kw_p:.4g}")

    strains = dpy_strain_pairs()
    p_raws = [
        mannwhitney(
            arm.loc[arm["condition"] == c_dpy, "width_length_ratio"].values,
            arm.loc[arm["condition"] == c_ev, "width_length_ratio"].values,
        )[1]
        for _, c_ev, c_dpy in strains
    ]
    p_holm = holm(p_raws)

    for (st, c_ev, c_dpy), pr, ph in zip(strains, p_raws, p_holm):
        n_ev = int((arm["condition"] == c_ev).sum())
        n_dpy = int((arm["condition"] == c_dpy).sum())
        print(f"{st:8s} (EV n={n_ev}, dpy-5 n={n_dpy}): p_raw={pr:.4g}, p_holm={ph:.4g}")

    gallery_paths = figure_body_length_gallery(all_25x, FIGURES_DIR)
    clean_paths = figure_body_length_clean(arm, p_holm=p_holm, out_dir=FIGURES_DIR)
    for path in (*gallery_paths, *clean_paths):
        print("wrote", path)


if __name__ == "__main__":
    main()
