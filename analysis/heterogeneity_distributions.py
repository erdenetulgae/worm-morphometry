#!/usr/bin/env python3
"""Heterogeneity distributions: Scott-bandwidth KDE, rug plot and Silverman unimodality test."""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.signal import find_peaks

from worm_morphometry.arm import load_dpy_arm
from worm_morphometry.config import FIGURES_DIR, dpy_strain_pairs
from worm_morphometry.figures import figure_heterogeneity_rug


def _silverman_hcrit(xx: np.ndarray, grid: np.ndarray, k: int) -> float:
    def nmodes(bw: float) -> int:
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


def silverman_p(
    x: np.ndarray,
    k: int = 1,
    reps: int = 100,
    seed: int = 20261127,
) -> tuple[float, float]:
    """Silverman test for at most k modes. Returns (h_crit, p)."""
    std = x.std()
    grid = np.linspace(x.min() - 4 * std, x.max() + 4 * std, 1200)
    h0 = _silverman_hcrit(x, grid, k)
    rng = np.random.default_rng(seed)
    kde0 = stats.gaussian_kde(x, bw_method=h0)
    cnt = 0
    for _ in range(reps):
        xs = kde0.resample(len(x), seed=rng)[0]
        if _silverman_hcrit(xs, grid, k) > h0:
            cnt += 1
    return h0, (cnt + 1) / (reps + 1)


def main() -> None:
    df = load_dpy_arm()
    strains = dpy_strain_pairs()

    by = {
        str(cond): np.sort((group["length_px"] / group["width_px"]).to_numpy(dtype=np.float64))
        for cond, group in df.groupby("condition", sort=False)
    }

    print("EV reference and dpy-5 tail load:")
    for strain, c_ev, c_dpy in strains:
        ev, dpy = by[c_ev], by[c_dpy]
        p5 = float(np.percentile(ev, 5))
        print(
            "  %-9s EV med=%.3f  p5=%.3f  |  dpy-5 min=%.3f  below p5 = %d/%d (%.1f%%)"
            % (
                strain,
                float(np.median(ev)),
                p5,
                float(dpy.min()),
                int((dpy < p5).sum()),
                len(dpy),
                100 * float((dpy < p5).mean()),
            )
        )
    print()

    print("Silverman test for unimodality (H0: at most 1 mode), 100 bootstrap reps")
    print("%-5s %4s %10s %12s %10s" % ("cond", "n", "h_crit", "p_unimodal", "verdict"))
    for c in [strains[0][1]] + [c_dpy for _, _, c_dpy in strains]:
        x = by[c]
        h0, p = silverman_p(x, 1)
        print(
            "%-5s %4d %10.3f %12.3f %10s"
            % (c, len(x), h0, p, "cannot reject" if p > 0.05 else "REJECT H0")
        )
    print()

    paths = figure_heterogeneity_rug(by, out_dir=FIGURES_DIR)
    print("wrote", paths[0])


if __name__ == "__main__":
    main()
