#!/usr/bin/env python3
"""Phenotype heterogeneity: spread, Brown-Forsythe variance test, 2-component GMM, dBIC and report."""
from __future__ import annotations

import numpy as np
from scipy import stats

from worm_morphometry.arm import load_dpy_arm
from worm_morphometry.config import FIGURES_DIR, TABLES_DIR, dpy_strain_pairs
from worm_morphometry.figures import figure_heterogeneity
from worm_morphometry.statistics import _gmm1d_em, bic_mixture, bootstrap_ci

SEED = 20261127


def main() -> None:
    df = load_dpy_arm()
    strains = dpy_strain_pairs()

    by: dict[str, np.ndarray] = {}
    for cond, group in df.groupby("condition", sort=False):
        by[str(cond)] = (group["length_px"] / group["width_px"]).to_numpy(dtype=np.float64)

    ref: dict[str, tuple[float, float, float]] = {}
    for strain, c_ev, _ in strains:
        x = by.get(c_ev, np.array([]))
        ref[strain] = (
            float(np.median(x)),
            float(np.percentile(x, 5)),
            float(np.percentile(x, 95)),
        )

    lines = [
        f"{len(df)} blinded-QC worms. n = 1 plate per condition: between-plate variance is NOT identifiable.",
        "BL/BW = length/width, so DUMPY = LOW value; affected animals sit in the LOW tail.",
        "",
        (
            f"{'cond':>5} {'role':>6} {'n':>4} {'median':>7} {'SD':>7} {'95% CI on SD':>18} "
            f"{'IQR':>7} {'CV%':>6} {'%<EVp5':>7} {'%>EVp95':>8}"
        ),
    ]
    summary: dict[tuple[str, str], dict] = {}
    for strain, c_ev, c_dpy in strains:
        ev_med, ev_p5, ev_p95 = ref[strain]
        for cond, role in ((c_ev, "EV"), (c_dpy, "dpy-5")):
            x = by.get(cond, np.array([]))
            if not len(x):
                continue
            sd = float(np.std(x, ddof=1))
            lo, hi = bootstrap_ci(x, lambda a: float(np.std(a, ddof=1)), n=4000, seed=SEED)
            iqr = float(np.percentile(x, 75) - np.percentile(x, 25))
            cv = 100 * sd / float(np.mean(x))
            low = 100 * float((x < ev_p5).mean())
            high = 100 * float((x > ev_p95).mean())
            summary[(strain, role)] = dict(x=x, sd=sd, lo=lo, hi=hi, cond=cond)
            lines.append(
                f"{cond:>5} {role:>6} {len(x):>4} {np.median(x):>7.3f} {sd:>7.4f} "
                f"{'[' + format(lo, '.3f') + ',' + format(hi, '.3f') + ']':>18} "
                f"{iqr:>7.3f} {cv:>6.1f} {low:>6.1f}% {high:>7.1f}%"
            )
        lines.append(f"       {strain} EV reference: median={ev_med:.3f}  p5={ev_p5:.3f}  p95={ev_p95:.3f}")
        lines.append("")

    lines.append("Brown-Forsythe (variance homogeneity, EV vs dpy-5):")
    bf: dict[str, tuple[float, float, float]] = {}
    for strain, c_ev, c_dpy in strains:
        a, b = by.get(c_ev, np.array([])), by.get(c_dpy, np.array([]))
        if len(a) < 3 or len(b) < 3:
            continue
        w_stat, p_val = stats.levene(a, b, center="median")
        ratio = float(np.var(b, ddof=1) / np.var(a, ddof=1))
        bf[strain] = (float(w_stat), float(p_val), ratio)
        lines.append(f"  {strain:>8}: W={w_stat:6.3f}  p={p_val:.4g}  variance ratio (dpy-5/EV) = {ratio:.2f}x")
    lines.append("")

    lines.append("Two-component Gaussian mixture on the dpy-5 group (dumpy-side = mean below EV median):")
    gmm: dict[str, dict] = {}
    for strain, c_ev, c_dpy in strains:
        x = by.get(c_dpy, np.array([]))
        if len(x) < 10:
            continue
        ev_med = ref[strain][0]
        w, mu, sd_g, _ = _gmm1d_em(x, 2, iters=800, seed=SEED)
        d_bic = bic_mixture(x, 1, seed=SEED) - bic_mixture(x, 2, seed=SEED)
        cut = ev_med * 0.90
        affected = float(sum(w[i] for i in range(2) if mu[i] < cut))
        gmm[strain] = dict(w=w, mu=mu, sd=sd_g, d_bic=d_bic, affected=affected, ev_med=ev_med)
        comp = "  |  ".join(
            f"mu={mu[i]:.2f} sd={sd_g[i]:.2f} w={w[i] * 100:.0f}%{' (DUMPY)' if mu[i] < cut else ''}"
            for i in range(2)
        )
        lines.append(f"  {strain:>8}: {comp}")
        lines.append(
            f"{'':>10} affected fraction (mean >10% below EV median) = {affected * 100:.1f}%   "
            f"dBIC(2 vs 1 component) = {d_bic:+.1f}"
        )
    lines.append("")
    lines.append("Read: a partial-but-penetrant clone inflates variance and puts an identifiable")
    lines.append("minority or majority component on the dumpy side of the control median. A clone that")
    lines.append("does nothing leaves variance and both tails at control levels. Quote the affected")
    lines.append("fraction and the variance ratio, and state the n=1 plate limitation.")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    txt = "\n".join(lines)
    report_path = TABLES_DIR / "heterogeneity_report.txt"
    report_path.write_text(txt + "\n")
    print(txt)

    fig_paths = figure_heterogeneity(by, ref, summary, bf, gmm, out_dir=FIGURES_DIR)
    print("wrote", fig_paths[0])
    print("wrote", report_path)


if __name__ == "__main__":
    main()
