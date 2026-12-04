#!/usr/bin/env python3
"""
12_phenotype_heterogeneity.py

For a PARTIALLY penetrant RNAi phenotype the interesting quantity is not the mean but
HETEROGENEITY: how spread the population is, and what fraction has crossed into the
phenotype.

DIRECTION MATTERS: the metric is BL/BW = length/width, so a DUMPY animal has a LOWER
value. Affected animals therefore sit in the LOW tail, and the affected mixture
component is the one whose mean falls BELOW the EV reference median. (An earlier draft
got this backwards and also used a KDE grid of 0.04-0.19 for values that actually run
9-15, so both are fixed here.)

Per strain (EV vs dpy-5) on the 215 blinded-QC worms:
  * spread: SD, IQR, CV of BL/BW, bootstrap CI on SD (resampled over animals)
  * variance homogeneity: Brown-Forsythe (Levene on medians) EV vs dpy-5
  * penetration as a mixture: 2-component 1-D Gaussian mixture (EM); report both
    components and the weight of the component on the dumpy side of the EV median,
    plus dBIC against a single Gaussian
  * tail load on BOTH sides: % below EV p5 (dumpy side) and % above EV p95 (elongated side)

CAVEAT printed in the output: n = 1 plate per condition, so between-plate variance is
unidentifiable. These are within-plate population descriptors, not treatment effects.

Interpreter: .venv/bin/python pipeline/12_phenotype_heterogeneity.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "worm-morphometry"
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.paths import FIGURES_DIR, TABLES_DIR, dpy_conditions, dpy_strain_pairs

SEED = 20261127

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


def gmm1d_em(x, k=2, iters=800, seed=SEED):
    """1-D Gaussian mixture EM. Returns (weights, means, sds) sorted by mean ascending."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float64)
    qs = np.linspace(0, 100, k + 2)[1:-1]
    mu = np.percentile(x, qs) + rng.normal(0, 1e-3, k)
    sd = np.full(k, x.std() + 1e-6)
    w = np.full(k, 1.0 / k)
    for _ in range(iters):
        comp = np.array([w[j] * stats.norm.pdf(x, mu[j], max(sd[j], 1e-9)) for j in range(k)])
        r = comp / (comp.sum(0) + 1e-300)
        nk = r.sum(1)
        mu_new = (r * x).sum(1) / np.maximum(nk, 1e-9)
        sd_new = np.sqrt((r * (x - mu_new[:, None]) ** 2).sum(1) / np.maximum(nk, 1e-9)) + 1e-9
        w_new = nk / len(x)
        done = np.allclose(mu_new, mu, atol=1e-9) and np.allclose(w_new, w, atol=1e-9)
        mu, sd, w = mu_new, sd_new, w_new
        if done:
            break
    ll = float(np.log(np.sum([w[j] * stats.norm.pdf(x, mu[j], max(sd[j], 1e-9))
                              for j in range(k)], axis=0) + 1e-300).sum())
    order = np.argsort(mu)
    return w[order], mu[order], sd[order], ll


def bic(ll, n, k_params):
    return -2 * ll + k_params * np.log(n)


def boot_sd(x, n_boot=4000, seed=SEED):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    vals = [np.std(rng.choice(x, size=len(x), replace=True), ddof=1) for _ in range(n_boot)]
    return float(np.std(x, ddof=1)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    rows = load()
    by = {}
    for c, v in rows:
        by.setdefault(c, []).append(v)
    by = {k: np.array(v) for k, v in by.items()}

    ref = {}
    for strain, c_ev, _ in STRAINS:
        x = by.get(c_ev, np.array([]))
        ref[strain] = (float(np.median(x)), float(np.percentile(x, 5)), float(np.percentile(x, 95)))

    L = []
    L.append(f"{len(rows)} blinded-QC worms. n = 1 plate per condition: between-plate variance is NOT identifiable.")
    L.append("BL/BW = length/width, so DUMPY = LOW value; affected animals sit in the LOW tail.")
    L.append("")
    hdr = (f"{'cond':>5} {'role':>6} {'n':>4} {'median':>7} {'SD':>7} {'95% CI on SD':>18} "
           f"{'IQR':>7} {'CV%':>6} {'%<EVp5':>7} {'%>EVp95':>8}")
    L.append(hdr)
    summary = {}
    for strain, c_ev, c_dpy in STRAINS:
        ev_med, ev_p5, ev_p95 = ref[strain]
        for cond, role in ((c_ev, "EV"), (c_dpy, "dpy-5")):
            x = by.get(cond, np.array([]))
            if not len(x):
                continue
            sd, lo, hi = boot_sd(x)
            iqr = float(np.percentile(x, 75) - np.percentile(x, 25))
            cv = 100 * sd / float(np.mean(x))
            low = 100 * float((x < ev_p5).mean())
            high = 100 * float((x > ev_p95).mean())
            summary[(strain, role)] = dict(x=x, sd=sd, lo=lo, hi=hi, cond=cond)
            L.append(f"{cond:>5} {role:>6} {len(x):>4} {np.median(x):>7.3f} {sd:>7.4f} "
                     f"{'[' + format(lo, '.3f') + ',' + format(hi, '.3f') + ']':>18} "
                     f"{iqr:>7.3f} {cv:>6.1f} {low:>6.1f}% {high:>7.1f}%")
        L.append(f"       {strain} EV reference: median={ev_med:.3f}  p5={ev_p5:.3f}  p95={ev_p95:.3f}")
        L.append("")

    L.append("Brown-Forsythe (variance homogeneity, EV vs dpy-5):")
    bf = {}
    for strain, c_ev, c_dpy in STRAINS:
        a, b = by.get(c_ev, np.array([])), by.get(c_dpy, np.array([]))
        if len(a) < 3 or len(b) < 3:
            continue
        W, p = stats.levene(a, b, center="median")
        ratio = float(np.var(b, ddof=1) / np.var(a, ddof=1))
        bf[strain] = (W, p, ratio)
        L.append(f"  {strain:>8}: W={W:6.3f}  p={p:.4g}  variance ratio (dpy-5/EV) = {ratio:.2f}x")
    L.append("")

    L.append("Two-component Gaussian mixture on the dpy-5 group (dumpy-side = mean below EV median):")
    gmm = {}
    for strain, c_ev, c_dpy in STRAINS:
        x = by.get(c_dpy, np.array([]))
        if len(x) < 10:
            continue
        ev_med = ref[strain][0]
        w, mu, sd, ll = gmm1d_em(x, 2)
        ll1 = float(stats.norm.logpdf(x, x.mean(), x.std(ddof=1) + 1e-9).sum())
        d_bic = bic(ll1, len(x), 2) - bic(ll, len(x), 5)   # positive = 2-comp preferred
        # A component counts as affected only if it clears a 10% effect size below the EV
        # median. Without this, a 2-component fit will always split the data and label
        # whichever half is marginally lower as "dumpy", even in a non-responder.
        cut = ev_med * 0.90
        affected = float(sum(w[i] for i in range(2) if mu[i] < cut))
        gmm[strain] = dict(w=w, mu=mu, sd=sd, d_bic=d_bic, affected=affected, ev_med=ev_med)
        comp = "  |  ".join(f"mu={mu[i]:.2f} sd={sd[i]:.2f} w={w[i]*100:.0f}%{' (DUMPY)' if mu[i] < cut else ''}"
                            for i in range(2))
        L.append(f"  {strain:>8}: {comp}")
        L.append(f"{'':>10} affected fraction (mean >10% below EV median) = {affected*100:.1f}%   "
                 f"dBIC(2 vs 1 component) = {d_bic:+.1f}")
    L.append("")
    L.append("Read: a partial-but-penetrant clone inflates variance and puts an identifiable")
    L.append("minority or majority component on the dumpy side of the control median. A clone that")
    L.append("does nothing leaves variance and both tails at control levels. Quote the affected")
    L.append("fraction and the variance ratio, and state the n=1 plate limitation.")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    txt = "\n".join(L)
    (TABLES_DIR / "heterogeneity_report.txt").write_text(txt + "\n")
    print(txt)

    # ---------------- figure ----------------
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.linewidth": 1.0})
    lo_x = min(v.min() for v in by.values()) - 1.0
    hi_x = max(v.max() for v in by.values()) + 1.0
    grid = np.linspace(lo_x, hi_x, 600)

    fig = plt.figure(figsize=(12.4, 7.6), facecolor="white", constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.15, 1.0])

    for j, (strain, c_ev, c_dpy) in enumerate(STRAINS):
        ax = fig.add_subplot(gs[0, j])
        ev_med = ref[strain][0]
        ax.axvline(ev_med, color="#444444", lw=1.1, ls="--", zorder=0)
        ax.text(ev_med, ax.get_ylim()[1], " EV med", rotation=90, va="top", ha="left", fontsize=7.5, color="#444444")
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
                ax.plot(grid, g["w"][i] * stats.norm.pdf(grid, g["mu"][i], g["sd"][i]),
                        color="#8b0033" if g["mu"][i] < ev_med * 0.90 else "#999999", lw=1.3, ls="--")
            ax.text(0.97, 0.95,
                    f"dumpy side {g['affected']*100:.0f}%\ndBIC {g['d_bic']:+.1f}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8.5, family="monospace",
                    bbox=dict(facecolor="white", alpha=0.9, edgecolor="#cccccc", pad=3))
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
    for strain, c_ev, c_dpy in STRAINS:
        for role, col in (("EV", COL_EV), ("dpy-5", COL_DPY)):
            s = summary.get((strain, role))
            if not s:
                continue
            labels.append(f"{strain} {role}"); sds.append(s["sd"]); los.append(s["lo"]); his.append(s["hi"]); cols.append(col)
    ypos = np.arange(len(labels))
    ax.barh(ypos, sds, color=cols, alpha=0.72)
    ax.errorbar(sds, ypos, xerr=[np.array(sds) - np.array(los), np.array(his) - np.array(sds)],
                fmt="none", ecolor="#222222", elinewidth=1.2, capsize=3)
    ax.set_yticks(ypos); ax.set_yticklabels(labels, fontsize=8.5); ax.invert_yaxis()
    ax.set_xlabel("SD of BL/BW (bootstrap 95% CI)", fontsize=9.5)
    ax.set_title("Spread", fontsize=11, fontweight="bold", loc="left")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    ax = fig.add_subplot(gs[1, 1])
    names = [s for s, _, _ in STRAINS if s in bf]
    ratios = [bf[s][2] for s in names]
    ps = [bf[s][1] for s in names]
    xs = np.arange(len(names))
    ax.bar(xs, ratios, color=COL_DPY, alpha=0.72, width=0.55)
    ax.axhline(1.0, color="#555555", lw=1.0, ls="--")
    for i, (r, p) in enumerate(zip(ratios, ps)):
        ax.text(i, r + 0.03, f"p={p:.3f}" if p >= 1e-3 else f"p={p:.1e}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, max(ratios) * 1.25)
    ax.set_ylabel("variance ratio (dpy-5 / EV)", fontsize=9.5)
    ax.set_title("Variance inflation", fontsize=11, fontweight="bold", loc="left")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    ax = fig.add_subplot(gs[1, 2])
    bins = np.linspace(lo_x, hi_x, 22)
    hist_series = [(STRAINS[0][1], COL_EV, f"{STRAINS[0][0]} EV")] + [
        (c_dpy, col, f"{strain.removeprefix('Strain ')} dpy-5")
        for (strain, _, c_dpy), col in zip(STRAINS, (COL_DPY, "#7b3294", "#1a9850"))
    ]
    for cond, col, lab in hist_series:
        x = by.get(cond, np.array([]))
        if len(x):
            ax.hist(x, bins=bins, histtype="step", lw=1.6, color=col, label=f"{lab} (n={len(x)})")
    ax.set_xlabel("BL/BW   (low = dumpy)", fontsize=9.5)
    ax.set_ylabel("animals", fontsize=9.5)
    ax.set_title("Distributions", fontsize=11, fontweight="bold", loc="left")
    ax.legend(fontsize=8, frameon=False)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    fig.suptitle("Phenotype heterogeneity (BL/BW, 215 blinded-QC worms, 2.5x; n=1 plate per condition)",
                 fontsize=12, fontweight="bold")
    png = FIGURES_DIR / "fig_phenotype_heterogeneity.png"
    fig.savefig(png, dpi=300)
    fig.savefig(FIGURES_DIR / "fig_phenotype_heterogeneity.svg", metadata={"Date": None})
    print("wrote", png)
    print("wrote", TABLES_DIR / "heterogeneity_report.txt")


if __name__ == "__main__":
    main()