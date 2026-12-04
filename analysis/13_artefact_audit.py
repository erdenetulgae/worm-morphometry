#!/usr/bin/env python3
"""
13_artefact_audit.py

Adversarial audit of the BL/BW phenotype claims. Three specific threats:

  1. FUSION ARTEFACT: two worms fused END-TO-END have normal width, doubled length and
     doubled area, with TWO endpoints and NO skeleton branch. The geometric gate checks
     branch points, rings and size, so an end-to-end double can pass as a "single long thin
     worm". If the elongated tail is that artefact, it is not biology.
     Test: for animals above the strain EV p95, compare length and area ratios to the
     condition median. A fused double should show length ~2x AND area ~2x.

  2. WIDTH QUANTISATION: width = 2 x distance-transform radius, which is pixel-limited.
     At ~1 px/um and a ~12 px worm a 1 px radius error is ~17% in width, hence ~17% in
     BL/BW. Test: recompute BL/BW from a many-pixel estimator (width = area/length) and
     check whether the group differences survive.

  3. EXCLUSION BIAS: 86 of 301 masks were rejected, and rejections concentrate on dense
     images. If the phenotype itself changes clumping, dropping clumps biases the estimate.
     Test: compare kept vs rejected animals within the same condition.

Interpreter: .venv/bin/python pipeline/13_artefact_audit.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.paths import TABLES_DIR, dpy_strain_pairs

STRAINS = dpy_strain_pairs()


def load_full():
    dec = {r["obj_id"]: r["decision"] for r in csv.DictReader((TABLES_DIR / "manual_qc_decisions.csv").open())}
    rows = []
    for r in csv.DictReader((TABLES_DIR / "dpy_25x_revised_per_object.csv").open()):
        oid = r["filename"].rsplit(".", 1)[0] + "__obj" + str(int(r["object_label"])).zfill(2)
        if oid not in dec:
            continue
        L = float(r["length_px"])
        W = float(r["width_px"])
        A = float(r["area_px"])
        rows.append(dict(
            oid=oid, cond=r["condition"], keep=dec[oid] == "keep",
            L=L, W=W, A=A,
            blbw=L / W if W else np.nan,
            blbw_area=L * L / A if A else np.nan,
            branch=float(r["extra_branch_px"]), n_ep=int(float(r["n_endpoints"])),
        ))
    return rows


def main():
    rows = load_full()
    kept = [r for r in rows if r["keep"]]
    rej = [r for r in rows if not r["keep"]]
    L = []
    L.append(f"{len(rows)} masks: {len(kept)} kept, {len(rej)} rejected")

    L.append("")
    L.append("=" * 78)
    L.append("1. FUSION ARTEFACT in the elongated tail")
    L.append("=" * 78)
    for strain, c_ev, c_dpy in STRAINS:
        ev = np.array([r["blbw"] for r in kept if r["cond"] == c_ev])
        dp = [r for r in kept if r["cond"] == c_dpy]
        if not len(ev) or not dp:
            continue
        p95 = float(np.percentile(ev, 95))
        tail = [r for r in dp if r["blbw"] > p95]
        medL = float(np.median([r["L"] for r in dp]))
        medA = float(np.median([r["A"] for r in dp]))
        L.append(f"  {strain} ({c_dpy}): EV p95 = {p95:.3f}; {len(tail)}/{len(dp)} kept animals above it")
        for r in sorted(tail, key=lambda z: -z["blbw"])[:6]:
            L.append(f"     {r['oid']:32s} blbw={r['blbw']:6.3f}  "
                     f"L={r['L']:6.1f} ({r['L']/medL:.2f}x)  A={r['A']:8.1f} ({r['A']/medA:.2f}x)  "
                     f"branch={r['branch']:.0f} ep={r['n_ep']}")
        if not tail:
            L.append("     (none)")
    L.append("")
    L.append("  A fused end-to-end double shows BOTH length ~2x AND area ~2x. Pure stage/age")
    L.append("  differences move length and width together, i.e. along the growth diagonal.")

    L.append("")
    L.append(f"  {'cond':>5} {'role':>6} {'n':>4} {'med L':>8} {'med A':>9} {'n L>1.6x':>9} {'n A>1.6x':>9}")
    for strain, c_ev, c_dpy in STRAINS:
        for cond, role in ((c_ev, "EV"), (c_dpy, "dpy-5")):
            g = [r for r in kept if r["cond"] == cond]
            if not g:
                continue
            mlen = float(np.median([r["L"] for r in g]))
            marea = float(np.median([r["A"] for r in g]))
            bigL = sum(1 for r in g if r["L"] > 1.6 * mlen)
            bigA = sum(1 for r in g if r["A"] > 1.6 * marea)
            L.append(f"  {cond:>5} {role:>6} {len(g):>4} {mlen:>8.1f} {marea:>9.1f} {bigL:>9} {bigA:>9}")

    L.append("")
    L.append("=" * 78)
    L.append("2. WIDTH QUANTISATION: does the group difference survive an independent estimator?")
    L.append("=" * 78)
    L.append(f"  {'strain':>8} {'metric':>12} {'EV med':>8} {'dpy med':>8} {'ratio':>7} {'p (MWU)':>10}")
    for strain, c_ev, c_dpy in STRAINS:
        for key, name in (("blbw", "DT width"), ("blbw_area", "area/length")):
            a = np.array([r[key] for r in kept if r["cond"] == c_ev])
            b = np.array([r[key] for r in kept if r["cond"] == c_dpy])
            a, b = a[~np.isnan(a)], b[~np.isnan(b)]
            if len(a) < 3 or len(b) < 3:
                continue
            p = stats.mannwhitneyu(b, a, alternative="two-sided")[1]
            L.append(f"  {strain:>8} {name:>12} {np.median(a):>8.3f} {np.median(b):>8.3f} "
                     f"{np.median(b)/np.median(a):>7.3f} {p:>10.2g}")

    L.append("")
    L.append("=" * 78)
    L.append("3. EXCLUSION BIAS: are the animals we dropped different from the ones we kept?")
    L.append("=" * 78)
    L.append(f"  {'cond':>5} {'kept':>5} {'rej':>4} {'kept med L':>11} {'rej med L':>10} "
             f"{'kept blbw':>10} {'rej blbw':>9} {'p(L)':>9} {'p(blbw)':>9}")
    for strain, c_ev, c_dpy in STRAINS:
        for cond in (c_ev, c_dpy):
            k = [r for r in kept if r["cond"] == cond]
            j = [r for r in rej if r["cond"] == cond]
            if len(k) < 3:
                continue
            kL = np.array([r["L"] for r in k])
            jL = np.array([r["L"] for r in j])
            kb = np.array([r["blbw"] for r in k])
            jb = np.array([r["blbw"] for r in j])
            pL = stats.mannwhitneyu(kL, jL, alternative="two-sided")[1] if len(jL) >= 3 else float("nan")
            pb = stats.mannwhitneyu(kb, jb, alternative="two-sided")[1] if len(jb) >= 3 else float("nan")
            L.append(f"  {cond:>5} {len(k):>5} {len(j):>4} {np.median(kL):>11.1f} "
                     f"{(np.median(jL) if len(jL) else float('nan')):>10.1f} "
                     f"{np.median(kb):>10.3f} "
                     f"{(np.median(jb) if len(jb) else float('nan')):>9.3f} "
                     f"{pL:>9.2g} {pb:>9.2g}")
    L.append("")
    L.append("  Rejected objects are expected to be LONGER (merged clumps) since fragments are")
    L.append("  short. A condition with a large rejected pile therefore contributes only a")
    L.append("  filtered subset of that plate to the phenotype estimate.")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    txt = "\n".join(L)
    (TABLES_DIR / "artefact_audit.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
