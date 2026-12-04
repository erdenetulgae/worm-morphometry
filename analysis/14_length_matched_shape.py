#!/usr/bin/env python3
"""
14_length_matched_shape.py

The BL/BW phenotype depends on the length:width ratio, and length is strongly stage-dependent.
So a BL/BW difference between two plates can be pure stage composition. The decisive test is a
LENGTH-MATCHED comparison: bin animals by length (pooled within a strain pair) and compare
WIDTH within bins. If, at the same length, RNAi animals are narrower or wider, that is a real
shape effect. If not, the BL/BW difference is stage composition, not a phenotype.

Also reports the length distribution itself per condition, since a stage shift shows up there.

Interpreter: .venv/bin/python pipeline/14_length_matched_shape.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path("/home/edel/research/rnai-practical")
OUT = ROOT / "results_twardis"
STRAINS = [("N2", "C8", "C9"), ("Strain A", "C12", "C13"), ("Strain B", "C16", "C17")]


def load():
    dec = {r["obj_id"]: r["decision"] for r in csv.DictReader((OUT / "manual_qc_decisions.csv").open())}
    rows = []
    for r in csv.DictReader((OUT / "dpy_25x_revised_per_object.csv").open()):
        oid = r["filename"].rsplit(".", 1)[0] + "__obj" + str(int(r["object_label"])).zfill(2)
        if dec.get(oid) != "keep":
            continue
        if r["condition"] not in {"C8", "C9", "C12", "C13", "C16", "C17"}:
            continue
        rows.append(dict(cond=r["condition"], L=float(r["length_px"]), W=float(r["width_px"]),
                         A=float(r["area_px"])))
    return rows


PPU = 3.7908  # px/um at 2.5x


def main():
    rows = load()
    L = []
    L.append("units: px at the working resolution; divide by 3.7908 for um at 2.5x")
    L.append("")
    L.append("length distribution per condition (a stage shift shows up here first):")
    L.append(f"  {'cond':>5} {'n':>4} {'L p10':>8} {'L med':>8} {'L p90':>8} {'W med':>8} {'A med':>10}")
    for c in ("C8", "C9", "C12", "C13", "C16", "C17"):
        g = [r for r in rows if r["cond"] == c]
        lv = np.array([r["L"] for r in g])
        wv = np.array([r["W"] for r in g])
        av = np.array([r["A"] for r in g])
        L.append(f"  {c:>5} {len(g):>4} {np.percentile(lv, 10):>8.1f} {np.median(lv):>8.1f} "
                 f"{np.percentile(lv, 90):>8.1f} {np.median(wv):>8.2f} {np.median(av):>10.1f}")
    for strain, a, b in STRAINS:
        la = np.array([r["L"] for r in rows if r["cond"] == a])
        lb = np.array([r["L"] for r in rows if r["cond"] == b])
        p = stats.mannwhitneyu(lb, la, alternative="two-sided")[1]
        L.append(f"  {strain:>8}: length {a} med {np.median(la):.0f} vs {b} med {np.median(lb):.0f}  "
                 f"p={p:.2g}  ratio {np.median(lb)/np.median(la):.3f}")

    L.append("")
    L.append("=" * 92)
    L.append("LENGTH-MATCHED WIDTH (within pooled-length quartiles)")
    L.append("  If width differs at matched length, the shape change is real and not stage composition.")
    L.append("=" * 92)
    for strain, a, b in STRAINS:
        ra = [r for r in rows if r["cond"] == a]
        rb = [r for r in rows if r["cond"] == b]
        pool_L = np.array([r["L"] for r in ra + rb])
        edges = np.percentile(pool_L, [0, 25, 50, 75, 100])
        L.append(f"  {strain} ({a} EV n={len(ra)} vs {b} dpy-5 n={len(rb)})")
        L.append(f"    {'len bin (px)':>16} {'n EV':>5} {'n dpy':>6} {'W EV':>7} {'W dpy':>7} "
                 f"{'W dpy/EV':>9} {'BL/BW EV':>9} {'BL/BW dpy':>10} {'p(W)':>8}")
        for i in range(4):
            lo, hi = edges[i], edges[i + 1]
            ga = [r for r in ra if lo <= r["L"] <= hi] if i == 3 else [r for r in ra if lo <= r["L"] < hi]
            gb = [r for r in rb if lo <= r["L"] <= hi] if i == 3 else [r for r in rb if lo <= r["L"] < hi]
            if len(ga) < 3 or len(gb) < 3:
                L.append(f"    [{lo:6.0f},{hi:6.0f}] {len(ga):>5} {len(gb):>6}   (too few)")
                continue
            wa = np.array([r["W"] for r in ga])
            wb = np.array([r["W"] for r in gb])
            ba = np.array([r["L"] / r["W"] for r in ga])
            bb = np.array([r["L"] / r["W"] for r in gb])
            p = stats.mannwhitneyu(wb, wa, alternative="two-sided")[1]
            L.append(f"    [{lo:6.0f},{hi:6.0f}] {len(ga):>5} {len(gb):>6} {np.median(wa):>7.2f} "
                     f"{np.median(wb):>7.2f} {np.median(wb)/np.median(wa):>9.3f} "
                     f"{np.median(ba):>9.2f} {np.median(bb):>10.2f} {p:>8.2g}")
        L.append("")

    txt = "\n".join(L)
    (OUT / "length_matched_shape.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()