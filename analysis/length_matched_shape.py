#!/usr/bin/env python3
"""Length-matched width comparison within pooled-length quartiles to separate shape from stage."""
from __future__ import annotations

import numpy as np

from worm_morphometry.arm import load_dpy_arm
from worm_morphometry.config import TABLES_DIR, dpy_conditions, dpy_strain_pairs, px_per_um
from worm_morphometry.statistics import mannwhitney


def main() -> None:
    df = load_dpy_arm()
    strains = dpy_strain_pairs()
    dpy_conds = dpy_conditions()
    ppu = px_per_um(2.5)

    lines = [
        f"units: px at the working resolution; divide by {ppu:.4f} for um at 2.5x",
        "",
        "length distribution per condition (a stage shift shows up here first):",
        f"  {'cond':>5} {'n':>4} {'L p10':>8} {'L med':>8} {'L p90':>8} {'W med':>8} {'A med':>10}",
    ]
    for c in dpy_conds:
        g = df[df["condition"] == c]
        lv = g["length_px"].to_numpy()
        wv = g["width_px"].to_numpy()
        av = g["area_px"].to_numpy()
        lines.append(
            f"  {c:>5} {len(g):>4} {np.percentile(lv, 10):>8.1f} {np.median(lv):>8.1f} "
            f"{np.percentile(lv, 90):>8.1f} {np.median(wv):>8.2f} {np.median(av):>10.1f}"
        )

    for strain, a, b in strains:
        la = df.loc[df["condition"] == a, "length_px"].to_numpy()
        lb = df.loc[df["condition"] == b, "length_px"].to_numpy()
        _, p = mannwhitney(lb, la)
        lines.append(
            f"  {strain:>8}: length {a} med {np.median(la):.0f} vs {b} med {np.median(lb):.0f}  "
            f"p={p:.2g}  ratio {np.median(lb) / np.median(la):.3f}"
        )

    lines.append("")
    lines.append("=" * 92)
    lines.append("LENGTH-MATCHED WIDTH (within pooled-length quartiles)")
    lines.append("  If width differs at matched length, the shape change is real and not stage composition.")
    lines.append("=" * 92)
    for strain, a, b in strains:
        ra = df[df["condition"] == a]
        rb = df[df["condition"] == b]
        pool_l = np.concatenate([ra["length_px"].to_numpy(), rb["length_px"].to_numpy()])
        edges = np.percentile(pool_l, [0, 25, 50, 75, 100])
        lines.append(f"  {strain} ({a} EV n={len(ra)} vs {b} dpy-5 n={len(rb)})")
        lines.append(
            f"    {'len bin (px)':>16} {'n EV':>5} {'n dpy':>6} {'W EV':>7} {'W dpy':>7} "
            f"{'W dpy/EV':>9} {'BL/BW EV':>9} {'BL/BW dpy':>10} {'p(W)':>8}"
        )
        for i in range(4):
            lo, hi = edges[i], edges[i + 1]
            if i == 3:
                ga = ra[(ra["length_px"] >= lo) & (ra["length_px"] <= hi)]
                gb = rb[(rb["length_px"] >= lo) & (rb["length_px"] <= hi)]
            else:
                ga = ra[(ra["length_px"] >= lo) & (ra["length_px"] < hi)]
                gb = rb[(rb["length_px"] >= lo) & (rb["length_px"] < hi)]
            if len(ga) < 3 or len(gb) < 3:
                lines.append(f"    [{lo:6.0f},{hi:6.0f}] {len(ga):>5} {len(gb):>6}   (too few)")
                continue
            wa = ga["width_px"].to_numpy()
            wb = gb["width_px"].to_numpy()
            ba = (ga["length_px"] / ga["width_px"]).to_numpy()
            bb = (gb["length_px"] / gb["width_px"]).to_numpy()
            _, p = mannwhitney(wb, wa)
            lines.append(
                f"    [{lo:6.0f},{hi:6.0f}] {len(ga):>5} {len(gb):>6} {np.median(wa):>7.2f} "
                f"{np.median(wb):>7.2f} {np.median(wb) / np.median(wa):>9.3f} "
                f"{np.median(ba):>9.2f} {np.median(bb):>10.2f} {p:>8.2g}"
            )
        lines.append("")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    txt = "\n".join(lines)
    (TABLES_DIR / "length_matched_shape.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
