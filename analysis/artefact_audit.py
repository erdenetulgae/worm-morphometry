#!/usr/bin/env python3
"""Adversarial audit of BL/BW phenotype claims: fusion artefact, width quantisation, exclusion bias."""
from __future__ import annotations

import numpy as np

from worm_morphometry.arm import load_25x_reviewed
from worm_morphometry.config import TABLES_DIR, dpy_strain_pairs
from worm_morphometry.statistics import mannwhitney


def main() -> None:
    df = load_25x_reviewed(keep_only=False)
    df["blbw"] = np.where(df["width_px"] != 0, df["length_px"] / df["width_px"], np.nan)
    df["blbw_area"] = np.where(df["area_px"] != 0, (df["length_px"] ** 2) / df["area_px"], np.nan)

    kept = df[df["keep"]].copy()
    rej = df[~df["keep"]].copy()
    strains = dpy_strain_pairs()

    lines = [
        f"{len(df)} masks: {len(kept)} kept, {len(rej)} rejected",
        "",
        "=" * 78,
        "1. FUSION ARTEFACT in the elongated tail",
        "=" * 78,
    ]
    for strain, c_ev, c_dpy in strains:
        ev = kept.loc[kept["condition"] == c_ev, "blbw"].to_numpy()
        dp = kept[kept["condition"] == c_dpy]
        if not len(ev) or dp.empty:
            continue
        p95 = float(np.percentile(ev, 95))
        tail = dp[dp["blbw"] > p95].sort_values("blbw", ascending=False)
        med_l = float(dp["length_px"].median())
        med_a = float(dp["area_px"].median())
        lines.append(f"  {strain} ({c_dpy}): EV p95 = {p95:.3f}; {len(tail)}/{len(dp)} kept animals above it")
        if tail.empty:
            lines.append("     (none)")
        else:
            top_tail = tail.head(6)
            for r in top_tail.itertuples(index=False):
                br = max(0.0, float(r.extra_branch_px))
                lines.append(
                    f"     {r.obj_id:32s} blbw={r.blbw:6.3f}  "
                    f"L={r.length_px:6.1f} ({r.length_px / med_l:.2f}x)  "
                    f"A={r.area_px:8.1f} ({r.area_px / med_a:.2f}x)  "
                    f"branch={br:.0f} ep={int(r.n_endpoints)}"
                )

    lines.append("")
    lines.append("  A fused end-to-end double shows BOTH length ~2x AND area ~2x. Pure stage/age")
    lines.append("  differences move length and width together, i.e. along the growth diagonal.")
    lines.append("")
    lines.append(f"  {'cond':>5} {'role':>6} {'n':>4} {'med L':>8} {'med A':>9} {'n L>1.6x':>9} {'n A>1.6x':>9}")
    for _, c_ev, c_dpy in strains:
        for cond, role in ((c_ev, "EV"), (c_dpy, "dpy-5")):
            g = kept[kept["condition"] == cond]
            if g.empty:
                continue
            mlen = float(g["length_px"].median())
            marea = float(g["area_px"].median())
            big_l = int((g["length_px"] > 1.6 * mlen).sum())
            big_a = int((g["area_px"] > 1.6 * marea).sum())
            lines.append(f"  {cond:>5} {role:>6} {len(g):>4} {mlen:>8.1f} {marea:>9.1f} {big_l:>9} {big_a:>9}")

    lines.append("")
    lines.append("=" * 78)
    lines.append("2. WIDTH QUANTISATION: does the group difference survive an independent estimator?")
    lines.append("=" * 78)
    lines.append(f"  {'strain':>8} {'metric':>12} {'EV med':>8} {'dpy med':>8} {'ratio':>7} {'p (MWU)':>10}")
    for strain, c_ev, c_dpy in strains:
        for key, name in (("blbw", "DT width"), ("blbw_area", "area/length")):
            a = kept.loc[kept["condition"] == c_ev, key].dropna().to_numpy()
            b = kept.loc[kept["condition"] == c_dpy, key].dropna().to_numpy()
            if len(a) < 3 or len(b) < 3:
                continue
            _, p = mannwhitney(b, a)
            lines.append(
                f"  {strain:>8} {name:>12} {np.median(a):>8.3f} {np.median(b):>8.3f} "
                f"{np.median(b) / np.median(a):>7.3f} {p:>10.2g}"
            )

    lines.append("")
    lines.append("=" * 78)
    lines.append("3. EXCLUSION BIAS: are the animals we dropped different from the ones we kept?")
    lines.append("=" * 78)
    lines.append(
        f"  {'cond':>5} {'kept':>5} {'rej':>4} {'kept med L':>11} {'rej med L':>10} "
        f"{'kept blbw':>10} {'rej blbw':>9} {'p(L)':>9} {'p(blbw)':>9}"
    )
    for _, c_ev, c_dpy in strains:
        for cond in (c_ev, c_dpy):
            k = kept[kept["condition"] == cond]
            j = rej[rej["condition"] == cond]
            if len(k) < 3:
                continue
            k_l = k["length_px"].to_numpy()
            j_l = j["length_px"].to_numpy()
            k_b = k["blbw"].to_numpy()
            j_b = j["blbw"].to_numpy()
            p_l = mannwhitney(k_l, j_l)[1] if len(j_l) >= 3 else float("nan")
            p_b = mannwhitney(k_b, j_b)[1] if len(j_b) >= 3 else float("nan")
            lines.append(
                f"  {cond:>5} {len(k):>5} {len(j):>4} {np.median(k_l):>11.1f} "
                f"{(np.median(j_l) if len(j_l) else float('nan')):>10.1f} "
                f"{np.median(k_b):>10.3f} "
                f"{(np.median(j_b) if len(j_b) else float('nan')):>9.3f} "
                f"{p_l:>9.2g} {p_b:>9.2g}"
            )

    lines.append("")
    lines.append("  Rejected objects are expected to be LONGER (merged clumps) since fragments are")
    lines.append("  short. A condition with a large rejected pile therefore contributes only a")
    lines.append("  filtered subset of that plate to the phenotype estimate.")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    txt = "\n".join(lines)
    (TABLES_DIR / "artefact_audit.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
