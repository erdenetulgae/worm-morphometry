#!/usr/bin/env python3
"""Sensitivity bound: how much would counting every rejected mask shift the dpy-5 phenotype?"""
from __future__ import annotations

import statistics as st

from worm_morphometry.arm import load_25x_reviewed
from worm_morphometry.config import dpy_conditions, dpy_strain_pairs
from worm_morphometry.statistics import mannwhitney


def _med(vals: list[float]) -> float:
    return st.median(vals) if vals else float("nan")


def main() -> None:
    dpy_conds = dpy_conditions()
    dpy_set = set(dpy_conds)
    df = load_25x_reviewed(keep_only=False)
    df = df[df["condition"].isin(dpy_set)].copy()
    df["blbw"] = df["length_px"] / df["width_px"]
    df["qc_flag"] = df["qc_flag"].fillna("").astype(str).str.strip()

    strains = dpy_strain_pairs()
    pool: dict[str, list[float]] = {}

    print("BOUND: what if every rejected mask were a genuine single worm?")
    print("")
    print(
        "%-9s %-6s %5s %8s %5s %8s %8s %9s"
        % ("strain", "cond", "nK", "medK", "nR", "medR", "pooledN", "pooledMed")
    )
    for strain, a, b in strains:
        for c in (a, b):
            sub = df[df["condition"] == c]
            k_vals = sub.loc[sub["keep"], "blbw"].tolist()
            r_vals = sub.loc[~sub["keep"], "blbw"].tolist()
            p_vals = k_vals + r_vals
            pool[c] = p_vals
            print(
                "%-9s %-6s %5d %8.3f %5d %8.3f %8d %9.3f"
                % (strain, c, len(k_vals), _med(k_vals), len(r_vals), _med(r_vals), len(p_vals), _med(p_vals))
            )

    print("")
    print("dpy-5 comparison: kept-only vs worst-case (all rejects counted)")
    for strain, a, b in strains:
        k_ev = df.loc[(df["condition"] == a) & df["keep"], "blbw"].tolist()
        k_dpy = df.loc[(df["condition"] == b) & df["keep"], "blbw"].tolist()
        rc = _med(k_dpy) / _med(k_ev)
        rw = _med(pool[b]) / _med(pool[a])
        _, pc = mannwhitney(k_dpy, k_ev)
        _, pw = mannwhitney(pool[b], pool[a])
        print(
            "%-9s kept %2d vs %2d ratio=%.3f p=%.3g | worst %2d vs %2d ratio=%.3f p=%.3g | ratio shift %+.3f"
            % (strain, len(k_ev), len(k_dpy), rc, pc, len(pool[a]), len(pool[b]), rw, pw, rw - rc)
        )

    print("")
    print("recoverable-single-worm candidates per condition:")
    rej_df = df[~df["keep"]]
    for c in dpy_conds:
        sub = rej_df[rej_df["condition"] == c]
        rings = int((sub["qc_flag"] == "ring_loop").sum())
        y3 = int(((sub["qc_flag"] == "branched_cluster") & (sub["n_endpoints"] == 3)).sum())
        poolmed = _med(sub["blbw"].tolist())
        print(
            "   %-5s rejects=%2d rings=%d Y3=%2d  rejected med blbw=%.3f"
            % (c, len(sub), rings, y3, poolmed)
        )


if __name__ == "__main__":
    main()
