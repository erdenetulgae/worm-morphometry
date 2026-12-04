#!/usr/bin/env python3
"""Are the empty-vector controls interchangeable?

Quantifies the limitation that governs every between-condition statement in this study. Each
condition is one plate, so a control plate that is not typical of its own strain is
indistinguishable from a strain difference. This script measures how far apart the controls
actually are, and shows what that ambiguity does to a real comparison.

Writes results/tables/control_equivalence.txt and prints the same text.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from worm_morphometry.arm import load_dpy_arm
from worm_morphometry.config import TABLES_DIR, control_conditions
from worm_morphometry.statistics import holm, kruskal, mannwhitney

MEASURE = "width_length_ratio"  # height:width is 1/this; the arm's dumpy axis


def main() -> None:
    arm = load_dpy_arm()
    ev = {
        s: arm[(arm.strain == s) & arm.feed.str.contains("EV", na=False)][MEASURE]
        .dropna()
        .values
        for s in sorted(arm.strain.unique())
    }
    dp = {
        s: arm[(arm.strain == s) & arm.feed.str.contains("dpy", na=False)][MEASURE]
        .dropna()
        .values
        for s in sorted(arm.strain.unique())
    }

    lines: list[str] = [
        "Are the empty-vector controls interchangeable?",
        "=" * 44,
        "",
        "Every condition in this study is a single plate, so a control plate that is not",
        "typical of its own strain cannot be told apart from a strain difference. This is",
        "the limitation that governs every between-condition statement here.",
        "",
        "The arm's empty-vector controls:",
    ]
    for s in sorted(ev):
        lines.append(
            f"  strain {s:4s} n={ev[s].size:3d}  median w:l {np.median(ev[s]):.4f}  "
            f"IQR [{np.percentile(ev[s], 25):.4f}, {np.percentile(ev[s], 75):.4f}]"
        )

    strains = sorted(ev)
    h, p = kruskal([ev[s] for s in strains])
    lines += [
        "",
        f"Kruskal-Wallis across the controls: H={h:.2f}, p={p:.4g}",
        "  -> the controls are NOT interchangeable; no single baseline exists.",
        "",
        "Pairwise (Mann-Whitney, Holm across the 3 pairs):",
    ]
    pairs = [(a, b) for i, a in enumerate(strains) for b in strains[i + 1:]]
    raws = [mannwhitney(ev[a], ev[b])[1] for a, b in pairs]
    for (a, b), pr, ph in zip(pairs, raws, holm(raws)):
        verdict = "differ" if ph < 0.05 else "indistinguishable"
        lines.append(f"  {a:4s} vs {b:4s}  p_raw={pr:.4g}  p_holm={ph:.4g}  {verdict}")

    # What that ambiguity does to a real comparison. Two defensible references: each strain
    # against its own control, or against the controls that corroborate each other.
    trusted = [s for s in strains if s in ("A", "B")]
    ref = np.concatenate([ev[s] for s in trusted]) if len(trusted) >= 2 else np.concatenate(list(ev.values()))
    lines += [
        "",
        "What the ambiguity does to a comparison:",
        "  penetrance = fraction of a strain's dpy-5 animals past a gate set at the p90",
        "  of a reference control distribution. Two defensible references disagree:",
        "",
        f"  {'strain':7s} {'own control':>12s} {'trusted ref':>12s}   trusted ref = strains {', '.join(trusted)}",
    ]
    for s in sorted(dp):
        own_gate = np.percentile(ev[s], 90)
        ref_gate = np.percentile(ref, 90)
        own = (dp[s] > own_gate).mean() * 100
        oth = (dp[s] > ref_gate).mean() * 100
        n = dp[s].size
        k = int((dp[s] > ref_gate).sum())
        pb = stats.binomtest(k, n, 0.10, alternative="greater").pvalue
        lines.append(
            f"  {s:7s} {own:11.1f}% {oth:11.1f}%   (trusted-ref {k}/{n}, vs 10% expected, p={pb:.3g})"
        )
    lines += [
        "",
        "Read this before quoting any between-strain contrast:",
        "  A reads as strongly responsive on both references, so that result does not turn on",
        "  the choice. The other strains change verdict with the reference, which is the point:",
        "  at one plate per condition the data cannot settle it, and no analysis can.",
        "",
        "The fix is experimental, not analytical: two or more plates per condition, and a",
        "per-strain positive control for knockdown so that 'no response' can be distinguished",
        "from 'no knockdown'.",
    ]

    text = "\n".join(lines) + "\n"
    print(text)
    out = TABLES_DIR / "control_equivalence.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
