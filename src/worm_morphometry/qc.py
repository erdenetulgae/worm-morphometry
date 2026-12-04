"""Pure quality-control filters: plausibility guard, clump/ring flags, geometric gate."""
from __future__ import annotations

import pandas as pd


def apply_plausibility_guard(
    df: pd.DataFrame,
    factor: float = 3.0,
) -> tuple[pd.DataFrame, int]:
    """Flag objects whose length exceeds ``factor`` times their image's median.

    Sets ``qc_flag`` to ``'long_outlier'`` on offending rows while keeping all rows
    in the returned DataFrame. Returns ``(flagged_df, n_flagged)``.
    """
    out = df.copy()
    if "qc_flag" not in out.columns:
        out["qc_flag"] = ""
    else:
        out["qc_flag"] = out["qc_flag"].fillna("")

    n_flagged = 0
    for _, group in out.groupby("filename"):
        med = group["length_px"].median()
        if pd.notna(med) and med > 0:
            bad = (group["qc_flag"] == "") & (group["length_px"] > factor * med)
            if bad.any():
                out.loc[group.index[bad], "qc_flag"] = "long_outlier"
                n_flagged += int(bad.sum())
    return out, n_flagged


def flag_clumps_and_rings(
    df: pd.DataFrame,
    *,
    branch_threshold: float = 10.0,
) -> pd.DataFrame:
    """Populate ``qc_flag`` with ``'ring_loop'`` and ``'branched_cluster'`` flags."""
    out = df.copy()
    if "qc_flag" not in out.columns:
        out["qc_flag"] = ""
    else:
        out["qc_flag"] = out["qc_flag"].fillna("")

    is_ring = pd.Series(False, index=out.index)
    if "has_cycle" in out.columns:
        is_ring = is_ring | out["has_cycle"].fillna(False).astype(bool)
    if "euler_number" in out.columns:
        is_ring = is_ring | (out["euler_number"] < 1)
    if "n_endpoints" in out.columns and "has_cycle" not in out.columns:
        is_ring = is_ring | (out["n_endpoints"] == 0)

    ring_mask = (out["qc_flag"] == "") & is_ring
    out.loc[ring_mask, "qc_flag"] = "ring_loop"

    if "extra_branch_px" in out.columns:
        branch_mask = (out["qc_flag"] == "") & (out["extra_branch_px"] > branch_threshold)
        out.loc[branch_mask, "qc_flag"] = "branched_cluster"

    return out


def geometric_gate(
    df: pd.DataFrame,
    *,
    branch_threshold: float = 10.0,
    width_factor: float = 1.7,
    area_factor: float = 2.2,
    length_factor: float = 2.5,
) -> pd.DataFrame:
    """Apply the full deterministic geometric QC gate.

    The three rules run in the order ``docs/METHODS.md`` documents them:

    1. per-image plausibility - an object longer than 3x its own image's median;
    2. rings and branched clumps - a skeleton cycle, or skeleton off the longest path;
    3. per-condition size clumps - width, area or length far above the condition median.

    Each rule only touches objects the previous ones left unflagged.
    """
    out, _ = apply_plausibility_guard(df, factor=3.0)
    out = flag_clumps_and_rings(out, branch_threshold=branch_threshold)
    unflagged = out[out["qc_flag"] == ""]
    if unflagged.empty:
        return out

    groups = (
        unflagged.groupby("condition")
        if "condition" in out.columns
        else [(None, unflagged)]
    )
    for _, group in groups:
        bad = pd.Series(False, index=group.index)
        if "width_px" in group.columns:
            w_med = group["width_px"].median()
            if pd.notna(w_med):
                bad = bad | (group["width_px"] > width_factor * w_med)
        if "area_px" in group.columns:
            a_med = group["area_px"].median()
            if pd.notna(a_med):
                bad = bad | (group["area_px"] > area_factor * a_med)
        if "length_px" in group.columns:
            l_med = group["length_px"].median()
            if pd.notna(l_med):
                bad = bad | (group["length_px"] > length_factor * l_med)
        out.loc[group.index[bad], "qc_flag"] = "size_clump"

    return out
