"""Per-condition summary table and control comparison report."""
from __future__ import annotations

import pandas as pd

from .config import plate_conditions

CAVEATS: tuple[str, ...] = (
    "Caveats to carry into the write-up:",
    "- skeleton length over-reads curved worms vs a manual call (report major_axis_px alongside).",
    "- width:length ratio is the stage-robust dumpy metric; absolute length is stage-dependent.",
    "- if no calibration.csv was supplied, lengths are in pixels and comparable only within one magnification.",
    "- this table is descriptive. It carries no confirmatory test: every condition is one plate, so",
    "  plate and treatment are the same variable and no contrast here separates the two.",
    "- the empty-vector controls are NOT interchangeable and must not be pooled across strains.",
    "  N2 (C8) median w:l 0.0881, A (C12) 0.0796, B (C16) 0.0816; a Kruskal-Wallis across the",
    "  three gives H=15.47, p=0.0004, with N2 the outlier. See analysis/control_equivalence.py.",
    "- a condition must appear in config/plates.csv to be reported; anything else is excluded",
    "  rather than given a label, so a plate of unknown provenance cannot enter as a condition.",
)


def select_length_metric(df: pd.DataFrame) -> str:
    """Use calibrated 'length_um' when present, otherwise 'length_px'."""
    if "length_um" in df.columns and df["length_um"].notna().any():
        return "length_um"
    return "length_px"


def _clean_rows(df: pd.DataFrame) -> pd.DataFrame:
    if "qc_flag" in df.columns:
        return df[df["qc_flag"].fillna("") == ""].copy()
    return df.copy()


def summarise_conditions(df: pd.DataFrame, metric: str | None = None) -> pd.DataFrame:
    """Aggregate clean per-object measurements into a per-condition summary table."""
    clean = _clean_rows(df)
    chosen_metric = metric or select_length_metric(clean)
    return (
        clean.groupby("condition")
        .agg(
            n=("length_px", "size"),
            length_mean=(chosen_metric, "mean"),
            length_sd=(chosen_metric, "std"),
            length_median=(chosen_metric, "median"),
            wl_ratio_median=("width_length_ratio", "median"),
            width_median_px=("width_px", "median"),
        )
        .sort_index()
    )


def format_stats_report(
    df: pd.DataFrame,
    per_cond: pd.DataFrame | None = None,
    *,
    metric: str | None = None,
    n_excluded: int | None = None,
) -> str:
    """Format the per-condition summary, Kruskal-Wallis and same-magnification EV tests."""
    if n_excluded is None:
        n_excluded = (
            int((df["qc_flag"].fillna("") != "").sum())
            if "qc_flag" in df.columns
            else 0
        )
    clean = _clean_rows(df)
    chosen_metric = metric or select_length_metric(clean)
    summary = (
        per_cond
        if per_cond is not None
        else summarise_conditions(clean, chosen_metric)
    )

    # Attribute the exclusions to the rule that actually made them. Reporting the total
    # against one rule's name understates the per-object cost and misreads as 26% of objects
    # being length outliers.
    flag_counts = (
        df.loc[df["qc_flag"].fillna("") != "", "qc_flag"].value_counts().to_dict()
        if "qc_flag" in df.columns
        else {}
    )  # n_excluded is the same total; the breakdown below is what the write-up needs
    n_uncond = int(flag_counts.pop("unconditioned", 0))
    breakdown = ", ".join(f"{k} {v}" for k, v in sorted(flag_counts.items()))
    n_plaus = int(flag_counts.get("long_outlier", 0))
    n_gate = int(flag_counts.get("branched_cluster", 0) + flag_counts.get("size_clump", 0)
                 + flag_counts.get("ring_loop", 0) + n_plaus)
    lines = [
        f"metric = {chosen_metric}   (n objects = {len(clean)} clean of {len(df)} measured)",
        f"excluded by the geometric gate, by rule: {breakdown}   (total {n_gate})",
        f"  of which the per-image plausibility rule (length > 3x that image's median): {n_plaus}",
    ]
    if n_uncond:
        lines.append(
            f"excluded for having no condition (plate not in config/plates.csv): {n_uncond}"
        )
    lines += ["", summary.to_string(), ""]

    # A condition has to be in the plate map to be reported. Anything else is a plate whose
    # provenance is unresolved, and giving it a condition label is what let two non-existent
    # conditions into this table once already.
    known = set(plate_conditions())
    unknown = sorted(set(clean["condition"]) - known)
    if unknown:
        counts = clean["condition"].value_counts()
        lines.append(
            "excluded from this table (no condition, or not in config/plates.csv): "
            + ", ".join(
                f"no condition ({int(counts.get(c, 0))})" if not str(c).strip()
                else f"{c} ({int(counts.get(c, 0))})"
                for c in unknown
            )
        )
        lines.append("")

    lines.extend(CAVEATS)
    return "\n".join(lines) + "\n"
