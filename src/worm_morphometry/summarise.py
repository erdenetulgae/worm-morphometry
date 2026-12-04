"""Per-condition summary table and control comparison report."""
from __future__ import annotations

import pandas as pd

from .config import control_conditions
from .statistics import kruskal, mannwhitney

CAVEATS: tuple[str, ...] = (
    "Caveats to carry into the write-up:",
    "- skeleton length over-reads curved worms vs a manual call (report major_axis_px alongside).",
    "- width:length ratio is the stage-robust dumpy metric; absolute length is stage-dependent.",
    "- if no calibration.csv was supplied, lengths are in pixels and comparable only within one magnification.",
    "- EV controls are pooled within the tested condition's own magnification only; cross-magnification pooling is not valid.",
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

    lines = [
        f"metric = {chosen_metric}   (n objects = {len(clean)})",
        f"excluded by plausibility guard (length > 3x that image's median): {n_excluded}",
        "",
        summary.to_string(),
        "",
    ]

    groups = [
        g[chosen_metric].dropna().values
        for _, g in clean.groupby("condition")
        if len(g[chosen_metric].dropna()) >= 3
    ]
    if len(groups) >= 3:
        h_stat, p_val = kruskal(groups)
        lines.append(f"Kruskal-Wallis across conditions: H={h_stat:.2f}, p={p_val:.4g}")

    ev_control = set(control_conditions())
    for cond, group in clean.groupby("condition"):
        # Pool EV controls at the same magnification only.
        mags = group["magnification"].dropna().unique()
        if len(mags):
            same_mag = clean["magnification"].isin(mags)
        else:
            same_mag = clean["magnification"].isna()
        ctrl = clean[same_mag & clean["condition"].isin(ev_control)][chosen_metric].dropna()
        vals = group[chosen_metric].dropna()
        if cond in ev_control or len(ctrl) < 3 or len(vals) < 3:
            continue
        u_stat, p_val = mannwhitney(vals, ctrl)
        lines.append(
            f"{cond} vs same-magnification EV control: Mann-Whitney U={u_stat:.0f}, p={p_val:.4g}"
        )

    lines.append("")
    lines.extend(CAVEATS)
    return "\n".join(lines) + "\n"
