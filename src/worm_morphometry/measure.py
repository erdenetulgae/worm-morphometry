"""Measure segmented label masks into per-object and per-condition tables."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from skimage import io
from skimage.measure import regionprops

from .geometry import midbody_width, skeleton_diagnostics
from .qc import geometric_gate
from .summarise import format_stats_report, select_length_metric, summarise_conditions

OUTPUT_COLUMNS: list[str] = [
    "filename",
    "condition",
    "frame",
    "magnification",
    "object_label",
    "area_px",
    "length_px",
    "width_px",
    "width_mean_px",
    "length_um",
    "width_um",
    "width_length_ratio",
    "major_axis_px",
    "minor_axis_px",
    "curl",
    "solidity",
    # QC evidence: skeleton length not on the longest path, and skeleton endpoints.
    # Shipped because the validation analysis needs them and re-reading every mask
    # to recompute them is wasteful.
    "extra_branch_px",
    "n_endpoints",
    "qc_flag",
]


def _load_calibration_map(calibration_csv: Path | str | None) -> dict[str, float]:
    if not calibration_csv:
        return {}
    path = Path(calibration_csv)
    if not path.exists():
        return {}
    with path.open(newline="") as fh:
        return {
            r["magnification"].strip(): float(r["px_per_um"])
            for r in csv.DictReader(fh)
            if r.get("px_per_um")
        }


def measure_masks(
    masks_dir: Path | str,
    objects_csv: Path | str,
    manifest_csv: Path | str,
    calibration_csv: Path | str | None = None,
    *,
    min_area: int = 50,
) -> pd.DataFrame:
    """Measure every segmented object across label masks and apply the plausibility guard."""
    masks_root = Path(masks_dir)
    obj = pd.read_csv(objects_csv)
    man = pd.read_csv(manifest_csv)[["filename", "condition", "frame", "magnification"]]
    # The manifest is the config-driven record of what was imaged; the Colab objects file is a
    # snapshot of it taken at packaging time. The manifest wins, so a correction to config/
    # propagates without re-running segmentation on the GPU. Objects with no manifest row have
    # no condition: they are reported and excluded rather than silently attributed.
    obj = obj.merge(man, on="filename", how="left", suffixes=("_colab", ""))
    # The left join leaves NaN in the manifest's columns for any file without a manifest row,
    # which silently upcasts integer columns to float: frame would be written as 1.0, not 1.
    # Restore the integer dtype so the numbers keep their type and the tables stop churning.
    obj["frame"] = pd.to_numeric(obj["frame"], errors="coerce").astype("Int64")
    unassigned = sorted(obj.loc[obj["condition"].isna(), "filename"].unique().tolist())
    if unassigned:
        print(
            f"WARN {len(unassigned)} file(s) have no manifest row, so their objects carry no "
            f"condition and are excluded from every per-condition table: "
            + ", ".join(unassigned[:6])
            + (" ..." if len(unassigned) > 6 else "")
        )
    cal = _load_calibration_map(calibration_csv)

    rows: list[dict[str, object]] = []
    for name, group in obj.groupby("filename"):
        mask_path = masks_root / f"{Path(name).stem}_mask.png"
        if not mask_path.exists():
            print(f"WARN missing mask for {name}")
            continue
        masks = io.imread(mask_path)
        if masks.ndim > 2:
            masks = masks[..., 0]
        raw_scale = group["downscale"].iloc[0]
        scale = float(raw_scale) if pd.notna(raw_scale) and float(raw_scale) > 0 else 1.0
        mag = (
            str(group["magnification"].iloc[0])
            if pd.notna(group["magnification"].iloc[0])
            else ""
        )  # from the manifest (see the merge above)
        px_per_um = cal.get(mag)

        for prop in regionprops(masks):
            if prop.area < min_area:
                continue
            mask_bool = masks == prop.label
            if not mask_bool.any():
                continue
            diag = skeleton_diagnostics(mask_bool)
            geo_len_ds = diag["geo_len_px"]
            if geo_len_ds <= 0:
                continue

            # Body length is the GEODESIC centreline length, not the total skeleton
            # length. On a branched or clumped object the total over-reads badly; the
            # geodesic is the animal's own anterior-posterior extent, and it is the
            # definition the published 2.5x analysis uses.
            len_px = geo_len_ds / scale
            width_px = midbody_width(mask_bool) / scale
            width_mean_px = (prop.area / scale**2) / len_px

            rows.append(
                {
                    "filename": name,
                    "condition": group["condition"].iloc[0],
                    "frame": group["frame"].iloc[0],
                    "magnification": mag,
                    "object_label": prop.label,
                    "area_px": prop.area / scale**2,
                    "length_px": len_px,
                    "width_px": width_px,
                    "width_mean_px": width_mean_px,
                    "length_um": len_px / px_per_um if px_per_um else np.nan,
                    "width_um": width_px / px_per_um if px_per_um else np.nan,
                    "width_length_ratio": width_px / len_px if len_px else np.nan,
                    "major_axis_px": prop.axis_major_length / scale,
                    "minor_axis_px": prop.axis_minor_length / scale,
                    "curl": prop.axis_major_length / geo_len_ds if geo_len_ds else np.nan,
                    "solidity": prop.solidity,
                    # diagnostics, consumed by qc.flag_clumps_and_rings, then dropped
                    "extra_branch_px": diag["extra_branch_px"],
                    "n_endpoints": diag["n_endpoints"],
                    "has_cycle": diag["has_cycle"],
                }
            )

    per_object = pd.DataFrame(rows)
    if per_object.empty:
        raise SystemExit("no objects measured - check --masks / --objects paths")

    # The full deterministic gate, so qc_flag is final in this table and nothing
    # downstream has to re-read masks to decide what a clean object is.
    per_object = geometric_gate(per_object)
    # A plate with no manifest row has no resolved condition. Keep its objects in the record
    # but flag them: nothing disappears from per_object.csv, and no plate of unknown
    # provenance can be reported under a condition label.
    per_object.loc[per_object["condition"].isna(), "qc_flag"] = "unconditioned"
    return per_object[OUTPUT_COLUMNS]


def write_measurements(df: pd.DataFrame, tables_dir: Path | str) -> None:
    """Write per_object.csv, per_condition.csv and stats.txt into ``tables_dir``."""
    tables = Path(tables_dir)
    tables.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables / "per_object.csv", index=False)

    clean = df[df["qc_flag"].fillna("") == ""].copy()
    metric = select_length_metric(clean)
    per_cond = summarise_conditions(clean, metric)
    per_cond.to_csv(tables / "per_condition.csv")

    report = format_stats_report(df, per_cond, metric=metric)
    (tables / "stats.txt").write_text(report)


def write_overview_figure(df: pd.DataFrame, figures_dir: Path | str) -> Path:
    """Render the two-panel condition boxplot figure into ``figures_dir/fig_condition_overview.png``."""
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["svg.hashsalt"] = "worm-morphometry"
    import matplotlib.pyplot as plt

    figures = Path(figures_dir)
    figures.mkdir(parents=True, exist_ok=True)

    clean = df[df["qc_flag"].fillna("") == ""].copy()
    metric = select_length_metric(clean)
    order = sorted(clean["condition"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    data = [clean.loc[clean["condition"] == c, metric].dropna().values for c in order]
    axes[0].boxplot(data, tick_labels=order, showfliers=False)
    axes[0].set_ylabel(f"body length ({'um' if metric == 'length_um' else 'px'})")
    axes[0].set_title("Body length by condition")

    data2 = [
        clean.loc[clean["condition"] == c, "width_length_ratio"].dropna().values
        for c in order
    ]
    axes[1].boxplot(data2, tick_labels=order, showfliers=False)
    axes[1].set_ylabel("width : length ratio")
    axes[1].set_title("Dumpy metric (stage-robust)")

    for ax in axes:
        ax.tick_params(axis="x", rotation=90)
    fig.tight_layout()
    out_path = figures / "fig_condition_overview.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


__all__ = [
    "OUTPUT_COLUMNS",
    "measure_masks",
    "summarise_conditions",
    "write_measurements",
    "write_overview_figure",
]
