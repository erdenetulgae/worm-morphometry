#!/usr/bin/env python3
"""03_measure_masks.py

Local measurement step. Consumes the label masks exported by the Colab notebook
and produces per-animal and per-condition tables plus a figure.

Everything here runs on libraries already installed on this box:
    /usr/bin/python3   (numpy, scipy, skimage, pandas, matplotlib)

Inputs (written by colab_segment.ipynb, brought back from Drive):
    <masks>/<name>_mask.png     uint16 label image, one integer per worm
    <out>/objects_downscaled.csv   per-object props in DOWNSCALED pixels + 'downscale'
    manifest.csv                from step 01 (condition, frame, magnification)

Outputs (into --out):
    per_object.csv      one row per animal, lengths in original-image pixels (and um if calibrated)
    per_condition.csv   n, mean/sd/median of length and width:length ratio
    stats.txt           Kruskal-Wallis across conditions + pairwise vs the EV control
    dpy_figure.png      length and width:length by condition

Calibration: optional calibration.csv with columns magnification,px_per_um.
Without it, lengths stay in pixels and are comparable only within one magnification.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "worm-morphometry"
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import distance_transform_edt
from skimage import io
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.paths import RESULTS_DIR, control_conditions


def skeleton_length(mask: np.ndarray) -> float:
    """Length of a 1-pixel-wide skeleton, counting diagonal steps as sqrt(2)."""
    sk = skeletonize(mask.astype(bool))
    if sk.sum() < 2:
        return float(sk.sum())
    ys, xs = np.nonzero(sk)
    pts = set(zip(ys.tolist(), xs.tolist()))
    orth = diag = 0
    forward = ((0, 1), (1, -1), (1, 0), (1, 1))  # canonical half-set: each edge counted once
    for y, x in pts:
        for dy, dx in forward:
            if (y + dy, x + dx) in pts:
                if dy == 0 or dx == 0:
                    orth += 1
                else:
                    diag += 1
    return orth + diag * np.sqrt(2)


def load_calibration(path: Path | None) -> dict[str, float]:
    if not path or not path.exists():
        return {}
    with path.open(newline="") as fh:
        return {r["magnification"].strip(): float(r["px_per_um"]) for r in csv.DictReader(fh) if r.get("px_per_um")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", required=True, type=Path, help="folder of *_mask.png from Colab")
    ap.add_argument("--objects", type=Path, required=True, help="objects_downscaled.csv from Colab")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR,
                    help="results root; tables/ and figures/ are created inside it")
    ap.add_argument("--calibration", type=Path, default=None, help="csv: magnification,px_per_um")
    ap.add_argument("--min-area", type=int, default=200, help="drop objects smaller than this (downscaled px)")
    args = ap.parse_args()
    tables = args.out / "tables"
    figures = args.out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    obj = pd.read_csv(args.objects)
    man = pd.read_csv(args.manifest)[["filename", "condition", "frame", "magnification"]]
    obj = obj.merge(man, on="filename", how="left", suffixes=("", "_man"))
    cal = load_calibration(args.calibration)

    rows = []
    for name, group in obj.groupby("filename"):
        mask_path = args.masks / f"{Path(name).stem}_mask.png"
        if not mask_path.exists():
            print(f"WARN missing mask for {name}")
            continue
        masks = io.imread(mask_path)
        if masks.ndim > 2:
            masks = masks[..., 0]
        raw_scale = group["downscale"].iloc[0]
        scale = float(raw_scale) if pd.notna(raw_scale) and float(raw_scale) > 0 else 1.0
        mag = str(group["magnification"].iloc[0]) if pd.notna(group["magnification"].iloc[0]) else ""
        # NB: iterate the label image directly. label(masks) would renumber objects in
        # raster order while m = masks == prop.label indexes the ORIGINAL labels, which
        # silently attributes each measurement to the wrong animal.
        for prop in regionprops(masks):
            if prop.area < args.min_area:
                continue
            m = masks == prop.label
            sk = skeletonize(m.astype(bool))
            len_px_ds = skeleton_length(m)
            if len_px_ds <= 0 or not sk.any():
                continue
            len_px = len_px_ds / scale
            # midbody width: 2 x distance-to-background at the skeleton pixel nearest the
            # centroid. This is WormSizer's "width at the middle" and is robust to curvature.
            dt = distance_transform_edt(m)
            ys, xs_ = np.nonzero(sk)
            cy, cx = prop.centroid
            mid = int(np.argmin((ys - cy) ** 2 + (xs_ - cx) ** 2))
            width_px = 2.0 * dt[ys[mid], xs_[mid]] / scale
            # mean width: area / length (WormSizer's "average width"; under-reads ellipses)
            width_mean_px = (prop.area / scale**2) / len_px
            px_per_um = cal.get(mag)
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
                    "curl": prop.axis_major_length / len_px_ds if len_px_ds else np.nan,
                    "solidity": prop.solidity,
                }
            )

    per_object = pd.DataFrame(rows)
    if per_object.empty:
        raise SystemExit("no objects measured - check --masks / --objects paths")
    # Plausibility guard: within each image an object far longer than that image's median is a
    # merge or a background blob, not a worm. Flag it, keep it in the CSV, but keep it out of the
    # per-condition statistics so one bad mask cannot move a mean.
    per_object["qc_flag"] = ""
    for fname, g in per_object.groupby("filename"):
        med = g["length_px"].median()
        if med > 0:
            bad = g["length_px"] > 3.0 * med
            per_object.loc[g.index[bad], "qc_flag"] = "long_outlier"
    n_flag = int((per_object["qc_flag"] != "").sum())
    per_object.to_csv(tables / "per_object.csv", index=False)
    per_object = per_object[per_object["qc_flag"] == ""].copy()

    metric = "length_um" if per_object["length_um"].notna().any() else "length_px"
    per_cond = (
        per_object.groupby("condition")
        .agg(
            n=("length_px", "size"),
            length_mean=(metric, "mean"),
            length_sd=(metric, "std"),
            length_median=(metric, "median"),
            wl_ratio_median=("width_length_ratio", "median"),
            width_median_px=("width_px", "median"),
        )
        .sort_index()
    )
    per_cond.to_csv(tables / "per_condition.csv")

    lines = [f"metric = {metric}   (n objects = {len(per_object)})",
             f"excluded by plausibility guard (length > 3x that image's median): {n_flag}", "",
             per_cond.to_string(), ""]
    groups = [g[metric].dropna().values for _, g in per_object.groupby("condition") if len(g[metric].dropna()) >= 3]
    if len(groups) >= 3:
        h, p = stats.kruskal(*groups)
        lines.append(f"Kruskal-Wallis across conditions: H={h:.2f}, p={p:.4g}")
    ev_control = set(control_conditions())
    for cond, g in per_object.groupby("condition"):
        # Pool EV controls at the SAME magnification only. Lengths and widths are
        # not comparable across magnifications, and arm 1 contributes 0.67x EV
        # plates (C1A/C1B) that must not enter a 2.5x comparison.
        mags = g["magnification"].dropna().unique()
        if len(mags):
            same_mag = per_object["magnification"].isin(mags)
        else:
            same_mag = per_object["magnification"].isna()
        ctrl = per_object[same_mag & per_object["condition"].isin(ev_control)][metric].dropna()
        vals = g[metric].dropna()
        if cond in ev_control or len(ctrl) < 3 or len(vals) < 3:
            continue
        u, p = stats.mannwhitneyu(vals, ctrl, alternative="two-sided")
        lines.append(f"{cond} vs same-magnification EV control: Mann-Whitney U={u:.0f}, p={p:.4g}")
    lines.append("")
    lines.append("Caveats to carry into the write-up:")
    lines.append("- skeleton length over-reads curved worms vs a manual call (report major_axis_px alongside).")
    lines.append("- width:length ratio is the stage-robust dumpy metric; absolute length is stage-dependent.")
    lines.append("- if no calibration.csv was supplied, lengths are in pixels and comparable only within one magnification.")
    lines.append("- EV controls are pooled within the tested condition's own magnification only; cross-magnification pooling is not valid.")
    (tables / "stats.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    order = sorted(per_object["condition"].unique())
    data = [per_object.loc[per_object["condition"] == c, metric].dropna().values for c in order]
    axes[0].boxplot(data, tick_labels=order, showfliers=False)
    axes[0].set_ylabel(f"body length ({'um' if metric == 'length_um' else 'px'})")
    axes[0].set_title("Body length by condition")
    data2 = [per_object.loc[per_object["condition"] == c, "width_length_ratio"].dropna().values for c in order]
    axes[1].boxplot(data2, tick_labels=order, showfliers=False)
    axes[1].set_ylabel("width : length ratio")
    axes[1].set_title("Dumpy metric (stage-robust)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=90)
    fig.tight_layout()
    fig.savefig(figures / "dpy_figure.png", dpi=200)
    print(f"\nwrote {tables}/per_object.csv, per_condition.csv, stats.txt and {figures}/dpy_figure.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
