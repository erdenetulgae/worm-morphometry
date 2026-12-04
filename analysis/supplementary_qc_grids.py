#!/usr/bin/env python3
"""Supplementary per-condition QC contact sheets of all validated 2.5x arm worms.

Requires the original renamed/ photographs (not shipped in this repository).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "worm-morphometry"

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt
from skimage import io

from worm_morphometry.arm import load_dpy_arm
from worm_morphometry.config import COLAB_OUT_DIR, FIGURES_DIR, ROOT, dpy_strain_pairs
from worm_morphometry.geometry import ordered_centreline


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--photos",
        type=Path,
        default=ROOT / "renamed",
        help="Directory containing the renamed raw photographs (not shipped in repo).",
    )
    parser.add_argument(
        "--masks",
        type=Path,
        default=COLAB_OUT_DIR / "twardis" / "masks",
        help="Directory containing *_mask.png label masks.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=FIGURES_DIR,
        help="Output figures directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    photos_dir: Path = args.photos
    masks_dir: Path = args.masks
    out_dir: Path = args.out

    if not photos_dir.exists():
        print(
            f"Skipping supplementary QC grids: raw photographs directory not found at {photos_dir}\n"
            "(lab images are gitignored and not shipped in this repository; pass --photos DIR to render)."
        )
        return

    df = load_dpy_arm()
    df["bl_bw"] = df["length_px"] / df["width_px"]

    groups = [
        item
        for strain, c_ev, c_dpy in dpy_strain_pairs()
        for item in ((c_ev, strain, "EV"), (c_dpy, strain, "dpy-5"))
    ]

    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def get_img_and_mask(fn: str) -> tuple[np.ndarray, np.ndarray]:
        if fn not in cache:
            src = photos_dir / fn
            if not src.exists():
                raise FileNotFoundError(f"Missing raw image: {src}")
            im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
            ms = io.imread(masks_dir / f"{Path(fn).stem}_mask.png")
            if ms.ndim > 2:
                ms = ms[..., 0]
            if im.size != (ms.shape[1], ms.shape[0]):
                im = im.resize((ms.shape[1], ms.shape[0]), Image.LANCZOS)
            cache[fn] = (np.asarray(im), ms.astype(np.int32))
        return cache[fn]

    supp_dir = out_dir / "supp_grids"
    supp_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "supp_all_worms_qc.pdf"

    with PdfPages(pdf_path) as pdf:
        for cond, strain, rnai in groups:
            sub = df[df["condition"] == cond].sort_values("bl_bw", ascending=True).reset_index(drop=True)
            n = len(sub)
            ncols = 8 if n > 30 else 6
            nrows = math.ceil(n / ncols)
            fig, axes = plt.subplots(
                nrows,
                ncols,
                figsize=(1.9 * ncols, 1.9 * nrows + 0.6),
                facecolor="white",
                squeeze=False,
            )
            for k, row in sub.iterrows():
                ax = axes[k // ncols, k % ncols]
                rgb, ms = get_img_and_mask(str(row["filename"]))
                m = ms == int(row["object_label"])
                ys, xs = np.nonzero(m)
                cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
                half = max(ys.max() - ys.min(), xs.max() - xs.min()) // 2 + 12
                y0, y1 = max(0, cy - half), min(ms.shape[0], cy + half + 1)
                x0, x1 = max(0, cx - half), min(ms.shape[1], cx + half + 1)

                crop = rgb[y0:y1, x0:x1].astype(np.float32) * 0.78
                m_c = m[y0:y1, x0:x1]
                path = ordered_centreline(m)
                dt = distance_transform_edt(m)
                if len(path):
                    mid_y, mid_x = int(path[len(path) // 2, 0]), int(path[len(path) // 2, 1])
                    i0 = int(0.30 * len(path))
                    i1 = max(i0 + 1, int(0.70 * len(path)))
                    r_central = float(np.median(dt[path[i0:i1, 0], path[i0:i1, 1]]))
                else:
                    mid_y, mid_x = int(cy), int(cx)
                    r_central = float(np.median(dt[ys, xs]))

                crop[m_c] = 0.68 * crop[m_c] + 0.32 * np.array([0, 220, 220])
                for y, x in path:
                    if y0 <= y < y1 and x0 <= x < x1:
                        crop[y - y0, x - x0] = [57, 255, 20]

                ax.imshow(np.clip(crop, 0, 255).astype(np.uint8))
                ax.add_patch(
                    Circle(
                        (mid_x - x0, mid_y - y0),
                        radius=r_central,
                        fill=False,
                        edgecolor="magenta",
                        linewidth=1.3,
                    )
                )
                ax.text(
                    0.04,
                    0.96,
                    f"{row['bl_bw']:.1f}",
                    transform=ax.transAxes,
                    va="top",
                    ha="left",
                    fontsize=7.5,
                    color="white",
                    family="monospace",
                    bbox=dict(facecolor="black", alpha=0.68, pad=1.2, edgecolor="none"),
                )
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_edgecolor("#dddddd")
                    sp.set_linewidth(0.6)

            for k in range(n, nrows * ncols):
                axes[k // ncols, k % ncols].axis("off")

            fig.suptitle(
                f"{strain} — {rnai} ({cond}, n={n}; sorted by BL/BW)",
                fontsize=12,
                fontweight="bold",
                y=0.995,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.97], pad=0.3)
            png_path = supp_dir / f"supp_{cond}_{strain.replace(' ', '')}_{rnai}.png"
            fig.savefig(png_path, dpi=240, bbox_inches="tight")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            print(f"wrote {png_path} (n={n})")

    print(f"\nwrote combined 6-page PDF: {pdf_path} ({len(df)} worms total)")


if __name__ == "__main__":
    main()
