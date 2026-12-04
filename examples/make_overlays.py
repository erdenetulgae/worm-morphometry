#!/usr/bin/env python3
"""Render segmentation examples for the README.

Reads the downscaled frames in ``examples/frames/`` and the matching label masks in
``colab_out/twardis/masks/``, and writes a raw-versus-segmentation figure.

The frames here are illustrations only: they are downscaled copies and no measurement is
taken from them. Measurements come from the masks, via ``worm_morphometry measure``.

Usage:
    PYTHONPATH=src python examples/make_overlays.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "worm-morphometry"
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage import io
from skimage.morphology import skeletonize

from worm_morphometry.config import COLAB_OUT_DIR
from worm_morphometry.geometry import geodesic_path

HERE = Path(__file__).resolve().parent
FRAMES = HERE / "frames"
MASKS = COLAB_OUT_DIR / "twardis" / "masks"

LABELS = {
    "C8_f01_IMG02043.jpg": "N2 + empty vector (control)",
    "C12_f01_IMG02050.jpg": "Strain A + empty vector (control)",
    "C13_f01_IMG02020.jpg": "Strain A + dpy-5 (dumpy)",
}

OVERLAY_RGB = np.array([0, 230, 230])
SKELETON_RGB = np.array([255, 255, 0])
CENTRELINE_RGB = np.array([57, 255, 20])


def main() -> int:
    # Explicit order, not a filename sort: the wild-type control first, then Strain A's
    # own control directly above its dpy-5 plate so the pair reads together.
    order = ["C8_f01_IMG02043.jpg", "C12_f01_IMG02050.jpg", "C13_f01_IMG02020.jpg"]
    frames = [FRAMES / name for name in order if (FRAMES / name).exists()]
    if not frames:
        raise SystemExit(f"No frames in {FRAMES}")

    n = len(frames)
    fig, axes = plt.subplots(n, 2, figsize=(11.5, 2.05 * n), dpi=110, squeeze=False)

    for row, path in enumerate(frames):
        raw = np.asarray(Image.open(path).convert("RGB"))
        masks = io.imread(MASKS / f"{path.stem}_mask.png")
        if masks.ndim > 2:
            masks = masks[..., 0]

        ov = raw.astype(np.float32) * 0.72
        for label in range(1, int(masks.max()) + 1):
            m = masks == label
            if m.sum() < 50:
                continue
            sk = skeletonize(m)
            ov[m] = 0.60 * ov[m] + 0.40 * OVERLAY_RGB
            ov[sk] = SKELETON_RGB
            for y, x in geodesic_path(sk):
                ov[y, x] = CENTRELINE_RGB

        axes[row, 0].imshow(raw)
        axes[row, 0].set_ylabel(LABELS.get(path.name, path.stem), fontsize=10, fontweight="bold")
        axes[row, 1].imshow(np.clip(ov, 0, 255).astype(np.uint8))
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])

    axes[0, 0].set_title("raw brightfield", fontsize=10)
    axes[0, 1].set_title("SAM2 masks + skeleton + centreline", fontsize=10)
    fig.tight_layout(pad=0.5)

    out = HERE / "segmentation_examples.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
