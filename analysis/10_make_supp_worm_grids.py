#!/usr/bin/env python3
"""10_make_supp_worm_grids.py — Supplementary QC contact sheets of all 195 validated worms.

Outputs:
  - results/figures/supp_grids/supp_<cond>_<strain>_<rnai>.png  (one crisp 300-DPI sheet per condition)
  - results/figures/supp_all_worms_qc.pdf                       (6-page combined supplementary PDF)
"""
from collections import deque
from pathlib import Path
import math
import sys
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from skimage import io
from skimage.morphology import skeletonize
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "worm-morphometry"
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.paths import (
    FIGURES_DIR,
    ROOT,
    TABLES_DIR,
    dpy_conditions,
    dpy_strain_pairs,
)

PHOTOS = ROOT / "renamed"  # not shipped in this repo
MASKS_DIR = ROOT / "colab_out" / "twardis" / "masks"
SUPP_DIR = FIGURES_DIR / "supp_grids"
SUPP_DIR.mkdir(parents=True, exist_ok=True)

PER_OBJ = pd.read_csv(TABLES_DIR / "dpy_25x_revised_per_object.csv")
DEC = pd.read_csv(TABLES_DIR / "manual_qc_decisions.csv")
PER_OBJ["obj_id"] = [f"{Path(r['filename']).stem}__obj{int(r['object_label']):02d}" for _, r in PER_OBJ.iterrows()]
df = PER_OBJ.merge(DEC[["obj_id", "decision"]], on="obj_id", how="inner")
df = df[(df["decision"] == "keep") & (df["condition"].isin(dpy_conditions()))].copy()
df["bl_bw"] = df["length_px"] / df["width_px"]

GROUPS = [
    item
    for strain, c_ev, c_dpy in dpy_strain_pairs()
    for item in ((c_ev, strain, "EV"), (c_dpy, strain, "dpy-5"))
]


def longest_path(sk: np.ndarray):
    ys, xs = np.nonzero(sk)
    if len(ys) < 2:
        return list(zip(ys.tolist(), xs.tolist()))
    pts = list(zip(ys.tolist(), xs.tolist()))
    pt_set = set(pts)
    adj = {p: [] for p in pts}
    for y, x in pts:
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                q = (y + dy, x + dx)
                if q in pt_set:
                    adj[(y, x)].append((q, 1.41421356 if (dy and dx) else 1.0))

    def farthest(start):
        dist = {start: 0.0}
        prev = {start: None}
        q = deque([start])
        while q:
            u = q.popleft()
            du = dist[u]
            for v, w in adj[u]:
                nd = du + w
                if v not in dist or nd < dist[v]:
                    dist[v] = nd
                    prev[v] = u
                    q.append(v)
        far = max(dist, key=dist.get)
        return far, dist[far], prev

    best_len, best_path = 0.0, []
    visited = set()
    for p in pts:
        if p in visited:
            continue
        u, _, prev_u = farthest(p)
        visited.update(prev_u.keys())
        v, d, prev_v = farthest(u)
        if d > best_len:
            path = []
            cur = v
            while cur is not None:
                path.append(cur)
                cur = prev_v[cur]
            best_len, best_path = d, path
    return best_path


cache = {}

def get_img_and_mask(fn: str):
    if fn not in cache:
        src = PHOTOS / fn
        if not src.exists():
            raise SystemExit(
                f"Missing raw image: {src}\n"
                "10_make_supp_worm_grids renders QC grids from the ORIGINAL photographs, which\n"
                "are not shipped with this repository (lab images are gitignored). Copy your own\n"
                "renamed/ directory next to this repo, or point PHOTOS at it, to run this script."
            )
        im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
        ms = io.imread(MASKS_DIR / f"{Path(fn).stem}_mask.png")
        if ms.ndim > 2:
            ms = ms[..., 0]
        if im.size != (ms.shape[1], ms.shape[0]):
            im = im.resize((ms.shape[1], ms.shape[0]), Image.LANCZOS)
        cache[fn] = (np.asarray(im), ms.astype(np.int32))
    return cache[fn]

# !ai can you make sure the images are laid with absolute sizing so worms are comparable - include a master scale bar as well on each page
# !ai shall we image this by gradient? https://coolors.co/ea8c55-c75146-ad2e24-81171b-540804 --- colour by gradient based on the dumpyness - normal is #EA8C55 and dumpy is #540804, and colour everything in between accordingly

pdf_path = FIGURES_DIR / "supp_all_worms_qc.pdf"
with PdfPages(pdf_path) as pdf:
    for cond, strain, rnai in GROUPS:
        sub = df[df["condition"] == cond].sort_values("bl_bw", ascending=True).reset_index(drop=True)
        n = len(sub)
        ncols = 8 if n > 30 else 6
        nrows = math.ceil(n / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(1.9 * ncols, 1.9 * nrows + 0.6),
                                 facecolor="white", squeeze=False)
        for k, row in sub.iterrows():
            ax = axes[k // ncols, k % ncols]
            rgb, ms = get_img_and_mask(row["filename"])
            m = ms == int(row["object_label"])
            ys, xs = np.nonzero(m)
            # Square centered crop for uniform visual comparison
            cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
            half = max(ys.max() - ys.min(), xs.max() - xs.min()) // 2 + 12
            y0, y1 = max(0, cy - half), min(ms.shape[0], cy + half + 1)
            x0, x1 = max(0, cx - half), min(ms.shape[1], cx + half + 1)

            crop = rgb[y0:y1, x0:x1].astype(np.float32) * 0.78
            m_c = m[y0:y1, x0:x1]
            sk = skeletonize(m)
            path = longest_path(sk)
            crop[m_c] = 0.68 * crop[m_c] + 0.32 * np.array([0, 220, 220])
            for y, x in path:
                if y0 <= y < y1 and x0 <= x < x1:
                    crop[y - y0, x - x0] = [57, 255, 20]

            ax.imshow(np.clip(crop, 0, 255).astype(np.uint8))
            ax.add_patch(Circle((row["mid_x"] - x0, row["mid_y"] - y0),
                                radius=row["r_central_ds"], fill=False,
                                edgecolor="magenta", linewidth=1.3))
            ax.text(0.04, 0.96, f"{row['bl_bw']:.1f}", transform=ax.transAxes,
                    va="top", ha="left", fontsize=7.5, color="white", family="monospace",
                    bbox=dict(facecolor="black", alpha=0.68, pad=1.2, edgecolor="none"))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#dddddd")
                sp.set_linewidth(0.6)

        for k in range(n, nrows * ncols):
            axes[k // ncols, k % ncols].axis("off")

        fig.suptitle(f"{strain} — {rnai} ({cond}, n={n}; sorted by BL/BW)",
                     fontsize=12, fontweight="bold", y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.97], pad=0.3)
        png_path = SUPP_DIR / f"supp_{cond}_{strain.replace(' ', '')}_{rnai}.png"
        fig.savefig(png_path, dpi=240, bbox_inches="tight")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {png_path} (n={n})")

print(f"\nwrote combined 6-page PDF: {pdf_path} ({len(df)} worms total)")
