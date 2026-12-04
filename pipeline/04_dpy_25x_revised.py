#!/usr/bin/env python3
"""Revised 2.5x dpy-5 measurement, QC filtering & prelim plot.

Fixes three failure modes caught during visual skeleton audit:
1. Midbody width now uses the median diameter across the central 40% (30%-70%)
   of the ordered geodesic centerline (never lands on a curled worm's tip).
2. Branched 3-way clusters are flagged when total_skeleton_len - geodesic_len > 10 px
   (in working px), catching touching/crossing worms without dropping single bends.
3. Ring-shaped / self-looping worms (skeleton has a cycle / 0 endpoints) are flagged.
"""
from collections import deque
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import convolve, distance_transform_edt
from skimage import io
from skimage.measure import euler_number, regionprops
from skimage.morphology import skeletonize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image, ImageOps

ROOT = Path("/home/edel/research/rnai-practical")
PHOTOS = ROOT / "renamed"
MASKS_DIR = ROOT / "colab_out" / "twardis" / "masks"
OBJ_DS = pd.read_csv(ROOT / "colab_out" / "twardis" / "objects_downscaled.csv")
MAN = pd.read_csv(ROOT / "renamed" / "manifest.csv")
OUT_DIR = ROOT / "results_twardis"

META = {
    "C8":  ("N2",       "EV (L4440)",  "control"),
    "C7":  ("N2",       "GFP",         "spec_ctrl"),
    "C9":  ("N2",       "dpy-5",       "dpy"),
    "C12": ("Strain A", "EV (L4440)",  "control"),
    "C13": ("Strain A", "dpy-5",       "dpy"),
    "C16": ("Strain B", "EV (L4440)",  "control"),
    "C17": ("Strain B", "dpy-5",       "dpy"),
    "C6":  ("JR667",    "dpy-5",       "dpy"),
}
ORDER = ["C8", "C7", "C9", "C12", "C13", "C16", "C17", "C6"]


def total_skeleton_len(sk: np.ndarray) -> float:
    ys, xs = np.nonzero(sk)
    if len(ys) < 2:
        return float(len(ys))
    pts = set(zip(ys.tolist(), xs.tolist()))
    orth = diag = 0
    for y, x in pts:
        for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
            if (y + dy, x + dx) in pts:
                if dy == 0 or dx == 0:
                    orth += 1
                else:
                    diag += 1
    return orth + diag * np.sqrt(2.0)


def longest_path_and_cycles(sk: np.ndarray):
    """Return (geo_len, ordered_path, n_endpoints, has_cycle)."""
    ys, xs = np.nonzero(sk)
    n_pts = len(ys)
    if n_pts < 2:
        return float(n_pts), list(zip(ys.tolist(), xs.tolist())), n_pts, False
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

    n_endpoints = sum(1 for p, nbs in adj.items() if len(nbs) == 1)

    # Check if skeleton has a topological loop (euler_number < 1 on a single component)
    has_cycle = (n_endpoints == 0) or (euler_number(sk, connectivity=2) < 1)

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
    return best_len, best_path, n_endpoints, has_cycle


# Measure every 2.5x object directly from masks using the revised centerline metrics
man_25 = MAN[(MAN["kind"] == "image") & (MAN["magnification"].astype(str) == "2.5") & (MAN["condition"].isin(ORDER))]
scale_map = OBJ_DS.groupby("filename")["downscale"].first().to_dict()

rows = []
for _, mr in man_25.iterrows():
    fn = mr["filename"]
    mp = MASKS_DIR / f"{Path(fn).stem}_mask.png"
    if not mp.exists():
        continue
    masks = io.imread(mp)
    if masks.ndim > 2:
        masks = masks[..., 0]
    scale = float(scale_map.get(fn, 1.0))
    ppu = float(mr["px_per_um"])
    for prop in regionprops(masks):
        if prop.area < 50:
            continue
        m = (masks == prop.label)
        sk = skeletonize(m)
        if sk.sum() < 10:
            continue
        dt = distance_transform_edt(m)
        tot_len = total_skeleton_len(sk)
        geo_len, geo_path, n_ep, has_cycle = longest_path_and_cycles(sk)
        if geo_len <= 0 or len(geo_path) < 5:
            continue

        # Central 40% (30%..70%) along the ordered geodesic centerline
        i0 = int(0.30 * len(geo_path))
        i1 = max(i0 + 1, int(0.70 * len(geo_path)))
        mid_idx = len(geo_path) // 2
        my, mx = geo_path[mid_idx]
        central_radii = [float(dt[y, x]) for y, x in geo_path[i0:i1]]
        r_central = float(np.median(central_radii))

        extra_branch_px = tot_len - geo_len
        len_px = geo_len / scale
        width_px = (2.0 * r_central) / scale
        area_px = prop.area / (scale ** 2)

        flag = ""
        if has_cycle or euler_number(m, connectivity=2) < 1:
            flag = "ring_loop"
        elif extra_branch_px > 10.0:
            flag = "branched_cluster"

        rows.append(dict(
            filename=fn, condition=mr["condition"], frame=mr["frame"],
            object_label=int(prop.label),
            strain=META[mr["condition"]][0], rnai=META[mr["condition"]][1],
            area_px=area_px, length_px=len_px, width_px=width_px,
            length_um=len_px / ppu, width_um=width_px / ppu,
            width_length_ratio=width_px / len_px,
            extra_branch_px=extra_branch_px, n_endpoints=n_ep,
            mid_y=my, mid_x=mx, r_central_ds=r_central,
            qc_flag=flag,
        ))

df_all = pd.DataFrame(rows)

# Secondary guard on unflagged objects: extreme area/width/length outliers per condition
for cond, g in df_all[df_all["qc_flag"] == ""].groupby("condition"):
    w_med = g["width_px"].median()
    a_med = g["area_px"].median()
    l_med = g["length_px"].median()
    bad_clump = (g["width_px"] > 1.7 * w_med) | (g["area_px"] > 2.2 * a_med) | (g["length_px"] > 2.5 * l_med)
    df_all.loc[g.index[bad_clump], "qc_flag"] = "size_clump"

df_all.to_csv(OUT_DIR / "dpy_25x_revised_per_object.csv", index=False)
df = df_all[df_all["qc_flag"] == ""].copy()

print("Filter breakdown (2.5x dpy-5 dataset):")
print(df_all.groupby(["condition", df_all["qc_flag"].replace("", "kept")]).size().unstack(fill_value=0).reindex(ORDER))
print(f"\nTotal: {len(df_all)} -> kept {len(df)} clean single worms\n")

summary = (
    df.groupby("condition")
      .agg(
          strain=("strain", "first"),
          rnai=("rnai", "first"),
          n=("length_um", "size"),
          wl_median=("width_length_ratio", "median"),
          wl_iqr=("width_length_ratio", lambda s: s.quantile(0.75) - s.quantile(0.25)),
          pct_gt_010=("width_length_ratio", lambda s: (s > 0.10).mean() * 100),
          len_um_median=("length_um", "median"),
          width_um_median=("width_um", "median"),
      )
      .reindex(ORDER)
)
summary.to_csv(OUT_DIR / "dpy_25x_revised_summary.csv")
print(summary.to_string())

PAIRS = [
    ("C7",  "C8",  "N2: GFP vs EV"),
    ("C9",  "C8",  "N2: dpy-5 vs EV"),
    ("C13", "C12", "Strain A: dpy-5 vs EV"),
    ("C17", "C16", "Strain B: dpy-5 vs EV"),
    ("C6",  "C8",  "JR667 dpy-5 vs N2 EV"),
]

def run_tests(metric):
    groups = [df.loc[df["condition"] == c, metric].dropna().values for c in ORDER if (df["condition"] == c).sum() >= 3]
    kw_h, kw_p = stats.kruskal(*groups)
    trows = []
    for a, b, label in PAIRS:
        va = df.loc[df["condition"] == a, metric].dropna().values
        vb = df.loc[df["condition"] == b, metric].dropna().values
        u, p = stats.mannwhitneyu(va, vb, alternative="two-sided")
        trows.append(dict(pair=label, a=a, b=b, n_a=len(va), n_b=len(vb),
                          med_a=np.median(va), med_b=np.median(vb), U=u, p_raw=p))
    res = pd.DataFrame(trows)
    order_idx = np.argsort(res["p_raw"].values)
    m = len(res)
    p_adj = np.empty(m)
    rmax = 0.0
    for rank, idx in enumerate(order_idx):
        rmax = max(rmax, min(1.0, res["p_raw"].values[idx] * (m - rank)))
        p_adj[idx] = rmax
    res["p_holm"] = p_adj
    return kw_h, kw_p, res

kw_wl_h, kw_wl_p, tests_wl = run_tests("width_length_ratio")
kw_len_h, kw_len_p, tests_len = run_tests("length_um")
print(f"\n=== Revised width:length ratio (central-40% median width / geodesic length) ===")
print(f"Kruskal-Wallis: H={kw_wl_h:.2f}, p={kw_wl_p:.4g}")
print(tests_wl[["pair", "n_a", "n_b", "med_a", "med_b", "p_raw", "p_holm"]].to_string(index=False))
print(f"\n=== Revised body length (um) ===")
print(f"Kruskal-Wallis: H={kw_len_h:.2f}, p={kw_len_p:.4g}")
print(tests_len[["pair", "n_a", "n_b", "med_a", "med_b", "p_raw", "p_holm"]].to_string(index=False))

# --- Plot revised 2-panel prelim figure ---
PALETTE = {"control": "#6c8ebf", "spec_ctrl": "#a6a6a6", "dpy": "#d95f02"}
XPOS = {"C8": 0, "C7": 1, "C9": 2, "C12": 3.6, "C13": 4.6, "C16": 6.2, "C17": 7.2, "C6": 8.8}

def p_stars(p):
    if p < 1e-4: return "****"
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 0.05: return "*"
    return "ns"

rng = np.random.default_rng(42)
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
for ax, metric, ylabel, title, test_df, kw_p in [
    (axes[0], "width_length_ratio", "Central width : geodesic length",
     "Dumpy metric (central-40% width / geodesic length, 2.5x)", tests_wl, kw_wl_p),
    (axes[1], "length_um", "Geodesic body length (um, derived 2.5x scale)",
     "Body length (geodesic centerline, 2.5x)", tests_len, kw_len_p),
]:
    for c in ORDER:
        vals = df.loc[df["condition"] == c, metric].dropna().values
        x = XPOS[c]
        col = PALETTE[META[c][2]]
        ax.boxplot([vals], positions=[x], widths=0.55, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=col, alpha=0.35, edgecolor=col, linewidth=1.3),
                   medianprops=dict(color="black", linewidth=1.8),
                   whiskerprops=dict(color=col, linewidth=1.2),
                   capprops=dict(color=col, linewidth=1.2))
        ax.scatter(x + rng.normal(0, 0.09, size=len(vals)), vals, s=16, alpha=0.65, color=col, edgecolors="none", zorder=3)

    ymax = df[metric].quantile(0.98)
    yrng = ymax - df[metric].min()
    for pair_a, pair_b in [("C9", "C8"), ("C13", "C12"), ("C17", "C16")]:
        row_t = test_df[(test_df["a"] == pair_a) & (test_df["b"] == pair_b)].iloc[0]
        x1, x2 = XPOS[pair_b], XPOS[pair_a]
        y_top = max(df.loc[df["condition"].isin([pair_a, pair_b]), metric].max(), ymax * 0.85) + yrng * 0.08
        h = yrng * 0.03
        ax.plot([x1, x1, x2, x2], [y_top, y_top + h, y_top + h, y_top], color="#333333", lw=1.1)
        lbl = f"{p_stars(row_t['p_holm'])} (p={row_t['p_holm']:.2g})" if row_t["p_holm"] < 0.05 else "ns"
        ax.text((x1 + x2) / 2, y_top + h * 1.3, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks([XPOS[c] for c in ORDER])
    ax.set_xticklabels([f"{c}\n{META[c][0]}\n{META[c][1]}\n(n={int((df['condition']==c).sum())})" for c in ORDER], fontsize=8)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(f"{title}\nKruskal-Wallis p={kw_p:.2e}", fontsize=10, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

fig.suptitle("RNAi practical (2.5x dpy-5, revised centerline width & branch/ring-filtered)",
             fontsize=12, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(OUT_DIR / "dpy_25x_revised.png", dpi=220, bbox_inches="tight")

# Also render a zoomed C9 verification gallery showing the NEW central-arc magenta circle
sub_c9 = df[df["condition"] == "C9"].sort_values("width_length_ratio")
idx = np.unique(np.linspace(0, len(sub_c9) - 1, min(12, len(sub_c9))).round().astype(int))
picks = sub_c9.iloc[idx]
cache = {}
fig2, axes2 = plt.subplots(3, 4, figsize=(16, 11.5))
for k, (_, row) in enumerate(picks.iterrows()):
    ax = axes2[k // 4, k % 4]
    fn = row["filename"]
    if fn not in cache:
        im = ImageOps.exif_transpose(Image.open(PHOTOS / fn)).convert("RGB")
        ms = io.imread(MASKS_DIR / f"{Path(fn).stem}_mask.png")
        if ms.ndim > 2: ms = ms[..., 0]
        if im.size != (ms.shape[1], ms.shape[0]):
            im = im.resize((ms.shape[1], ms.shape[0]), Image.LANCZOS)
        cache[fn] = (np.asarray(im), ms.astype(np.int32))
    rgb, ms = cache[fn]
    m = (ms == int(row["object_label"]))
    sk = skeletonize(m)
    _, path, _, _ = longest_path_and_cycles(sk)
    ys, xs = np.nonzero(m)
    y0, x0 = max(0, ys.min() - 12), max(0, xs.min() - 12)
    y1, x1 = min(ms.shape[0], ys.max() + 13), min(ms.shape[1], xs.max() + 13)
    crop = rgb[y0:y1, x0:x1].astype(np.float32) * 0.75
    crop[m[y0:y1, x0:x1]] = 0.65 * crop[m[y0:y1, x0:x1]] + 0.35 * np.array([0, 220, 220])
    crop[sk[y0:y1, x0:x1]] = [255, 255, 0]
    for y, x in path:
        if y0 <= y < y1 and x0 <= x < x1:
            crop[y - y0, x - x0] = [57, 255, 20]
    ax.imshow(np.clip(crop, 0, 255).astype(np.uint8))
    ax.add_patch(Circle((row["mid_x"] - x0, row["mid_y"] - y0), radius=row["r_central_ds"],
                        fill=False, edgecolor="magenta", linewidth=2.0))
    ax.set_title(f"{Path(fn).stem} #{int(row['object_label'])}\nL={row['length_um']:.0f}um W={row['width_um']:.1f}um wl={row['width_length_ratio']:.3f}",
                 fontsize=8.5, family="monospace")
    ax.axis("off")
for k in range(len(picks), 12):
    axes2[k // 4, k % 4].axis("off")
fig2.suptitle("Revised C9 audit: central-40% diameter at arc midpoint (rings & 3-way clusters removed)",
              fontsize=11, fontweight="bold")
fig2.tight_layout()
fig2.savefig(OUT_DIR / "qc_skeleton" / "gallery_C9_revised.png", dpi=200, bbox_inches="tight")
print("\nwrote results_twardis/dpy_25x_revised.png and qc_skeleton/gallery_C9_revised.png")
