#!/usr/bin/env python3
"""
11a_extract_features.py

Builds the labelled mask dataset for the selector benchmark:
  * geometric features recomputed from the validated masks
  * frozen ImageNet visual features (ResNet18 + ResNet50) from RAW crops and
    mask-blanked crops (the latter is what the TWARDIS ViT classifier consumes)

Crops are saved RAW (no overlay) so nothing about the manual decision leaks.

Interpreter: needs torch + torchvision (optional). Run with a PyTorch environment:
  python3 analysis/selector/11a_extract_features.py
"""
from __future__ import annotations

import csv
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt
from skimage import io
from skimage.measure import euler_number, regionprops
from skimage.morphology import skeletonize

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.paths import FIGURES_DIR, ROOT, TABLES_DIR

PHOTOS = ROOT / "renamed"  # not shipped in this repo
MASKS_DIR = ROOT / "colab_out" / "twardis" / "masks"
PER_OBJ = TABLES_DIR / "dpy_25x_revised_per_object.csv"
DEC = TABLES_DIR / "manual_qc_decisions.csv"
CROP_DIR = FIGURES_DIR / "bench_crops"

CROP = 224
GEOM_NAMES = [
    "area_px", "length_px", "width_px", "wl_ratio", "extra_branch_px",
    "n_endpoints", "solidity", "eccentricity", "perimeter_px",
    "major_axis_px", "minor_axis_px", "extent", "aspect",
]


def longest_path_stats(sk):
    """Geodesic longest path length, the ordered path, endpoint count, cycle flag."""
    ys, xs = np.nonzero(sk)
    n = len(ys)
    if n < 2:
        return float(n), list(zip(ys.tolist(), xs.tolist())), n, False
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
    n_end = sum(1 for p, nb in adj.items() if len(nb) == 1)
    has_cycle = (n_end == 0) or (euler_number(sk, connectivity=2) < 1)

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
    return best_len, best_path, n_end, has_cycle


def total_skel_len(sk):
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


def build_dataset():
    CROP_DIR.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(PER_OBJ.open()))
    dec = {r["obj_id"]: r["decision"] for r in csv.DictReader(DEC.open())}
    for r in rows:
        r["obj_id"] = r["filename"].rsplit(".", 1)[0] + "__obj" + str(int(r["object_label"])).zfill(2)
    rows = [r for r in rows if r["obj_id"] in dec]
    print(f"loaded {len(rows)} labelled masks")

    recs, cache = [], {}
    for i, r in enumerate(rows, 1):
        fn = r["filename"]
        if fn not in cache:
            im = ImageOps.exif_transpose(Image.open(PHOTOS / fn)).convert("RGB")
            ms = io.imread(MASKS_DIR / f"{Path(fn).stem}_mask.png")
            if ms.ndim > 2:
                ms = ms[..., 0]
            if im.size != (ms.shape[1], ms.shape[0]):
                im = im.resize((ms.shape[1], ms.shape[0]), Image.LANCZOS)
            cache[fn] = (np.asarray(im), ms.astype(np.int32))
        rgb, ms = cache[fn]
        m = ms == int(r["object_label"])
        if not m.any():
            continue

        sk = skeletonize(m)
        geo_len, path, n_ep, cycle = longest_path_stats(sk)
        tot = total_skel_len(sk)
        dt = distance_transform_edt(m)
        if len(path) >= 5:
            i0 = int(0.30 * len(path))
            i1 = max(i0 + 1, int(0.70 * len(path)))
            r_central = float(np.median([dt[y, x] for y, x in path[i0:i1]]))
        else:
            ys, xs = np.nonzero(m)
            r_central = float(np.median(dt[ys, xs]))
        prop = regionprops(m.astype(np.uint8))[0]
        width_px = 2.0 * r_central
        length_px = geo_len

        ys, xs = np.nonzero(m)
        cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
        half = max(ys.max() - ys.min(), xs.max() - xs.min()) // 2 + 10
        y0, y1 = max(0, cy - half), min(ms.shape[0], cy + half + 1)
        x0, x1 = max(0, cx - half), min(ms.shape[1], cx + half + 1)

        raw = rgb[y0:y1, x0:x1]
        msk = m[y0:y1, x0:x1]
        masked = raw.copy()
        masked[~msk] = 0
        raw_pil = Image.fromarray(raw).resize((CROP, CROP), Image.BILINEAR)
        masked_pil = Image.fromarray(masked).resize((CROP, CROP), Image.BILINEAR)
        raw_pil.save(CROP_DIR / f"{r['obj_id']}_raw.png")
        masked_pil.save(CROP_DIR / f"{r['obj_id']}_masked.png")

        major = float(prop.axis_major_length)
        minor = float(prop.axis_minor_length)
        recs.append(dict(
            obj_id=r["obj_id"], filename=fn, condition=r["condition"],
            label=0 if dec[r["obj_id"]] == "keep" else 1,  # positive class = REJECT
            cycle=bool(cycle),
            geo=[
                float(prop.area), length_px, width_px,
                width_px / max(length_px, 1e-6), tot - geo_len, float(n_ep),
                float(prop.solidity), float(prop.eccentricity), float(prop.perimeter),
                major, minor, float(prop.extent), major / max(minor, 1e-6),
            ],
            raw=np.asarray(raw_pil, dtype=np.float32) / 255.0,
            masked=np.asarray(masked_pil, dtype=np.float32) / 255.0,
        ))
        if i % 75 == 0:
            print(f"  {i}/{len(rows)} crops + features")
    return recs


def extract_visual(recs, arch):
    if arch == "resnet18":
        net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    else:
        net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
    net.fc = nn.Identity()
    net.eval()

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def run(key):
        X = np.stack([r[key] for r in recs])
        X = torch.from_numpy(X).permute(0, 3, 1, 2)
        X = (X - mean) / std
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 32):
                out.append(net(X[i:i + 32]).numpy())
        return np.concatenate(out, axis=0)

    fr, fm = run("raw"), run("masked")
    print(f"{arch}: raw {fr.shape}, masked {fm.shape}")
    return fr, fm


def main():
    recs = build_dataset()
    print(f"dataset: {len(recs)} masks, rejects={sum(r['label'] for r in recs)}")
    fraw18, fmsk18 = extract_visual(recs, "resnet18")
    fraw50, fmsk50 = extract_visual(recs, "resnet50")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        TABLES_DIR / "bench_features.npz",
        fraw18=fraw18, fmsk18=fmsk18, fraw50=fraw50, fmsk50=fmsk50,
        geo=np.array([r["geo"] for r in recs], dtype=np.float64),
        cycle=np.array([r["cycle"] for r in recs]),
        y=np.array([r["label"] for r in recs]),
        groups=np.array([r["filename"] for r in recs]),
        conds=np.array([r["condition"] for r in recs]),
        obj_ids=np.array([r["obj_id"] for r in recs]),
    )
    print("wrote", TABLES_DIR / "bench_features.npz")


if __name__ == "__main__":
    main()
