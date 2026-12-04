#!/usr/bin/env python3
"""Benchmark the deterministic geometric QC gate against learned visual/geometric probes.

Consolidates feature extraction (requires torch/torchvision + raw photographs),
grouped cross-validation (leave-one-image-out and leave-one-condition-out), and
cluster-bootstrap confidence intervals over images.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from skimage import io
from skimage.measure import regionprops

from worm_morphometry.arm import load_25x_reviewed
from worm_morphometry.config import COLAB_OUT_DIR, FIGURES_DIR, ROOT, TABLES_DIR
from worm_morphometry.geometry import midbody_width, skeleton_diagnostics

CROP = 224
LAMBDA = 0.1
PCA_K = 24
N_BOOT = 5000
SEED = 20261127

GEOM_NAMES = [
    "area_px",
    "length_px",
    "width_px",
    "wl_ratio",
    "extra_branch_px",
    "n_endpoints",
    "solidity",
    "eccentricity",
    "perimeter_px",
    "major_axis_px",
    "minor_axis_px",
    "extent",
    "aspect",
]
IDX = {n: i for i, n in enumerate(GEOM_NAMES)}


def _prf(y: np.ndarray, p: np.ndarray) -> dict[str, float | int]:
    y_arr = np.asarray(y)
    p_arr = np.asarray(p)
    tp = int(((y_arr == 1) & (p_arr == 1)).sum())
    fp = int(((y_arr == 0) & (p_arr == 1)).sum())
    fn = int(((y_arr == 1) & (p_arr == 0)).sum())
    tn = int(((y_arr == 0) & (p_arr == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=prec,
        recall=rec,
        f1=f1,
        accuracy=(tp + tn) / max(len(y_arr), 1),
    )


def _auc_score(y: np.ndarray, s: np.ndarray) -> float:
    y_arr = np.asarray(y)
    s_arr = np.asarray(s, dtype=np.float64)
    npos = int((y_arr == 1).sum())
    nneg = int((y_arr == 0).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(s_arr)
    ranks = np.empty(len(s_arr))
    ranks[order] = np.arange(1, len(s_arr) + 1)
    _, inv, counts = np.unique(s_arr, return_inverse=True, return_counts=True)
    for j, c in enumerate(counts):
        if c > 1:
            idx = np.where(inv == j)[0]
            ranks[idx] = ranks[idx].mean()
    return float((ranks[y_arr == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def _rule_predict(geo, cycle, bt, wk, ak, lookup, conds, global_med) -> np.ndarray:
    pred = np.zeros(len(geo), dtype=int)
    for i in range(len(geo)):
        w_med, a_med = lookup.get(conds[i], global_med)
        is_clump = geo[i][IDX["extra_branch_px"]] > bt
        is_ring = bool(cycle[i])
        is_size = (geo[i][IDX["width_px"]] > wk * w_med) or (geo[i][IDX["area_px"]] > ak * a_med)
        pred[i] = int(is_clump or is_ring or is_size)
    return pred


def _tune_rule(geo, cycle, conds, y):
    lookup, gw, ga = {}, [], []
    for c in set(conds):
        sel = [i for i, cc in enumerate(conds) if cc == c]
        lookup[c] = (
            float(np.median([geo[i][IDX["width_px"]] for i in sel])),
            float(np.median([geo[i][IDX["area_px"]] for i in sel])),
        )
        gw.extend([geo[i][IDX["width_px"]] for i in sel])
        ga.extend([geo[i][IDX["area_px"]] for i in sel])
    global_med = (float(np.median(gw)), float(np.median(ga)))
    best = None
    for bt in (5.0, 10.0, 20.0, 40.0):
        for wk in (1.3, 1.5, 1.7, 2.0, 99.0):
            for ak in (2.0, 2.2, 3.0, 99.0):
                p = _rule_predict(geo, cycle, bt, wk, ak, lookup, conds, global_med)
                f1 = float(_prf(y, p)["f1"])
                if best is None or f1 > best[0]:
                    best = (f1, bt, wk, ak, lookup, global_med)
    return best[1:]


def _standardise(Xtr: np.ndarray, Xte: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = Xtr.mean(0, keepdims=True)
    sd = Xtr.std(0, keepdims=True) + 1e-8
    return (Xtr - mu) / sd, (Xte - mu) / sd


def _pca_gram(Xtr: np.ndarray, k: int) -> np.ndarray:
    Xc = Xtr - Xtr.mean(0, keepdims=True)
    G = Xc @ Xc.T
    vals, vecs = np.linalg.eigh(G)
    order = np.argsort(vals)[::-1][:k]
    vals = np.maximum(vals[order], 1e-12)
    U = vecs[:, order]
    return (Xc.T @ U) / np.sqrt(vals)[None, :]


def _ridge_probe(
    Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, lam: float = LAMBDA
) -> tuple[np.ndarray, np.ndarray]:
    mu = Xtr.mean(0, keepdims=True)
    Xc = Xtr - mu
    yc = ytr.astype(np.float64) * 2 - 1
    yc = yc - yc.mean()
    d = Xc.shape[1]
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(d), Xc.T @ yc)
    s = (Xte - mu) @ w
    return s, (s > 0).astype(int)


def extract_features(photos_dir: Path, masks_dir: Path, tables_dir: Path, figures_dir: Path) -> bool:
    """Extract geometric and frozen ImageNet visual features into bench_features.npz."""
    try:
        import torch
        import torch.nn as nn
        import torchvision
    except ImportError:
        print("Skipping feature extraction: PyTorch / torchvision are not installed in this environment.")
        return False

    if not photos_dir.exists():
        print(f"Skipping feature extraction: raw photographs directory not found at {photos_dir}.")
        return False

    crop_dir = figures_dir / "bench_crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    df = load_25x_reviewed(tables_dir=tables_dir, keep_only=False)
    print(f"loaded {len(df)} labelled masks")

    recs, cache = [], {}
    for i, r in enumerate(df.itertuples(index=False), 1):
        fn = str(r.filename)
        if fn not in cache:
            im = ImageOps.exif_transpose(Image.open(photos_dir / fn)).convert("RGB")
            ms = io.imread(masks_dir / f"{Path(fn).stem}_mask.png")
            if ms.ndim > 2:
                ms = ms[..., 0]
            if im.size != (ms.shape[1], ms.shape[0]):
                im = im.resize((ms.shape[1], ms.shape[0]), Image.LANCZOS)
            cache[fn] = (np.asarray(im), ms.astype(np.int32))
        rgb, ms = cache[fn]
        m = ms == int(r.object_label)
        if not m.any():
            continue

        diag = skeleton_diagnostics(m)
        length_px = float(diag["geo_len_px"])
        width_px = float(midbody_width(m))
        prop = regionprops(m.astype(np.uint8))[0]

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
        raw_pil.save(crop_dir / f"{r.obj_id}_raw.png")
        masked_pil.save(crop_dir / f"{r.obj_id}_masked.png")

        major = float(prop.axis_major_length)
        minor = float(prop.axis_minor_length)
        recs.append(
            dict(
                obj_id=str(r.obj_id),
                filename=fn,
                condition=str(r.condition),
                label=0 if str(r.decision) == "keep" else 1,
                cycle=bool(diag["has_cycle"]),
                geo=[
                    float(prop.area),
                    length_px,
                    width_px,
                    width_px / max(length_px, 1e-6),
                    float(diag["extra_branch_px"]),
                    float(diag["n_endpoints"]),
                    float(prop.solidity),
                    float(prop.eccentricity),
                    float(prop.perimeter),
                    major,
                    minor,
                    float(prop.extent),
                    major / max(minor, 1e-6),
                ],
                raw=np.asarray(raw_pil, dtype=np.float32) / 255.0,
                masked=np.asarray(masked_pil, dtype=np.float32) / 255.0,
            )
        )
        if i % 75 == 0:
            print(f"  {i}/{len(df)} crops + features")

    def _extract_visual(arch: str) -> tuple[np.ndarray, np.ndarray]:
        if arch == "resnet18":
            net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        else:
            net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
        net.fc = nn.Identity()
        net.eval()

        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

        def run(key: str) -> np.ndarray:
            X = np.stack([rec[key] for rec in recs])
            X_t = (torch.from_numpy(X).permute(0, 3, 1, 2) - mean) / std
            out = []
            with torch.no_grad():
                for start in range(0, len(X_t), 32):
                    out.append(net(X_t[start : start + 32]).numpy())
            return np.concatenate(out, axis=0)

        fr, fm = run("raw"), run("masked")
        print(f"{arch}: raw {fr.shape}, masked {fm.shape}")
        return fr, fm

    fraw18, fmsk18 = _extract_visual("resnet18")
    fraw50, fmsk50 = _extract_visual("resnet50")
    tables_dir.mkdir(parents=True, exist_ok=True)
    out_npz = tables_dir / "bench_features.npz"
    np.savez_compressed(
        out_npz,
        fraw18=fraw18,
        fmsk18=fmsk18,
        fraw50=fraw50,
        fmsk50=fmsk50,
        geo=np.array([rec["geo"] for rec in recs], dtype=np.float64),
        cycle=np.array([rec["cycle"] for rec in recs]),
        y=np.array([rec["label"] for rec in recs]),
        groups=np.array([rec["filename"] for rec in recs]),
        conds=np.array([rec["condition"] for rec in recs]),
        obj_ids=np.array([rec["obj_id"] for rec in recs]),
    )
    print("wrote", out_npz)
    return True


def run_cv(d, key: str, pca_k: int = PCA_K):
    y = np.asarray(d["y"])
    geo = np.asarray(d["geo"], dtype=np.float64)
    cycle = np.asarray(d["cycle"])
    conds = list(d["conds"])
    groups = list(d["groups"] if key == "image" else d["conds"])
    visual = {
        "resnet18_raw": d["fraw18"],
        "resnet18_masked": d["fmsk18"],
        "resnet50_raw": d["fraw50"],
        "resnet50_masked": d["fmsk50"],
    }
    models = ["RULE_geometry_tuned", "GEO_only"] + ["VIS_" + k for k in visual] + ["GEO+VIS_resnet50_raw"]
    scores = {m: np.full(len(y), np.nan) for m in models}
    preds = {m: np.zeros(len(y), dtype=int) for m in models}

    for g in sorted(set(groups)):
        te = np.array([i for i, gg in enumerate(groups) if gg == g])
        tr = np.array([i for i, gg in enumerate(groups) if gg != g])
        if len(te) == 0:
            continue

        bt, wk, ak, lookup, gmed = _tune_rule(
            [geo[i] for i in tr],
            [cycle[i] for i in tr],
            [conds[i] for i in tr],
            y[tr],
        )
        preds["RULE_geometry_tuned"][te] = _rule_predict(
            [geo[i] for i in te],
            [cycle[i] for i in te],
            bt,
            wk,
            ak,
            lookup,
            [conds[i] for i in te],
            gmed,
        )
        scores["RULE_geometry_tuned"][te] = preds["RULE_geometry_tuned"][te].astype(float)

        Gtr, Gte = _standardise(geo[tr], geo[te])
        s, p = _ridge_probe(Gtr, y[tr], Gte)
        scores["GEO_only"][te], preds["GEO_only"][te] = s, p

        red = {}
        for name, F in visual.items():
            Ftr, Fte = _standardise(F[tr].astype(np.float64), F[te].astype(np.float64))
            k = min(pca_k, Ftr.shape[0] - 1, Ftr.shape[1])
            W = _pca_gram(Ftr, k)
            Atr, Ate = Ftr @ W, Fte @ W
            red[name] = (Atr, Ate)
            s, p = _ridge_probe(Atr, y[tr], Ate)
            scores["VIS_" + name][te], preds["VIS_" + name][te] = s, p

        Atr, Ate = red["resnet50_raw"]
        s, p = _ridge_probe(np.hstack([Gtr, Atr]), y[tr], np.hstack([Gte, Ate]))
        scores["GEO+VIS_resnet50_raw"][te], preds["GEO+VIS_resnet50_raw"][te] = s, p

    out = {}
    for m in models:
        r = _prf(y, preds[m])
        r["auc"] = float(_auc_score(y, scores[m])) if not np.isnan(scores[m]).any() else float("nan")
        out[m] = r
    out["MAJORITY_keep_all"] = _prf(y, np.zeros(len(y), dtype=int))
    out["MAJORITY_keep_all"]["auc"] = float("nan")
    return out, preds, scores


def run_benchmark(tables_dir: Path) -> bool:
    feat_path = tables_dir / "bench_features.npz"
    if not feat_path.exists():
        print(
            f"Skipping selector benchmark: {feat_path} not found "
            "(requires running --stage extract with torch/torchvision and raw photographs)."
        )
        return False

    d = np.load(feat_path, allow_pickle=True)
    n = len(d["y"])
    print(f"loaded {n} masks | rejects={int(d['y'].sum())} | keeps={int((d['y'] == 0).sum())}")
    print(f"grouping units: {len(set(d['groups']))} images, {len(set(d['conds']))} conditions")
    print("positive class = REJECT a SAM2 mask\n")

    results = {}
    all_preds = {}
    for key, label in (("image", "leave-one-IMAGE-out"), ("condition", "leave-one-CONDITION-out")):
        print("=" * 84)
        print(label)
        print("=" * 84)
        res, preds, _ = run_cv(d, key)
        results[key] = res
        all_preds[key] = {m: preds[m].copy() for m in preds}
        print(
            f"{'selector':26s} {'prec':>6} {'rec':>6} {'F1':>6} {'AUC':>6} {'acc':>6}   "
            f"{'TP':>3} {'FP':>3} {'FN':>3} {'TN':>4}"
        )
        for m, r in sorted(res.items(), key=lambda kv: -kv[1]["f1"]):
            print(
                f"{m:26s} {r['precision']:6.3f} {r['recall']:6.3f} {r['f1']:6.3f} "
                f"{r['auc']:6.3f} {r['accuracy']:6.3f}   {r['tp']:3d} {r['fp']:3d} {r['fn']:3d} {r['tn']:4d}"
            )
        print()

    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / "selector_benchmark.json").write_text(json.dumps(results, indent=2))
    with (tables_dir / "selector_benchmark.csv").open("w") as fh:
        fh.write("scheme,selector,precision,recall,f1,auc,accuracy,tp,fp,fn,tn\n")
        for scheme, res in results.items():
            for m, r in res.items():
                fh.write(
                    f"{scheme},{m},{r['precision']:.4f},{r['recall']:.4f},{r['f1']:.4f},"
                    f"{r['auc']:.4f},{r['accuracy']:.4f},{r['tp']},{r['fp']},{r['fn']},{r['tn']}\n"
                )
    blob = {"y": np.asarray(d["y"]), "groups": np.asarray(d["groups"]), "conds": np.asarray(d["conds"])}
    for scheme, pd_ in all_preds.items():
        for m, arr in pd_.items():
            blob[f"{scheme}__{m}"] = arr
    np.savez_compressed(tables_dir / "bench_preds.npz", **blob)
    print("wrote", tables_dir / "bench_preds.npz")
    print("wrote", tables_dir / "selector_benchmark.json")
    print("wrote", tables_dir / "selector_benchmark.csv")
    return True


def run_ci(tables_dir: Path) -> bool:
    preds_path = tables_dir / "bench_preds.npz"
    if not preds_path.exists():
        print(f"Skipping selector bootstrap CI: {preds_path} not found (generated by --stage benchmark).")
        return False

    preds = np.load(preds_path, allow_pickle=True)
    y = preds["y"]
    groups = preds["groups"]
    uniq = np.array(sorted(set(groups.tolist())))
    idx_by_group = {g: np.where(groups == g)[0] for g in uniq}
    models = sorted({k.split("__", 1)[1] for k in preds.files if "__" in k})

    rng = np.random.default_rng(SEED)
    print(f"cluster bootstrap: {len(uniq)} images, {N_BOOT} resamples, n={len(y)}\n")

    for scheme in ("image", "condition"):
        print("=" * 96)
        print(f"scheme = leave-one-{'IMAGE' if scheme == 'image' else 'CONDITION'}-out")
        print("=" * 96)
        f1_boot: dict[str, list[float]] = {m: [] for m in models}
        for _ in range(N_BOOT):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            rows = np.concatenate([idx_by_group[g] for g in pick])
            for m in models:
                key = f"{scheme}__{m}"
                if key not in preds.files:
                    continue
                f1_boot[m].append(float(_prf(y[rows], preds[key][rows])["f1"]))

        base = "RULE_geometry_tuned"
        print(
            f"{'selector':26s} {'F1':>6}  {'95% CI':>15}   "
            f"{'dF1 vs rule':>12}  {'95% CI on dF1':>18}  {'P(dF1>0)':>9}"
        )
        for m in sorted(models, key=lambda mm: -np.mean(f1_boot[mm]) if f1_boot[mm] else 0):
            arr = np.array(f1_boot[m])
            ci = f"[{np.percentile(arr, 2.5):.3f},{np.percentile(arr, 97.5):.3f}]"
            if m == base:
                print(f"{m:26s} {arr.mean():6.3f}  {ci:>15}   {'--':>12}  {'--':>18}  {'--':>9}")
                continue
            diff = arr - np.array(f1_boot[base])
            dci = f"[{np.percentile(diff, 2.5):+.3f},{np.percentile(diff, 97.5):+.3f}]"
            print(f"{m:26s} {arr.mean():6.3f}  {ci:>15}   {diff.mean():+12.3f}  {dci:>18}  {(diff > 0).mean():9.3f}")
        print()
    return True


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("all", "extract", "benchmark", "ci"),
        default="all",
        help="Which stage(s) of the selector benchmark to run.",
    )
    parser.add_argument(
        "--photos",
        type=Path,
        default=ROOT / "renamed",
        help="Directory containing renamed raw photographs (not shipped in repo).",
    )
    parser.add_argument(
        "--masks",
        type=Path,
        default=COLAB_OUT_DIR / "twardis" / "masks",
        help="Directory containing *_mask.png label masks.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.stage in ("all", "extract"):
        if args.stage == "extract" or not (TABLES_DIR / "bench_features.npz").exists():
            extract_features(args.photos, args.masks, TABLES_DIR, FIGURES_DIR)
    if args.stage in ("all", "benchmark"):
        run_benchmark(TABLES_DIR)
    if args.stage in ("all", "ci"):
        run_ci(TABLES_DIR)


if __name__ == "__main__":
    main()
