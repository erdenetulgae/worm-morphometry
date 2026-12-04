#!/usr/bin/env python3
"""
11b_selector_benchmark.py

Does a LEARNED selector beat the deterministic GEOMETRIC gate at deciding which
SAM2 masks are real single worms? Labels = blinded WormTinder calls (positive = REJECT).

Honesty rules:
  * Grouped CV only: leave-one-IMAGE-out (55 folds) and leave-one-CONDITION-out (8 folds).
    Per-mask k-fold would leak lighting/focal plane and inflate F1.
  * PCA and standardisation are fit on training folds only.
  * The GEOMETRIC RULE has its thresholds grid-searched inside each training fold, so the
    rule and the learners get an identical deal.
  * Under leave-one-CONDITION-out an unseen test condition has no training median width/
    area, so the rule falls back to the global training median. That is a real weakness of
    the rule under domain shift, and it is reported rather than hidden.

Probe = closed-form L2-regularised linear probe (ridge on +/-1 labels). Deterministic, no
optimiser schedule to tune. PCA uses the Gram trick (n<<d) so folds are fast.

Interpreter: needs numpy only, but the feature .npz was built with torch/torchvision:
  python3 analysis/selector/11b_selector_benchmark.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.paths import TABLES_DIR

GEOM_NAMES = [
    "area_px", "length_px", "width_px", "wl_ratio", "extra_branch_px",
    "n_endpoints", "solidity", "eccentricity", "perimeter_px",
    "major_axis_px", "minor_axis_px", "extent", "aspect",
]
IDX = {n: i for i, n in enumerate(GEOM_NAMES)}
LAMBDA = 0.1
PCA_K = 24


def prf(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, f1=f1,
                accuracy=(tp + tn) / max(len(y), 1))


def auc_score(y, s):
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    npos = int((y == 1).sum())
    nneg = int((y == 0).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    for j, c in enumerate(counts):
        if c > 1:
            idx = np.where(inv == j)[0]
            ranks[idx] = ranks[idx].mean()
    return (ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def rule_predict(geo, cycle, bt, wk, ak, lookup, conds, global_med):
    pred = np.zeros(len(geo), dtype=int)
    for i in range(len(geo)):
        w_med, a_med = lookup.get(conds[i], global_med)
        is_clump = geo[i][IDX["extra_branch_px"]] > bt
        is_ring = bool(cycle[i])
        is_size = (geo[i][IDX["width_px"]] > wk * w_med) or (geo[i][IDX["area_px"]] > ak * a_med)
        pred[i] = int(is_clump or is_ring or is_size)
    return pred


def tune_rule(geo, cycle, conds, y):
    lookup, gw, ga = {}, [], []
    for c in set(conds):
        sel = [i for i, cc in enumerate(conds) if cc == c]
        lookup[c] = (float(np.median([geo[i][IDX["width_px"]] for i in sel])),
                     float(np.median([geo[i][IDX["area_px"]] for i in sel])))
        gw.extend([geo[i][IDX["width_px"]] for i in sel])
        ga.extend([geo[i][IDX["area_px"]] for i in sel])
    global_med = (float(np.median(gw)), float(np.median(ga)))
    best = None
    for bt in (5.0, 10.0, 20.0, 40.0):
        for wk in (1.3, 1.5, 1.7, 2.0, 99.0):
            for ak in (2.0, 2.2, 3.0, 99.0):
                p = rule_predict(geo, cycle, bt, wk, ak, lookup, conds, global_med)
                f1 = prf(y, p)["f1"]
                if best is None or f1 > best[0]:
                    best = (f1, bt, wk, ak, lookup, global_med)
    return best[1:]


def standardise(Xtr, Xte):
    mu = Xtr.mean(0, keepdims=True)
    sd = Xtr.std(0, keepdims=True) + 1e-8
    return (Xtr - mu) / sd, (Xte - mu) / sd


def pca_gram(Xtr, k):
    """Top-k PCA directions via the n x n Gram matrix (n << d)."""
    Xc = Xtr - Xtr.mean(0, keepdims=True)
    G = Xc @ Xc.T
    vals, vecs = np.linalg.eigh(G)
    order = np.argsort(vals)[::-1][:k]
    vals = np.maximum(vals[order], 1e-12)
    U = vecs[:, order]
    return (Xc.T @ U) / np.sqrt(vals)[None, :]


def ridge_probe(Xtr, ytr, Xte, lam=LAMBDA):
    """Closed-form L2 linear probe on +/-1 labels. Returns (scores, binary preds)."""
    mu = Xtr.mean(0, keepdims=True)
    Xc = Xtr - mu
    yc = ytr.astype(np.float64) * 2 - 1
    yc = yc - yc.mean()
    d = Xc.shape[1]
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(d), Xc.T @ yc)
    s = (Xte - mu) @ w
    return s, (s > 0).astype(int)


def run_cv(d, key, pca_k=PCA_K):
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

        bt, wk, ak, lookup, gmed = tune_rule([geo[i] for i in tr], [cycle[i] for i in tr],
                                            [conds[i] for i in tr], y[tr])
        preds["RULE_geometry_tuned"][te] = rule_predict(
            [geo[i] for i in te], [cycle[i] for i in te], bt, wk, ak, lookup,
            [conds[i] for i in te], gmed)
        # rule has no continuous score; use its binary call as the score for AUC
        scores["RULE_geometry_tuned"][te] = preds["RULE_geometry_tuned"][te].astype(float)

        Gtr, Gte = standardise(geo[tr], geo[te])
        s, p = ridge_probe(Gtr, y[tr], Gte)
        scores["GEO_only"][te], preds["GEO_only"][te] = s, p

        red = {}
        for name, F in visual.items():
            Ftr, Fte = standardise(F[tr].astype(np.float64), F[te].astype(np.float64))
            k = min(pca_k, Ftr.shape[0] - 1, Ftr.shape[1])
            W = pca_gram(Ftr, k)
            Atr, Ate = Ftr @ W, Fte @ W
            red[name] = (Atr, Ate)
            s, p = ridge_probe(Atr, y[tr], Ate)
            scores["VIS_" + name][te], preds["VIS_" + name][te] = s, p

        Atr, Ate = red["resnet50_raw"]
        s, p = ridge_probe(np.hstack([Gtr, Atr]), y[tr], np.hstack([Gte, Ate]))
        scores["GEO+VIS_resnet50_raw"][te], preds["GEO+VIS_resnet50_raw"][te] = s, p

    out = {}
    for m in models:
        r = prf(y, preds[m])
        r["auc"] = float(auc_score(y, scores[m])) if not np.isnan(scores[m]).any() else float("nan")
        out[m] = r
    out["MAJORITY_keep_all"] = prf(y, np.zeros(len(y), dtype=int))
    out["MAJORITY_keep_all"]["auc"] = float("nan")
    return out, preds, scores


def main():
    d = np.load(TABLES_DIR / "bench_features.npz", allow_pickle=True)  # not shipped in this repo (generated by 11a_extract_features.py)
    n = len(d["y"])
    print(f"loaded {n} masks | rejects={int(d['y'].sum())} | keeps={int((d['y'] == 0).sum())}")
    print(f"grouping units: {len(set(d['groups']))} images, {len(set(d['conds']))} conditions")
    print("positive class = REJECT a SAM2 mask\n")

    results = {}
    all_preds = {}
    for key, label in (("image", "leave-one-IMAGE-out"), ("condition", "leave-one-CONDITION-out")):
        print("=" * 84)
        print(f"{label}")
        print("=" * 84)
        res, preds, scores = run_cv(d, key)
        results[key] = res
        all_preds[key] = {m: preds[m].copy() for m in preds}
        print(f"{'selector':26s} {'prec':>6} {'rec':>6} {'F1':>6} {'AUC':>6} {'acc':>6}   {'TP':>3} {'FP':>3} {'FN':>3} {'TN':>4}")
        for m, r in sorted(res.items(), key=lambda kv: -kv[1]["f1"]):
            print(f"{m:26s} {r['precision']:6.3f} {r['recall']:6.3f} {r['f1']:6.3f} "
                  f"{r['auc']:6.3f} {r['accuracy']:6.3f}   {r['tp']:3d} {r['fp']:3d} {r['fn']:3d} {r['tn']:4d}")
        print()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / "selector_benchmark.json").write_text(json.dumps(results, indent=2))
    with (TABLES_DIR / "selector_benchmark.csv").open("w") as fh:
        fh.write("scheme,selector,precision,recall,f1,auc,accuracy,tp,fp,fn,tn\n")
        for scheme, res in results.items():
            for m, r in res.items():
                fh.write(f"{scheme},{m},{r['precision']:.4f},{r['recall']:.4f},{r['f1']:.4f},"
                         f"{r['auc']:.4f},{r['accuracy']:.4f},{r['tp']},{r['fp']},{r['fn']},{r['tn']}\n")
    blob = {"y": np.asarray(d["y"]), "groups": np.asarray(d["groups"]), "conds": np.asarray(d["conds"])}
    for scheme, pd_ in all_preds.items():
        for m, arr in pd_.items():
            blob[f"{scheme}__{m}"] = arr
    np.savez_compressed(TABLES_DIR / "bench_preds.npz", **blob)
    print("wrote", TABLES_DIR / "bench_preds.npz")
    print("wrote", TABLES_DIR / "selector_benchmark.json")
    print("wrote", TABLES_DIR / "selector_benchmark.csv")


if __name__ == "__main__":
    main()