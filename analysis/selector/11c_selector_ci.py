#!/usr/bin/env python3
"""
11c_selector_ci.py

Is the F1 gap between the tuned geometric RULE and the best learned probe real, or is it
inside the noise of 301 masks? Cluster bootstrap over IMAGES (the independence unit):
resample the 48 fields of view with replacement 5000 times, pool the held-out predictions,
and report the 95% percentile CI on each selector's F1 and on the paired difference.

Interpreter (numpy only): .venv/bin/python pipeline/11c_selector_ci.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path("/home/edel/research/rnai-practical")
OUT_DIR = ROOT / "results_twardis"
N_BOOT = 5000
SEED = 20261127



def prf(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def main():
    preds = np.load(OUT_DIR / "bench_preds.npz", allow_pickle=True)
    y = preds["y"]
    groups = preds["groups"]
    uniq = np.array(sorted(set(groups.tolist())))
    idx_by_group = {g: np.where(groups == g)[0] for g in uniq}

    schemes = {k: k.split("__", 1)[0] for k in preds.files if "__" in k}
    models = sorted({k.split("__", 1)[1] for k in preds.files if "__" in k})

    rng = np.random.default_rng(SEED)
    print(f"cluster bootstrap: {len(uniq)} images, {N_BOOT} resamples, n={len(y)}\n")

    for scheme in ("image", "condition"):
        print("=" * 96)
        print(f"scheme = leave-one-{'IMAGE' if scheme == 'image' else 'CONDITION'}-out")
        print("=" * 96)
        f1_boot = {m: [] for m in models}
        for _ in range(N_BOOT):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            rows = np.concatenate([idx_by_group[g] for g in pick])
            for m in models:
                key = f"{scheme}__{m}"
                if key not in preds.files:
                    continue
                f1_boot[m].append(prf(y[rows], preds[key][rows]))

        base = "RULE_geometry_tuned"
        print(f"{'selector':26s} {'F1':>6}  {'95% CI':>15}   {'dF1 vs rule':>12}  {'95% CI on dF1':>18}  {'P(dF1>0)':>9}")
        for m in sorted(models, key=lambda mm: -np.mean(f1_boot[mm]) if f1_boot[mm] else 0):
            arr = np.array(f1_boot[m])
            ci = f"[{np.percentile(arr, 2.5):.3f},{np.percentile(arr, 97.5):.3f}]"
            if m == base:
                print(f"{m:26s} {arr.mean():6.3f}  {ci:>15}   {'--':>12}  {'--':>18}  {'--':>9}")
                continue
            d = np.array(f1_boot[m]) - np.array(f1_boot[base])
            dci = f"[{np.percentile(d, 2.5):+.3f},{np.percentile(d, 97.5):+.3f}]"
            print(f"{m:26s} {arr.mean():6.3f}  {ci:>15}   {d.mean():+12.3f}  {dci:>18}  {(d > 0).mean():9.3f}")
        print()


if __name__ == "__main__":
    main()
