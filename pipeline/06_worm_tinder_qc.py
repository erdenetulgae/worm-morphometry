#!/usr/bin/env python3
"""06_worm_tinder_qc.py — Blinded Tinder-style pass/fail reviewer for 2.5x worm masks.

Usage:
  1. Start reviewer UI (auto-renders crops once, opens on http://127.0.0.1:8765):
       .venv/bin/python pipeline/06_worm_tinder_qc.py
  2. After reviewing, re-run stats & plots using ONLY your 'keep' decisions:
       .venv/bin/python pipeline/06_worm_tinder_qc.py --analyze
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "worm-morphometry"
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy import stats
from skimage import io
from skimage.morphology import skeletonize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.paths import (
    FIGURES_DIR,
    ROOT,
    TABLES_DIR,
    control_conditions,
    dpy_25x_meta,
    dpy_25x_pairs,
)

PHOTOS = ROOT / "renamed"  # not shipped in this repo
MASKS_DIR = ROOT / "colab_out" / "twardis" / "masks"
IN_CSV = TABLES_DIR / "dpy_25x_revised_per_object.csv"
CROPS_DIR = FIGURES_DIR / "qc_tinder_crops"
DECISIONS_CSV = TABLES_DIR / "manual_qc_decisions.csv"

ORDER, META = dpy_25x_meta(ev_label="EV (L4440)")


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


def make_id(row) -> str:
    return f"{Path(row['filename']).stem}__obj{int(row['object_label']):02d}"


def ensure_crops(df: pd.DataFrame) -> None:
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    todo = [r for _, r in df.iterrows() if not (CROPS_DIR / f"{make_id(r)}.png").exists()]
    if not todo:
        print(f"All {len(df)} crops already rendered in {CROPS_DIR}")
        return
    print(f"Rendering {len(todo)} side-by-side crops into {CROPS_DIR} ...")
    cache = {}
    for idx, row in enumerate(todo, 1):
        fn = row["filename"]
        if fn not in cache:
            im = ImageOps.exif_transpose(Image.open(PHOTOS / fn)).convert("RGB")
            ms = io.imread(MASKS_DIR / f"{Path(fn).stem}_mask.png")
            if ms.ndim > 2:
                ms = ms[..., 0]
            if im.size != (ms.shape[1], ms.shape[0]):
                im = im.resize((ms.shape[1], ms.shape[0]), Image.LANCZOS)
            cache[fn] = (np.asarray(im), ms.astype(np.int32))
        rgb, ms = cache[fn]
        m = ms == int(row["object_label"])
        ys, xs = np.nonzero(m)
        pad = 18
        y0, x0 = max(0, ys.min() - pad), max(0, xs.min() - pad)
        y1, x1 = min(ms.shape[0], ys.max() + pad + 1), min(ms.shape[1], xs.max() + pad + 1)

        raw_c = rgb[y0:y1, x0:x1]
        ov_c = raw_c.astype(np.float32) * 0.72
        m_c = m[y0:y1, x0:x1]
        sk = skeletonize(m)
        path = longest_path(sk)
        ov_c[m_c] = 0.60 * ov_c[m_c] + 0.40 * np.array([0, 230, 230])
        ov_c[sk[y0:y1, x0:x1]] = [255, 255, 0]
        for y, x in path:
            if y0 <= y < y1 and x0 <= x < x1:
                ov_c[y - y0, x - x0] = [57, 255, 20]

        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.8), dpi=130)
        axes[0].imshow(raw_c)
        axes[0].set_title("Raw brightfield", fontsize=9)
        axes[0].axis("off")
        axes[1].imshow(np.clip(ov_c, 0, 255).astype(np.uint8))
        axes[1].add_patch(
            Circle((row["mid_x"] - x0, row["mid_y"] - y0),
                   radius=row["r_central_ds"], fill=False, edgecolor="magenta", linewidth=2.0)
        )
        axes[1].set_title("Mask + centerline + central width", fontsize=9)
        axes[1].axis("off")
        fig.tight_layout(pad=0.4)
        fig.savefig(CROPS_DIR / f"{make_id(row)}.png", bbox_inches="tight")
        plt.close(fig)
        if idx % 50 == 0 or idx == len(todo):
            print(f"  {idx}/{len(todo)} crops done")


def load_decisions() -> dict[str, str]:
    if not DECISIONS_CSV.exists():
        return {}
    out = {}
    with DECISIONS_CSV.open(newline="") as fh:
        for r in csv.DictReader(fh):
            out[r["obj_id"]] = r["decision"]
    return out


def save_decisions(decisions: dict[str, str], id_to_meta: dict[str, dict]) -> None:
    with DECISIONS_CSV.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["obj_id", "filename", "condition", "object_label", "decision"])
        w.writeheader()
        for oid, dec in sorted(decisions.items()):
            m = id_to_meta.get(oid, {})
            w.writerow(dict(obj_id=oid, filename=m.get("filename", ""),
                            condition=m.get("condition", ""),
                            object_label=m.get("object_label", ""), decision=dec))


HTML_PAGE = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Worm QC Tinder (Blinded)</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; background: #121417; color: #e8eaed;
         margin: 0; padding: 20px; display: flex; flex-direction: column; align-items: center; }
  .bar { width: 100%; max-width: 900px; display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
  .prog { width: 100%; max-width: 900px; height: 8px; background: #262a30; border-radius: 4px; overflow: hidden; margin-bottom: 16px; }
  .prog-fill { height: 100%; background: #2dd4bf; transition: width 0.15s; }
  .card { background: #1c1f24; border: 1px solid #2e333b; border-radius: 12px; padding: 16px;
          max-width: 900px; width: 100%; text-align: center; box-shadow: 0 8px 30px rgba(0,0,0,0.4); }
  .card img { max-width: 100%; max-height: 58vh; border-radius: 8px; background: #000; }
  .meta { font-family: ui-monospace, monospace; font-size: 13px; color: #9aa0a6; margin: 10px 0; }
  .btns { display: flex; gap: 16px; justify-content: center; margin-top: 14px; }
  button { font-size: 16px; font-weight: 600; padding: 12px 28px; border: none; border-radius: 8px; cursor: pointer; }
  .rej { background: #dc2626; color: white; }
  .rej:hover { background: #ef4444; }
  .keep { background: #16a34a; color: white; }
  .keep:hover { background: #22c55e; }
  .undo { background: #374151; color: #e5e7eb; padding: 10px 18px; font-size: 14px; }
  .undo:hover { background: #4b5563; }
  .hint { color: #9aa0a6; font-size: 12px; margin-top: 12px; }
  label { font-size: 13px; color: #cbd5e1; cursor: pointer; }
</style>
</head>
<body>
  <div class="bar">
    <div><strong>Worm Mask QC (Blinded)</strong> &nbsp; <span id="stats">loading...</span></div>
    <div>
      <label><input type="checkbox" id="blind" checked> Blinded (hide condition)</label>
      &nbsp;&nbsp;
      <button class="undo" onclick="undo()">Undo (U / Backspace)</button>
    </div>
  </div>
  <div class="prog"><div class="prog-fill" id="pfill" style="width:0%"></div></div>
  <div class="card" id="card">
    <img id="img" src="" alt="worm crop">
    <div class="meta" id="meta"></div>
    <div class="btns">
      <button class="rej" onclick="decide('reject')">&#8592; Reject (A / Left)</button>
      <button class="keep" onclick="decide('keep')">Keep (D / Right / Space) &#8594;</button>
    </div>
    <div class="hint">Keep = single whole worm + accurate centerline &amp; central width circle. Reject = clump, ring, split fragment, or wrong width. Auto-saves every click.</div>
  </div>
<script>
let items = [], decisions = {}, historyStack = [], current = null;

async function load() {
  const r = await fetch('/api/state');
  const d = await r.json();
  items = d.items;
  decisions = d.decisions;
  nextCard();
}

function nextCard() {
  const total = items.length;
  const done = Object.keys(decisions).length;
  const kept = Object.values(decisions).filter(v => v === 'keep').length;
  const rej = done - kept;
  document.getElementById('stats').textContent = `${done}/${total} reviewed (${kept} kept, ${rej} rejected)`;
  document.getElementById('pfill').style.width = `${(100 * done / Math.max(1, total)).toFixed(1)}%`;

  current = items.find(it => !(it.obj_id in decisions)) || null;
  if (!current) {
    document.getElementById('card').innerHTML =
      `<h2>All ${total} worms reviewed!</h2>
       <p>${kept} kept, ${rej} rejected. Saved to <code>results/tables/manual_qc_decisions.csv</code>.</p>
       <p>Now run: <code>.venv/bin/python pipeline/06_worm_tinder_qc.py --analyze</code></p>`;
    return;
  }
  document.getElementById('img').src = `/crops/${current.obj_id}.png`;
  updateMeta();
}

function updateMeta() {
  if (!current) return;
  const blind = document.getElementById('blind').checked;
  document.getElementById('meta').textContent = blind
    ? `Card #${Object.keys(decisions).length + 1} / ${items.length}  |  L=${current.length_um.toFixed(0)} um  W=${current.width_um.toFixed(1)} um  w:l=${current.wl.toFixed(3)}`
    : `${current.condition} (${current.strain} ${current.rnai})  ${current.obj_id}  |  L=${current.length_um.toFixed(0)} um  W=${current.width_um.toFixed(1)} um  w:l=${current.wl.toFixed(3)}  auto=${current.auto_flag || 'kept'}`;
}

async function decide(dec) {
  if (!current) return;
  const oid = current.obj_id;
  decisions[oid] = dec;
  historyStack.push(oid);
  await fetch('/api/decide', { method: 'POST', headers: {'Content-Type': 'application/json'},
                               body: JSON.stringify({obj_id: oid, decision: dec}) });
  nextCard();
}

async function undo() {
  if (!historyStack.length) return;
  const oid = historyStack.pop();
  delete decisions[oid];
  await fetch('/api/undo', { method: 'POST', headers: {'Content-Type': 'application/json'},
                             body: JSON.stringify({obj_id: oid}) });
  nextCard();
}

document.getElementById('blind').addEventListener('change', updateMeta);
document.addEventListener('keydown', e => {
  if (e.key === 'ArrowRight' || e.key === 'd' || e.key === 'D' || e.key === ' ') { e.preventDefault(); decide('keep'); }
  else if (e.key === 'ArrowLeft' || e.key === 'a' || e.key === 'A') { e.preventDefault(); decide('reject'); }
  else if (e.key === 'Backspace' || e.key === 'u' || e.key === 'U') { e.preventDefault(); undo(); }
});
load();
</script>
</body>
</html>
"""


def run_analyze(df: pd.DataFrame) -> None:
    dec = load_decisions()
    if not dec:
        raise SystemExit(f"No decisions found in {DECISIONS_CSV}. Review worms first.")
    df["obj_id"] = [make_id(r) for _, r in df.iterrows()]
    df["manual_qc"] = df["obj_id"].map(dec).fillna("unreviewed")
    kept = df[df["manual_qc"] == "keep"].copy()
    print(f"Manual QC decisions: {len(dec)} reviewed -> {len(kept)} kept, {(df['manual_qc']=='reject').sum()} rejected\n")

    summary = (
        kept.groupby("condition")
            .agg(
                strain=("strain", "first"), rnai=("rnai", "first"),
                n=("length_um", "size"),
                wl_median=("width_length_ratio", "median"),
                wl_iqr=("width_length_ratio", lambda s: s.quantile(0.75) - s.quantile(0.25)),
                len_um_median=("length_um", "median"),
                width_um_median=("width_um", "median"),
            )
            .reindex(ORDER)
    )
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TABLES_DIR / "dpy_25x_manual_qc_summary.csv")
    print(summary.to_string())

    ev = kept[kept["condition"].isin(control_conditions())]
    gate = float(np.percentile(ev["width_length_ratio"], 90))
    print(f"\nEV 90th-pct Dpy gate: W/L > {gate:.4f}")
    for c in ORDER:
        sub = kept[kept["condition"] == c]
        if len(sub):
            print(f"  {c:3s} (n={len(sub):2d}): {(sub['width_length_ratio'] > gate).mean()*100:5.1f}% in Dpy gate")

    PAIRS = dpy_25x_pairs()
    for metric in ("width_length_ratio", "length_um"):
        groups = [kept.loc[kept["condition"] == c, metric].values for c in ORDER if (kept["condition"] == c).sum() >= 3]
        h, p = stats.kruskal(*groups)
        print(f"\n=== Manual-QC {metric} (Kruskal-Wallis H={h:.2f}, p={p:.4g}) ===")
        rows = []
        for a, b, lbl in PAIRS:
            va = kept.loc[kept["condition"] == a, metric].values
            vb = kept.loc[kept["condition"] == b, metric].values
            if len(va) >= 2 and len(vb) >= 2:
                u, pr = stats.mannwhitneyu(va, vb, alternative="two-sided")
                rows.append(dict(pair=lbl, n_a=len(va), n_b=len(vb), med_a=np.median(va), med_b=np.median(vb), p_raw=pr))
        res = pd.DataFrame(rows)
        idx = np.argsort(res["p_raw"].values)
        m = len(res)
        padj = np.empty(m)
        rm = 0.0
        for rnk, i in enumerate(idx):
            rm = max(rm, min(1.0, res["p_raw"].values[i] * (m - rnk)))
            padj[i] = rm
        res["p_holm"] = padj
        print(res.to_string(index=False))

    # Plot 2D flow-gating figure on manually validated worms
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5), sharex=True, sharey=True)
    xmax = max(230, float(kept["length_um"].quantile(0.99)) * 1.08)
    ymax = max(20, float(kept["width_um"].quantile(0.99)) * 1.15)
    xs = np.linspace(0, xmax, 200)
    style_by_group = {
        "control": ("#4c78a8", "o", "EV"),
        "spec_ctrl": ("#888888", "^", "GFP"),
        "dpy": ("#e45756", "s", "dpy-5"),
    }
    strains_in_order = list(dict.fromkeys(META[c][0] for c in ORDER))
    ref_ev = next(c for c in ORDER if META[c][2] == "control")
    ref_st = META[ref_ev][0]
    PANELS = []
    for st in strains_in_order:
        conds = [c for c in ORDER if META[c][0] == st]
        if any(META[c][2] == "control" for c in conds):
            title = f"{st} (wild type)" if st == "N2" else st
            series = [
                (c, style_by_group[META[c][2]][2], style_by_group[META[c][2]][0], style_by_group[META[c][2]][1])
                for c in conds
            ]
        else:
            title = f"{st} (vs {ref_st} EV)"
            series = [(ref_ev, f"{ref_st} EV", "#4c78a8", "o")] + [
                (c, f"{st} {META[c][1]}", style_by_group[META[c][2]][0], style_by_group[META[c][2]][1])
                for c in conds
            ]
        PANELS.append((title, series))
    for ax, (title, series) in zip(axes.flat, PANELS):
        ax.fill_between(xs, gate * xs, ymax, color="#fde0dd", alpha=0.35, zorder=0)
        ax.plot(xs, gate * xs, "--", color="#b2182b", lw=1.3, label=f"Dpy gate (W/L > {gate:.3f})")
        lines = []
        for c, lbl, col, mk in series:
            sub = kept[kept["condition"] == c]
            pct = (sub["width_length_ratio"] > gate).mean() * 100 if len(sub) else 0.0
            ax.scatter(sub["length_um"], sub["width_um"], c=col, marker=mk, s=44, alpha=0.8,
                       edgecolors="white", linewidths=0.4, label=f"{c} {lbl} (n={len(sub)})", zorder=3)
            lines.append(f"{c} {lbl}: {pct:4.1f}% in Dpy gate")
        ax.text(0.03, 0.96, "\n".join(lines), transform=ax.transAxes, va="top", ha="left",
                fontsize=8.5, family="monospace", bbox=dict(facecolor="white", alpha=0.9, edgecolor="#ccc", pad=4))
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlim(40, xmax); ax.set_ylim(4, ymax)
        ax.grid(alpha=0.25, linestyle="--")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", fontsize=8)
    axes[1, 0].set_xlabel("Geodesic length (um)"); axes[1, 1].set_xlabel("Geodesic length (um)")
    axes[0, 0].set_ylabel("Central width (um)"); axes[1, 0].set_ylabel("Central width (um)")
    fig.suptitle("Blinded manual-QC validated 2.5x dpy-5 dataset (Width vs Length)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_p = FIGURES_DIR / "dpy_25x_manual_qc_flow.png"
    fig.savefig(out_p, dpi=220, bbox_inches="tight")
    print("\nwrote", out_p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(IN_CSV)
    if args.analyze:
        run_analyze(df)
        return 0

    ensure_crops(df)
    if args.prepare_only:
        return 0

    items = []
    id_to_meta = {}
    for _, r in df.iterrows():
        oid = make_id(r)
        it = dict(obj_id=oid, filename=r["filename"], condition=r["condition"],
                  object_label=int(r["object_label"]), strain=r["strain"], rnai=r["rnai"],
                  length_um=float(r["length_um"]), width_um=float(r["width_um"]),
                  wl=float(r["width_length_ratio"]),
                  auto_flag="" if pd.isna(r["qc_flag"]) else str(r["qc_flag"]))
        items.append(it)
        id_to_meta[oid] = it

    # Deterministic blinded shuffle so every session resumes in the same order
    rng = random.Random(2026)
    rng.shuffle(items)
    decisions = load_decisions()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _send(self, code, ctype, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            p = urlparse(self.path).path
            if p == "/":
                self._send(200, "text/html; charset=utf-8", HTML_PAGE.encode())
            elif p == "/api/state":
                self._send(200, "application/json", json.dumps({"items": items, "decisions": decisions}).encode())
            elif p.startswith("/crops/"):
                fp = CROPS_DIR / Path(p).name
                if fp.exists():
                    self._send(200, "image/png", fp.read_bytes())
                else:
                    self._send(404, "text/plain", b"not found")
            else:
                self._send(404, "text/plain", b"not found")

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(length) or b"{}")
            p = urlparse(self.path).path
            if p == "/api/decide":
                decisions[data["obj_id"]] = data["decision"]
                save_decisions(decisions, id_to_meta)
                self._send(200, "application/json", b'{"ok":true}')
            elif p == "/api/undo":
                decisions.pop(data["obj_id"], None)
                save_decisions(decisions, id_to_meta)
                self._send(200, "application/json", b'{"ok":true}')
            else:
                self._send(404, "text/plain", b"not found")

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Worm QC Tinder running at http://127.0.0.1:{args.port}  ({len(items)} cards, {len(decisions)} already reviewed)")
    print("Controls: Right/D/Space = Keep | Left/A = Reject | U/Backspace = Undo | Ctrl+C to stop")
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
