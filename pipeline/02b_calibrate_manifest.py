#!/usr/bin/env python3
"""02b_calibrate_manifest.py

Add the physical calibration to the renamed manifest, so every row carries
px/um and the field size it implies. Runs between 01 and 02.

Sources
    config/calibration.csv        magnification,px_per_um  (see README)
    renamed/manifest.csv          written by 01

Columns added to manifest.csv (the file is rewritten in place; 01 regenerates it):
    px_per_um, um_per_px, calibration_status,
    frame_width_px, frame_height_px, field_width_um, field_height_um

calibration_status is 'measured' when the row comes from a real micrograph of a
stage micrometer, 'derived' when it is an assumption (e.g. linear zoom scaling),
and 'none' when the condition has no magnification in conditions.csv.

Run:
    /usr/bin/python3 02b_calibrate_manifest.py --renamed ../renamed
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.paths import CALIBRATION_CSV


def load_calibration(path: Path) -> dict[str, tuple[float, str]]:
    out: dict[str, tuple[float, str]] = {}
    if not path.exists():
        return out
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            mag = (r.get("magnification") or "").strip()
            px = (r.get("px_per_um") or "").strip()
            if not mag or not px:
                continue
            src = (r.get("source") or "").strip()
            status = "measured" if src.lower().startswith("measured") else "derived"
            out[mag] = (float(px), status)
    return out


def frame_size(p: Path) -> tuple[int, int] | None:
    if p.suffix.lower() == ".avi":
        try:
            out = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=width,height", "-of", "csv=p=0", str(p)],
                capture_output=True, text=True, timeout=30).stdout.strip()
            w, h = out.split(",")[:2]
            return int(w), int(h)
        except Exception:
            return None
    try:
        with Image.open(p) as im:
            return im.size
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--renamed", required=True, type=Path)
    ap.add_argument("--calibration", type=Path, default=CALIBRATION_CSV)
    args = ap.parse_args()

    man = args.renamed / "manifest.csv"
    if not man.exists():
        raise SystemExit(f"no manifest.csv in {args.renamed} - run 01 first")

    cal = load_calibration(args.calibration)
    with man.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit("manifest is empty")

    fields = list(rows[0].keys()) + ["px_per_um", "um_per_px", "calibration_status",
                                     "frame_width_px", "frame_height_px",
                                     "field_width_um", "field_height_um"]
    stats: dict[str, int] = {}
    for r in rows:
        mag = (r.get("magnification") or "").strip()
        entry = cal.get(mag)
        size = frame_size(args.renamed / r["filename"])
        if size:
            r["frame_width_px"], r["frame_height_px"] = size
        if not mag:
            r["px_per_um"] = r["um_per_px"] = r["field_width_um"] = r["field_height_um"] = ""
            r["calibration_status"] = "none"
        elif not entry:
            r["px_per_um"] = r["um_per_px"] = r["field_width_um"] = r["field_height_um"] = ""
            r["calibration_status"] = "none"
        else:
            px, status = entry
            r["px_per_um"] = f"{px:.4f}"
            r["um_per_px"] = f"{1/px:.4f}"
            r["calibration_status"] = status
            if size:
                r["field_width_um"] = f"{size[0] / px:.1f}"
                r["field_height_um"] = f"{size[1] / px:.1f}"
            else:
                r["field_width_um"] = r["field_height_um"] = ""
        stats[f"{mag or '(none)'}:{r['calibration_status']}"] = \
            stats.get(f"{mag or '(none)'}:{r['calibration_status']}", 0) + 1

    with man.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"calibrated {len(rows)} rows in {man}")
    for k in sorted(stats):
        print(f"   {k:>22}  {stats[k]} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
