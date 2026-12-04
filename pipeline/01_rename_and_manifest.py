#!/usr/bin/env python3
"""01_rename_and_manifest.py

Rename raw camera files to condition/frame names and build a manifest.

Raw files are expected to be named like IMG_2020.jpg (any prefix, first run of
3+ digits in the stem is taken as the camera number). conditions.csv maps each
number to a condition, a kind (image|video) and a magnification.

Output names:
    image -> C13_f01_IMG2020.jpg     (condition _ frame-index _ original stem)
    video -> C10_v01_2085.mp4

The frame index is the position within that condition's set, ascending by
camera number. The original stem is kept so any file can be traced back.

Nothing in --src is modified unless --move is passed.

Run:
    /usr/bin/python3 01_rename_and_manifest.py --src <raw> --out <renamed>
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.paths import CONDITIONS_CSV

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".gif"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".m4v", ".mkv"}
HEIC_EXT = {".heic", ".heif"}
NUM_RE = re.compile(r"(\d{3,})")


def load_conditions(path: Path) -> dict[int, dict]:
    """number -> {condition, kind, frame, magnification}"""
    table: dict[int, dict] = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            cond = row["condition"].strip()
            if not cond:
                continue
            kind = row["kind"].strip().lower()
            first, last = int(row["first"]), int(row["last"])
            mag = row["magnification"].strip() or None
            idx = 0
            for num in range(first, last + 1):
                idx += 1
                if num in table:
                    raise SystemExit(f"{path}: number {num} assigned twice ({cond} and {table[num]['condition']})")
                table[num] = {
                    "condition": cond,
                    "kind": kind,
                    "frame": idx,
                    "magnification": mag,
                }
    return table


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path, help="folder with raw IMG_*.jpg / *.mp4 files")
    ap.add_argument("--out", required=True, type=Path, help="folder to write renamed files into")
    ap.add_argument("--conditions", type=Path, default=CONDITIONS_CSV)
    ap.add_argument("--move", action="store_true", help="move instead of copy")
    ap.add_argument("--recursive", action="store_true")
    args = ap.parse_args()

    table = load_conditions(args.conditions)
    args.out.mkdir(parents=True, exist_ok=True)

    pattern = "**/*" if args.recursive else "*"
    found: list[tuple[int, Path]] = []
    heic: list[Path] = []
    unknown_ext: list[Path] = []

    for p in sorted(args.src.glob(pattern)):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext in HEIC_EXT:
            heic.append(p)
            continue
        if ext not in IMAGE_EXT | VIDEO_EXT:
            unknown_ext.append(p)
            continue
        m = NUM_RE.search(p.stem)
        if not m:
            unknown_ext.append(p)
            continue
        found.append((int(m.group(1)), p))

    seen: dict[int, Path] = {}
    for num, p in found:
        if num in seen:
            print(f"WARN duplicate camera number {num}: {seen[num].name} and {p.name}", file=sys.stderr)
        seen[num] = p

    rows, unassigned, mismatched = [], [], []
    for num, p in sorted(found):
        meta = table.get(num)
        if meta is None:
            unassigned.append((num, p))
            continue
        ext = p.suffix.lower()
        file_kind = "image" if ext in IMAGE_EXT else "video"
        if file_kind != meta["kind"]:
            mismatched.append((num, p, meta))
        tag = "f" if meta["kind"] == "image" else "v"
        new_name = f"{meta['condition']}_{tag}{meta['frame']:02d}_{p.stem}{p.suffix.lower()}"
        dest = args.out / new_name
        if dest.exists():
            print(f"WARN {dest.name} already exists, not overwriting", file=sys.stderr)
        else:
            (shutil.move if args.move else shutil.copy2)(str(p), str(dest))
        rows.append(
            {
                "filename": new_name,
                "condition": meta["condition"],
                "kind": meta["kind"],
                "frame": meta["frame"],
                "original_number": num,
                "original_filename": p.name,
                "magnification": meta["magnification"] or "",
                "source_path": str(p),
            }
        )

    rows.sort(key=lambda r: (r["condition"], r["frame"]))
    man = args.out / "manifest.csv"
    with man.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["filename"])
        w.writeheader()
        w.writerows(rows)

    missing = sorted(set(table) - {n for n, _ in found})
    report = []
    report.append(f"renamed: {len(rows)}  ->  {args.out}")
    report.append(f"manifest: {man}")
    if missing:
        report.append(f"EXPECTED BUT NOT FOUND ({len(missing)}): {missing}")
    if unassigned:
        report.append(f"FOUND BUT NOT IN TABLE ({len(unassigned)}): " + ", ".join(f"{p.name}" for _, p in unassigned))
    if mismatched:
        for num, p, meta in mismatched:
            report.append(f"KIND MISMATCH: {p.name} is not a {meta['kind']} (table says {meta['condition']})")
    if heic:
        report.append(f"HEIC FILES ({len(heic)}) - convert before use: " + ", ".join(p.name for p in heic[:10]))
    if unknown_ext:
        report.append(f"SKIPPED ({len(unknown_ext)}): " + ", ".join(p.name for p in unknown_ext[:10]))
    no_mag = sorted({r["condition"] for r in rows if not r["magnification"]})
    if no_mag:
        report.append(f"NO MAGNIFICATION IN TABLE: {no_mag}  <- resolve before calibration")

    text = "\n".join(report)
    print(text)
    (args.out / "rename_report.txt").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
