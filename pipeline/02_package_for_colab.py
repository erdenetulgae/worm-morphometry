#!/usr/bin/env python3
"""02_package_for_colab.py

Zip the renamed IMAGES (not videos - twitching is scored by eye, locally) plus
the manifest into one archive to drag into Google Drive.

Run:
    /usr/bin/python3 02_package_for_colab.py --renamed <renamed folder> [--out rnai_photos_for_colab.zip]
"""

from __future__ import annotations

import argparse
import csv
import zipfile
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--renamed", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("rnai_photos_for_colab.zip"))
    args = ap.parse_args()

    man = args.renamed / "manifest.csv"
    if not man.exists():
        raise SystemExit(f"no manifest.csv in {args.renamed} - run 01 first")

    with man.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["kind"] == "image"]

    total = 0
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(man, "manifest.csv")
        for r in rows:
            p = args.renamed / r["filename"]
            if not p.exists():
                print(f"MISSING: {p}")
                continue
            z.write(p, f"photos/{r['filename']}")
            total += p.stat().st_size

    print(f"wrote {args.out}  ({args.out.stat().st_size/1e6:.1f} MB compressed, {len(rows)} images, {total/1e6:.1f} MB raw)")
    print("Upload this zip to Drive, unzip it into MyDrive/rnai-practical/, then run the Colab notebook.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
