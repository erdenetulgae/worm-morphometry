"""Raw media ingestion: rename + manifest, physical calibration, and Colab packaging."""
from __future__ import annotations

import csv
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from PIL import Image

from .config import CALIBRATION_CSV, CONDITIONS_CSV, ROOT

IMAGE_EXT: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".gif"})
VIDEO_EXT: frozenset[str] = frozenset({".mp4", ".mov", ".avi", ".m4v", ".mkv"})
HEIC_EXT: frozenset[str] = frozenset({".heic", ".heif"})
NUM_RE = re.compile(r"(\d{3,})")

MANIFEST_BASE_COLUMNS: list[str] = [
    "filename",
    "condition",
    "kind",
    "frame",
    "original_number",
    "original_filename",
    "magnification",
    "source_path",
]

CALIBRATION_COLUMNS: list[str] = [
    "px_per_um",
    "um_per_px",
    "calibration_status",
    "frame_width_px",
    "frame_height_px",
    "field_width_um",
    "field_height_um",
]


def _load_condition_ranges(path: Path) -> dict[int, dict[str, object]]:
    """Map camera file number -> {condition, kind, frame, magnification}."""
    table: dict[int, dict[str, object]] = {}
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
                    raise SystemExit(
                        f"{path}: number {num} assigned twice ({cond} and {table[num]['condition']})"
                    )
                table[num] = {
                    "condition": cond,
                    "kind": kind,
                    "frame": idx,
                    "magnification": mag,
                }
    return table


def _portable_source(p: Path) -> str:
    """Path to raw media, relative to the repository root when it lives there."""
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p.resolve())


def rename_and_manifest(
    src_dir: Path | str,
    out_dir: Path | str,
    *,
    conditions_csv: Path | str = CONDITIONS_CSV,
    move: bool = False,
    recursive: bool = False,
) -> Path:
    """Rename raw camera files to condition/frame names and write manifest.csv.

    Nothing in ``src_dir`` is modified unless ``move=True``.
    Returns the path to the written ``manifest.csv``.
    """
    src_path = Path(src_dir)
    out_path = Path(out_dir)
    table = _load_condition_ranges(Path(conditions_csv))
    out_path.mkdir(parents=True, exist_ok=True)

    pattern = "**/*" if recursive else "*"
    found: list[tuple[int, Path]] = []
    heic: list[Path] = []
    unknown_ext: list[Path] = []

    for p in sorted(src_path.glob(pattern)):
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
            print(
                f"WARN duplicate camera number {num}: {seen[num].name} and {p.name}",
                file=sys.stderr,
            )
        seen[num] = p

    rows: list[dict[str, object]] = []
    unassigned: list[tuple[int, Path]] = []
    mismatched: list[tuple[int, Path, dict[str, object]]] = []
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
        new_name = f"{meta['condition']}_{tag}{int(meta['frame']):02d}_{p.stem}{ext}"
        dest = out_path / new_name
        if dest.exists():
            print(f"WARN {dest.name} already exists, not overwriting", file=sys.stderr)
        else:
            (shutil.move if move else shutil.copy2)(str(p), str(dest))
        rows.append(
            {
                "filename": new_name,
                "condition": meta["condition"],
                "kind": meta["kind"],
                "frame": meta["frame"],
                "original_number": num,
                "original_filename": p.name,
                "magnification": meta["magnification"] or "",
                # Store the path relative to the repository when the media live inside it.
                # As given on the command line it would be "raw/X" or "../raw/X" or an absolute
                # path depending on where rename was invoked, so the same command run from two
                # directories produced two different manifests and neither was reproducible.
                "source_path": _portable_source(p),
            }
        )

    rows.sort(key=lambda r: (str(r["condition"]), int(r["frame"])))
    man = out_path / "manifest.csv"
    with man.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_BASE_COLUMNS)
        w.writeheader()
        w.writerows(rows)

    missing = sorted(set(table) - {n for n, _ in found})
    report = [
        f"renamed: {len(rows)}  ->  {out_path}",
        f"manifest: {man}",
    ]
    if missing:
        report.append(f"EXPECTED BUT NOT FOUND ({len(missing)}): {missing}")
    if unassigned:
        report.append(
            f"FOUND BUT NOT IN TABLE ({len(unassigned)}): "
            + ", ".join(p.name for _, p in unassigned)
        )
    if mismatched:
        for _num, p, meta in mismatched:
            report.append(
                f"KIND MISMATCH: {p.name} is not a {meta['kind']} (table says {meta['condition']})"
            )
    if heic:
        report.append(
            f"HEIC FILES ({len(heic)}) - convert before use: "
            + ", ".join(p.name for p in heic[:10])
        )
    if unknown_ext:
        report.append(
            f"SKIPPED ({len(unknown_ext)}): "
            + ", ".join(p.name for p in unknown_ext[:10])
        )
    no_mag = sorted({str(r["condition"]) for r in rows if not r["magnification"]})
    if no_mag:
        report.append(f"NO MAGNIFICATION IN TABLE: {no_mag}  <- resolve before calibration")

    text = "\n".join(report)
    print(text)
    (out_path / "rename_report.txt").write_text(text + "\n")
    return man


def _load_calibration_entries(path: Path) -> dict[str, tuple[float, str]]:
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


def _frame_size(p: Path) -> tuple[int, int] | None:
    if p.suffix.lower() in VIDEO_EXT:
        try:
            out = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height",
                    "-of",
                    "csv=p=0",
                    str(p),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            ).stdout.strip()
            w, h = out.split(",")[:2]
            return int(w), int(h)
        except Exception:
            return None
    try:
        with Image.open(p) as im:
            return im.size
    except Exception:
        return None


def calibrate_manifest(
    manifest_csv: Path | str,
    calibration_csv: Path | str = CALIBRATION_CSV,
) -> Path:
    """Attach physical px/um calibration and frame dimensions to manifest.csv in place.

    Adds ``px_per_um``, ``um_per_px``, ``calibration_status``, ``frame_width_px``,
    ``frame_height_px``, ``field_width_um``, ``field_height_um`` in that exact order.
    Returns the path to the updated ``manifest.csv``.
    """
    man = Path(manifest_csv)
    if not man.exists():
        raise SystemExit(
            f"manifest not found: {man} - run 'python -m worm_morphometry rename' first"
        )

    cal = _load_calibration_entries(Path(calibration_csv))
    with man.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit("manifest is empty")

    media_dir = man.parent
    base_fields = [c for c in rows[0].keys() if c not in CALIBRATION_COLUMNS]
    fields = base_fields + CALIBRATION_COLUMNS

    stats: dict[str, int] = {}
    for r in rows:
        mag = (r.get("magnification") or "").strip()
        entry = cal.get(mag)
        size = _frame_size(media_dir / r["filename"])
        if size:
            r["frame_width_px"], r["frame_height_px"] = size
        else:
            r.setdefault("frame_width_px", "")
            r.setdefault("frame_height_px", "")

        if not mag or not entry:
            r["px_per_um"] = ""
            r["um_per_px"] = ""
            r["field_width_um"] = ""
            r["field_height_um"] = ""
            r["calibration_status"] = "none"
        else:
            px, status = entry
            r["px_per_um"] = f"{px:.4f}"
            r["um_per_px"] = f"{1 / px:.4f}"
            r["calibration_status"] = status
            if size:
                r["field_width_um"] = f"{size[0] / px:.1f}"
                r["field_height_um"] = f"{size[1] / px:.1f}"
            else:
                r["field_width_um"] = ""
                r["field_height_um"] = ""
        key = f"{mag or '(none)'}:{r['calibration_status']}"
        stats[key] = stats.get(key, 0) + 1

    with man.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"calibrated {len(rows)} rows in {man}")
    for k in sorted(stats):
        print(f"   {k:>22}  {stats[k]} rows")
    return man


def package_for_colab(
    renamed_dir: Path | str,
    out_zip: Path | str = Path("rnai_photos_for_colab.zip"),
) -> Path:
    """Zip renamed images (excluding videos) and manifest.csv for the Colab stage.

    Returns the path to the written zip archive.
    """
    renamed_path = Path(renamed_dir)
    out_path = Path(out_zip)
    man = renamed_path / "manifest.csv"
    if not man.exists():
        raise SystemExit(
            f"no manifest.csv in {renamed_path} - run 'python -m worm_morphometry rename' first"
        )

    with man.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["kind"] == "image"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(man, "manifest.csv")
        for r in rows:
            p = renamed_path / r["filename"]
            if not p.exists():
                print(f"MISSING: {p}")
                continue
            z.write(p, f"photos/{r['filename']}")
            total += p.stat().st_size

    print(
        f"wrote {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB compressed, "
        f"{len(rows)} images, {total / 1e6:.1f} MB raw)"
    )
    print(
        "Upload this zip to Drive, unzip it into MyDrive/worm-morphometry/, "
        "then run the Colab notebook."
    )
    return out_path


__all__ = [
    "CALIBRATION_COLUMNS",
    "HEIC_EXT",
    "IMAGE_EXT",
    "MANIFEST_BASE_COLUMNS",
    "VIDEO_EXT",
    "calibrate_manifest",
    "package_for_colab",
    "rename_and_manifest",
]
