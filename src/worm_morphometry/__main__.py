"""Command-line interface for worm-morphometry."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .config import CONDITIONS_CSV, RESULTS_DIR
from .measure import measure_masks, write_measurements, write_overview_figure
from .summarise import format_stats_report


def _cmd_rename(args: argparse.Namespace) -> int:
    try:
        from .ingest import rename_and_manifest
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "rename command requires worm_morphometry.ingest (not implemented in this stage)"
        ) from exc
    rename_and_manifest(args.src, args.out)
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    try:
        from .ingest import calibrate_manifest
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "calibrate command requires worm_morphometry.ingest (not implemented in this stage)"
        ) from exc
    calibrate_manifest(args.manifest, args.calibration)
    return 0


def _cmd_package(args: argparse.Namespace) -> int:
    try:
        from .ingest import package_for_colab
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "package command requires worm_morphometry.ingest (not implemented in this stage)"
        ) from exc
    package_for_colab(args.renamed, args.out)
    return 0


def _cmd_measure(args: argparse.Namespace) -> int:
    tables_dir = args.out / "tables"
    figures_dir = args.out / "figures"
    per_object = measure_masks(
        args.masks,
        args.objects,
        args.manifest,
        calibration_csv=args.calibration,
        min_area=args.min_area,
    )
    write_measurements(per_object, tables_dir)
    report = format_stats_report(per_object)
    print(report, end="")
    write_overview_figure(per_object, figures_dir)
    print(
        f"\nwrote {tables_dir}/per_object.csv, per_condition.csv, stats.txt "
        f"and {figures_dir}/dpy_figure.png"
    )
    return 0


def _cmd_review(args: argparse.Namespace) -> int:
    try:
        from .review import run_review
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "review command requires worm_morphometry.review (not implemented in this stage)"
        ) from exc
    run_review(args.clicks, port=args.port, prepare_only=args.prepare_only, analyze=args.analyze)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m worm_morphometry",
        description="Brightfield segmentation and body morphometry for C. elegans RNAi screens.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_rename = sub.add_parser("rename", help="Rename raw camera files and write manifest.csv")
    p_rename.add_argument("--src", required=True, type=Path, help="Folder of raw camera files")
    p_rename.add_argument("--out", required=True, type=Path, help="Folder for renamed files")
    p_rename.add_argument("--conditions", type=Path, default=CONDITIONS_CSV)
    p_rename.add_argument("--move", action="store_true", help="Move files instead of copying")
    p_rename.add_argument("--recursive", action="store_true", help="Search --src recursively")
    p_rename.set_defaults(func=_cmd_rename)

    p_cal = sub.add_parser("calibrate", help="Attach physical px/um calibration to manifest.csv")
    p_cal.add_argument("--manifest", required=True, type=Path, help="Path to manifest.csv")
    p_cal.add_argument("--calibration", required=True, type=Path, help="Path to calibration.csv")
    p_cal.set_defaults(func=_cmd_calibrate)

    p_pkg = sub.add_parser("package", help="Bundle renamed images and manifest for Colab")
    p_pkg.add_argument("--renamed", required=True, type=Path, help="Folder with renamed files and manifest.csv")
    p_pkg.add_argument("--out", required=True, type=Path, help="Output zip archive path")
    p_pkg.set_defaults(func=_cmd_package)

    p_meas = sub.add_parser("measure", help="Measure segmented masks into per-object and per-condition tables")
    p_meas.add_argument("--masks", required=True, type=Path, help="Folder of *_mask.png from Colab")
    p_meas.add_argument("--objects", required=True, type=Path, help="objects_downscaled.csv from Colab")
    p_meas.add_argument("--manifest", required=True, type=Path, help="manifest.csv")
    p_meas.add_argument("--calibration", type=Path, default=None, help="Optional calibration.csv")
    p_meas.add_argument(
        "--out",
        type=Path,
        default=RESULTS_DIR,
        help="Results root; tables/ and figures/ are created inside it",
    )
    p_meas.add_argument(
        "--min-area",
        type=int,
        default=200,
        help="Drop objects smaller than this area (downscaled px)",
    )
    p_meas.set_defaults(func=_cmd_measure)

    p_rev = sub.add_parser("review", help="Launch the blinded accept/reject QC review server")
    p_rev.add_argument("--clicks", required=True, type=Path, help="Directory for review decisions/crops")
    p_rev.add_argument("--port", type=int, default=8765, help="Local HTTP server port")
    p_rev.add_argument("--prepare-only", action="store_true", help="Render crops and exit")
    p_rev.add_argument("--analyze", action="store_true", help="Summarise existing manual QC decisions")
    p_rev.set_defaults(func=_cmd_review)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
