# TASK A: configuration refactor (mechanical)

Scope: this repository only (`worm-morphometry`). Do not read or write anything
outside it. This is a fresh repo assembled from a larger, messier one; it is not
that repo and must not be pointed at it.

## Problem

Every script under `pipeline/` and `analysis/` opens with a hardcoded path to the
original project directory, and several hardcode the same biological fact inline.
Both must go.

## The config files (authoritative)

`config/plates.csv` - the plate map. Columns:
`condition,strain,feed,role,magnification,in_dpy_arm,notes`
`role` is one of `control_EV`, `control_gfp`, `probe_dpy`, `probe_unc`,
`probe_bli`, `unknown`. Some rows have `strain`/`feed` = `unknown` *on purpose* -
those are genuinely unrecorded. Pass them through; never invent a value.

`config/conditions.csv` - `condition,kind,first,last,magnification` (image numbering).
Note `C11` has an EMPTY magnification field. That is correct and deliberate.

`config/calibration.csv` - `magnification,px_per_um,source`.

## Tasks

1. Add `config/paths.py` that exposes:
   - `ROOT` resolved from the module's own location
     (`Path(__file__).resolve().parents[1]`) - never hardcoded.
   - `load_plates()`, `load_conditions()`, `load_calibration()` returning pandas
     DataFrames from the three CSVs above.
   - `dpy_conditions()` - the condition list where `in_dpy_arm == "yes"`.
   - `control_conditions()` - the condition list where `role == "control_EV"`.

2. In every script under `pipeline/` and `analysis/`:
   - remove the hardcoded `ROOT = Path("/home/edel/...")` line and import from
     `config.paths` instead. Keep a `--root` style override only if the script
     already has argparse.
   - replace inline condition/strain/control literals with reads from
     `config/plates.csv`:
     - `03_measure_masks.py` has `EV_CONTROL = {"C1", "C8", "C12", "C16"}`.
       This is WRONG - no condition is named `C1` (they are `C1A`-`C1D`), so it
       silently drops those from the control set and tests them as treatments.
       Delete it and use `control_conditions()`.
     - `12_`, `13_`, `14_`, `17_` each hardcode
       `STRAINS = [("N2", "C8", "C9"), ("Strain A", "C12", "C13"), ("Strain B", "C16", "C17")]`.
       Replace with a single shared helper that derives these pairs from
       `config/plates.csv` (match each `control_EV` plate to the `probe_dpy`
       plate sharing its strain).
     - `08_` and `09_` have a differently shaped `STRAINS` literal - same treatment.
   - BEHAVIOUR MUST NOT CHANGE. This is a pure refactor. Do not alter thresholds,
     statistics, filters, plot styling or output columns.

3. Output paths. This repo names its output directory `results/`, not
   `results_twardis/`. Rewrite as:
   - `results_twardis/<name>.csv` or `.txt` -> `results/tables/<name>...`
   - `results_twardis/<name>.png` or `.svg` -> `results/figures/<name>...`
   Leave `colab_out/` alone - it is an input that ships with this repo.
   If a script reads a file this repo does not contain, leave the path alone and
   add a comment saying it is not shipped.

4. `analysis/selector/` requires PyTorch and is optional. Still fix its paths and
   literals, but do not try to run it.

## Do not

- Do not touch `notebooks/colab_twardis_run.ipynb` (its paths are Google Drive
  paths, correct as written).
- Do not edit any file in `config/` other than adding `paths.py`.
- Do not install anything.
- Do not add a `print` of the whole table on import.

## Definition of done

- `python3 -c "import sys; sys.path.insert(0,'config'); import paths; print(paths.ROOT, paths.dpy_conditions(), paths.control_conditions())"`
  runs without error and prints the correct repo root, the 6 dpy conditions, and
  the EV conditions.
- `grep -rn "/home/edel" pipeline/ analysis/ config/` returns nothing.
- `grep -rn "results_twardis" pipeline/ analysis/` returns nothing (or only
  commented lines explaining a genuinely absent input).
- Every script still compiles: `python3 -m py_compile <file>`.
