# TASK B - rewrite stage 1: the core measurement path

Implement the package described in `REWRITE.md`. This stage covers ONLY:

    src/worm_morphometry/config.py
    src/worm_morphometry/geometry.py
    src/worm_morphometry/qc.py
    src/worm_morphometry/measure.py
    src/worm_morphometry/summarise.py
    src/worm_morphometry/statistics.py
    src/worm_morphometry/__main__.py

Do NOT touch `analysis/`, `pipeline/`, `notebooks/` or `config/*.csv` in this stage.
Do not edit `REWRITE.md`.

## What to rewrite from

The current `pipeline/` scripts are the OLD repo's scripts. Treat them as
REFERENCE MATERIAL to port from, not as files to move. Read them, understand them,
then write clean modules. Nothing numbered survives.

- `config.py`: port `config/paths.py`. Also add `load_manifest()`. Keep the
  docstrings honest and short. No `dpy_25x_meta` / `dpy_25x_pairs` - they are
  unused dead code and must NOT come across.
- `geometry.py`: port the geometry out of `pipeline/03_measure_masks.py` and
  `pipeline/04_dpy_25x_revised.py`. Both files compute a midbody width and they
  DISAGREE. `04` is correct: median diameter across the central 40% (0.30-0.70)
  of the ordered geodesic centreline, so it never lands on a curled tip. Only
  that definition ships. Pure functions: no file I/O, no config import.
- `qc.py`: port the plausibility guard, the branched-clump and ring/self-loop
  flags, and the geometric gate out of `03` / `04` / `06`.
- `measure.py`: port the measurement loop out of `03`, using `geometry` and `qc`.
  Output columns MUST stay exactly: filename, condition, frame, magnification,
  object_label, area_px, length_px, width_px, width_mean_px, length_um, width_um,
  width_length_ratio, major_axis_px, minor_axis_px, curl, solidity, qc_flag.
- `summarise.py`: the per-condition summary table and the control comparisons out
  of `03`. Keep the same-magnification EV pooling and the plausibility guard
  reporting. Keep the text report's wording, because it is compared byte-for-byte.
- `statistics.py`: the stats helpers used across the old scripts, with explicit
  seeds. No module-level RNG.
- `__main__.py`: the CLI listed in REWRITE.md.

## Behaviour must be IDENTICAL

This is a rewrite, not a reimplementation. Every number, column name, sort order,
float formatting and report line must match what `pipeline/03_measure_masks.py`
produces today. The acceptance test is in REWRITE.md, and it is run as:

    /home/edel/research/rnai-practical/.venv/bin/python -m worm_morphometry measure \
        --masks colab_out/twardis/masks \
        --objects colab_out/twardis/objects_downscaled.csv \
        --manifest config/manifest.csv \
        --calibration config/calibration.csv

with `PYTHONPATH=src`, writing to `results/tables/` and `results/figures/`.
Then `results/tables/per_object.csv`, `per_condition.csv` and `stats.txt` must be
BYTE-IDENTICAL to the copies currently in `results/tables/`.

Make the package importable from a checkout without installing:
`sys.path` should not need patching by the caller, but `python -m` with
`PYTHONPATH=src` must work. Also make `pip install -e .` work via the
already-present `pyproject.toml`.

## Definition of done

- `PYTHONPATH=src python -m worm_morphometry --help` lists every command.
- The measure command above runs and its three outputs are byte-identical to the
  existing `results/tables/{per_object,per_condition}.csv` and `stats.txt`.
- `grep -rn "/home/edel\|results_twardis" src/` returns nothing.
- `python -m py_compile` passes on every file.
