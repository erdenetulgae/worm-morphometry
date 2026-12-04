# REWRITE.md - target design

The current `pipeline/` + `analysis/` are the OLD repo's scripts with paths swapped
and folders added. This is a rewrite from scratch.

## Principles

1. **Named for what they do, not when they were written.** No numbers. No
   `_revised`, `_final`, `v2`, `...`. A reader must know what a file does from
   its name alone.
2. **One job per module.** Pure geometry does not live next to plotting.
3. **Deterministic.** Fixed seeds; no timestamps, wall-clock dates or
   auto-generated ids in committed outputs.
4. **Importable, not script-shaped.** Logic lives in a package; scripts are thin
   entry points. Nothing reaches into another script's globals.
5. **No dead code shipped.** `dpy_25x_meta`/`dpy_25x_pairs` are currently unused;
   they do not come across.
6. **The old repo is reference material, not a template.**

## Target layout

```
worm-morphometry/
├── README.md
├── RECONCILIATION.md
├── requirements.txt
├── pyproject.toml                 # the package is installable: pip install -e .
├── config/
│   ├── plates.csv                 # the plate map (biology)
│   ├── conditions.csv             # condition -> image-number ranges
│   ├── calibration.csv            # magnification -> px_per_um
│   └── manifest.csv               # the renamed files (generated, shipped)
├── src/worm_morphometry/
│   ├── __init__.py
│   ├── config.py                  # repo paths + typed config loading
│   ├── ingest.py                  # raw -> renamed/ + manifest; calibrate; zip for Colab
│   ├── geometry.py                # PURE: skeleton, centreline, widths, curl
│   ├── qc.py                      # PURE: plausibility guard, clump/ring flags, gate
│   ├── measure.py                 # masks + objects + manifest -> per-object table
│   ├── summarise.py               # per-condition summary, KW, EV Mann-Whitney
│   ├── arm.py                     # load_dpy_arm(): the study's one analysis entry point
│   ├── statistics.py              # KW, Mann-Whitney, Holm, bootstrap, BIC mixture
│   ├── figures.py                 # all figure builders
│   ├── review.py                  # blinded QC review server
│   └── __main__.py                # CLI: python -m worm_morphometry <command>
├── notebooks/
│   └── colab_segmentation.ipynb   # the Colab GPU stage
├── analysis/                      # the study's own results, named by what they show
│   ├── body_length_phenotype.py
│   ├── cho2021_comparison.py
│   ├── length_width_gating.py
│   (the arm subset is written to results/tables/body_length_arm.csv, replacing the
│    stale hand-copied dpy_25x_revised_per_object.csv)
│   ├── phenotype_heterogeneity.py
│   ├── heterogeneity_distributions.py
│   ├── artefact_audit.py
│   ├── length_matched_shape.py
│   ├── exclusion_bound.py
│   ├── selector_benchmark.py
│   └── supplementary_qc_grids.py
├── docs/
│   ├── COLAB_HANDOFF.md
│   └── METHODS.md
├── examples/
└── results/{tables,figures}
```

## Module API (exact - do not invent beyond this)

### `config.py`
```python
ROOT: Path                      # from __file__, never hardcoded
CONFIG_DIR, COLAB_OUT_DIR, RESULTS_DIR, TABLES_DIR, FIGURES_DIR: Path
load_plates() -> DataFrame      # config/plates.csv
load_conditions() -> DataFrame  # config/conditions.csv
load_calibration() -> DataFrame
load_manifest() -> DataFrame    # config/manifest.csv
px_per_um(magnification) -> float
dpy_conditions() -> list[str]           # in_dpy_arm == "yes", file order
control_conditions() -> list[str]       # role == "control_EV"
dpy_strain_pairs() -> list[tuple[str,str,str]]   # (label, ev_cond, dpy_cond), dpy arm only
strain_label(strain: str) -> str
```

### `geometry.py` (pure, no I/O, no config)
```python
skeleton_length(mask) -> float          # diagonal step = sqrt(2)
ordered_centreline(mask) -> ndarray     # (N,2) from one skeleton endpoint to the other
midbody_width(mask) -> float            # median diameter over the central 40% of the centreline
width_profile(mask) -> ndarray          # diameter at every centreline point
curl(mask) -> float                     # geodesic length / endpoint distance
```
`midbody_width` is the ONLY midbody definition in the codebase. The old repo had
two competing ones (`03` vs `04`); that is the bug the merge is meant to kill.

### `qc.py` (pure)
```python
apply_plausibility_guard(df, factor=3.0) -> (df, int)   # drop length > factor x that image's median
flag_clumps_and_rings(df) -> df                          # qc_flag column
geometric_gate(df) -> df                                 # the deterministic keep/drop rule
```

### `measure.py`
```python
measure_masks(masks_dir, objects_csv, manifest_csv, calibration_csv=None) -> DataFrame
# columns exactly as today: filename, condition, frame, magnification, object_label,
# area_px, length_px, width_px, width_mean_px, length_um, width_um,
# width_length_ratio, major_axis_px, minor_axis_px, curl, solidity, qc_flag
summarise_conditions(df, metric) -> DataFrame   # per-condition table
write_measurements(df, tables_dir) -> None
```

### `statistics.py`
```python
kruskal(groups) -> (H, p)
mannwhitney(a, b) -> (U, p)
holm(pvalues) -> ndarray
bootstrap_ci(values, stat, n=5000, seed=...) -> (lo, hi)
bic_mixture(values, k) -> float
```
All randomised functions take an explicit seed. No module-level RNG.

### `figures.py`
One function per shipped figure, each returning the output paths:
```python
figure_body_length_gallery(...)      # was 07_make_final_dpy_figure
figure_body_length_clean(...)        # was 08_make_clean_dpy_figure
figure_cho2021_comparison(...)       # was 09_make_cho2021_figure
figure_length_width_gating(...)      # was 05_dpy_flow_gating
figure_heterogeneity(...)            # was 12_phenotype_heterogeneity
figure_heterogeneity_rug(...)        # was 17_heterogeneity_rug
```

### `ingest.py`
```python
rename_and_manifest(src_dir, out_dir) -> Path
calibrate_manifest(manifest_csv, calibration_csv) -> Path
package_for_colab(renamed_dir, out_zip) -> Path
```

### `review.py`
The blinded accept/reject server. Same behaviour; no numbered script.

### CLI (`python -m worm_morphometry`)
```
rename --src DIR --out DIR
calibrate --manifest CSV --calibration CSV
package --renamed DIR --out ZIP
measure --masks DIR --objects CSV --manifest CSV [--calibration CSV] [--out DIR]
review --clicks DIR
```

## Acceptance test (non-negotiable)

The reference is **`dpy_25x_revised_per_object.csv`** - the output of `04`, which is
the CORRECTED method this rewrite adopts. It is NOT `per_object.csv`, which was
produced by `03`'s superseded method (width sampled at a single centroid-nearest
skeleton pixel, length taken as the total skeleton length). Requiring a match to
`per_object.csv` demands reproducing the bug the rewrite exists to remove.

| what | criterion |
|---|---|
| `width_px`, `width_um`, `area_px` | **exact** equality with `04`'s output |
| `length_px`, `length_um`, `width_length_ratio` | equal to `04` within 1e-6 relative (`04` used a truncated sqrt(2) literal, so ~1e-9 drift is expected and is the only allowed difference) |
| row set | a superset of `04`'s 2.5x arm: this rewrite measures every condition |
| `qc_flag` | non-empty for branched clusters, rings and long outliers |
| the published 2.5x statistics | the KW and per-strain Holm p-values in `dpy_25x_stats.txt` reproduce (this is checked in stage 2, once the analysis reads the single table) |

Verified 2026-12-04: 297/297 rows exact on width/area; max relative length
difference 1.277e-09.

Run with the project venv: `/home/edel/research/rnai-practical/.venv/bin/python`.

## Old -> new mapping (for anyone translating a note that cites a script number)

| old | new |
|---|---|
| 01_rename_and_manifest | `ingest.rename_and_manifest` / `rename` |
| 02b_calibrate_manifest | `ingest.calibrate_manifest` / `calibrate` |
| 02_package_for_colab | `ingest.package_for_colab` / `package` |
| 03_measure_masks + 04_dpy_25x_revised | `measure.py` (one width definition) |
| 06_worm_tinder_qc | `review.py` / `review` |
| 05_dpy_flow_gating | `analysis/length_width_gating.py` |
| 07_make_final_dpy_figure | `analysis/body_length_phenotype.py` (gallery) |
| 08_make_clean_dpy_figure | `analysis/body_length_phenotype.py` (clean) |
| 09_make_cho2021_figure | `analysis/cho2021_comparison.py` |
| 10_make_supp_worm_grids | `analysis/supplementary_qc_grids.py` |
| 11a/b/c | `analysis/selector_benchmark.py` |
| 12_phenotype_heterogeneity | `analysis/phenotype_heterogeneity.py` |
| 13_artefact_audit | `analysis/artefact_audit.py` |
| 14_length_matched_shape | `analysis/length_matched_shape.py` |
| 16_exclusion_bound | `analysis/exclusion_bound.py` |
| 17_heterogeneity_rug | `analysis/heterogeneity_distributions.py` |
| 18-29 (head landmark) | not shipped - parked, documented in RECONCILIATION.md |
