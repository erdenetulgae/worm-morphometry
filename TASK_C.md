# TASK C - rewrite stage 2: the analysis

Rewrite `analysis/` into thin, clearly-named drivers over the package, and add the
two package modules they need. Read `REWRITE.md` first.

Do NOT touch `src/worm_morphometry/{config,geometry,qc,measure,summarise,statistics}.py`
- stage 1 is finished and verified. Do not touch `notebooks/` or `config/*.csv`.

## New package modules

### `src/worm_morphometry/arm.py`
The single entry point for the study's analysis. Every analysis script needs the
same thing and currently each of them re-implements it.

```python
def load_dpy_arm(tables_dir=None, *, apply_gate=True) -> pd.DataFrame:
    """The 2.5x body-length arm: per_object.csv filtered to dpy_conditions(),
    restricted to the blinded human keep set, with obj_id / strain / feed attached."""

def obj_id(filename: str, object_label: int) -> str:
    """The blinded-QC join key: '{filename stem}__obj{label:02d}'.

    Currently reconstructed in SIX scripts, in two different spellings. Centralise it.
    """
```

`load_dpy_arm` must:
- read `results/tables/per_object.csv` (the single measurement table) and
  `results/tables/manual_qc_decisions.csv`
- attach `obj_id` via `obj_id()`, then restrict to rows the blinded review kept
- restrict to `dpy_conditions()`
- attach `strain` and `feed` from `config/plates.csv`
- write the arm table to `results/tables/body_length_arm.csv` when asked
  (this REPLACES the stale hand-copied `dpy_25x_revised_per_object.csv`; delete that file)

### `src/worm_morphometry/figures.py`
The figure builders, so the analysis scripts contain analysis and not 200 lines of
matplotlib. One function per shipped figure, returning the paths written, each
taking the data it needs plus an output directory. Move the plotting out of the
analysis scripts essentially verbatim - the figures are already verified as
correct, so this is a move, not a redraw.

## Analysis scripts to produce (thin drivers only)

| new file | from | what it shows |
|---|---|---|
| `body_length_phenotype.py` | `07_` + `08_` | the headline figure, both renderings, plus the KW and per-strain Holm |
| `cho2021_comparison.py` | `09_` | comparison against Cho et al. 2021 |
| `length_width_gating.py` | `05_` | the length/width gating plot |
| `phenotype_heterogeneity.py` | `12_` | the two-component mixture, dBIC, report |
| `heterogeneity_distributions.py` | `17_` | the rug/distribution figure |
| `artefact_audit.py` | `13_` | is the shape effect an artefact? |
| `length_matched_shape.py` | `14_` | shape after length matching |
| `exclusion_bound.py` | `16_` | how much exclusion would overturn it |
| `supplementary_qc_grids.py` | `10_` | per-condition QC grids (needs the raw photographs) |
| `selector_benchmark.py` | `11a`/`11b`/`11c` | geometric rule vs a learned selector (needs torch) |

Delete the old numbered analysis scripts once the new ones reproduce their output.

## ACCEPTANCE TEST - read this carefully

The reference is **the existing output files in this repo**, which were regenerated
in stage 0/1 and are known to match the original project. Copy them somewhere safe
FIRST, then re-run and compare.

| output | criterion |
|---|---|
| `results/tables/heterogeneity_report.txt` | **byte-identical** |
| `results/tables/artefact_audit.txt` | **byte-identical** |
| `results/tables/length_matched_shape.txt` | numbers identical; the header may say `BL/BW` where the old file says `B6/BW` - `BL/BW` is correct, the old file had a typo |
| every `results/figures/*.svg` | **identical text content** (compare text nodes, not bytes: matplotlib writes a date and ids) |
| the printed per-strain p-values from `body_length_phenotype.py` | N2 `p_raw=0.004127 p_holm=0.008254` and Strain A `p_raw=0.0002733 p_holm=0.0008199` must match EXACTLY; Strain B becomes `p_raw=0.4034`, see below |

### Residual difference - expected, measured, and a FIX not a regression

Three outputs differ from the snapshot in the last digit of a Strain B (C16 vs C17)
p-value:

```
artefact_audit.txt         DT width p          0.41   -> 0.40
length_matched_shape.txt   C16 vs C17 length   p=0.0097 -> p=0.0095
body_length_phenotype.py   Strain B            p_raw 0.4069 -> 0.4034
```

Cause, established by direct measurement rather than guessed: `04` accumulated its
geodesic length with a truncated `1.41421356` instead of `sqrt(2)`. Correcting that
moves `length_px` by ~9e-7 px and `width_length_ratio` by ~1.5e-10 - which is enough
to destroy or create an EXACT tie. `scipy.stats.mannwhitneyu` applies its tie
correction only when ties are present, so a single tie shifts the asymptotic p in the
third digit. Measured on the Strain B arm: the old table has 68/68 unique values and
so no tie correction; the new table has 67/68 (one genuine tie) and applies it. U is
508 either way and the exact test agrees (p=0.40934) - so the new value is the correct
one and the old value omitted a correction that should have been applied.

The conclusion is unchanged: Strain B stays non-significant. Do NOT "fix" this by
reintroducing the truncated constant.

Do NOT compare against `~/research/rnai-practical`. This repo is self-contained; a
difference from that older tree may be a fix, not a regression.

A tolerance of 1e-9 relative is expected on anything derived from `length_px`
(the upstream `04` used a truncated `1.41421356` for sqrt(2)). Formatted text
reports must still be byte-identical.

## Definition of done

- every new analysis script runs to completion under
  `/home/edel/research/rnai-practical/.venv/bin/python` with `PYTHONPATH=src`
- the acceptance table above passes
- `grep -rn "/home/edel\|results_twardis\|dpy_25x_revised" analysis/ src/` returns nothing
- no numbered scripts remain in `analysis/`
- every file compiles
