# The Colab segmentation stage

This stage is off-machine, so its contract is invisible from the repository root. It is
written down here because two parts of it fail *silently* when configured incorrectly.

## Input

`ingest.package_for_colab` produces `photos_for_colab.zip`:

```
photos/            55 JPEGs, named <condition>_f<frame>_<original stem>.jpg
manifest.csv       the condition / frame / magnification table for those files
```

56 entries in total. Upload it to `MyDrive/worm-morphometry/` and open
`notebooks/colab_twardis_run.ipynb`. The notebook unpacks it into `photos/` and
`manifest.csv` and, if more than one pack is present, deliberately picks the one with
the most `photos/` entries so a leftover test pack cannot displace the real one.

## What the notebook does

- **Resizes every image to 1.0 px/µm** using `manifest.csv`, so all measurement happens
  in micrometres regardless of the magnification the plate was imaged at.
- Runs SAM2 (`facebook/sam2.1-hiera-large`) to propose masks, then a ViT-H-14 classifier
  to keep the worm-shaped ones and drop debris.
- Deduplicates crop masks that overlap by more than 85%, fills tiny pinholes, and keeps
  the largest connected component of each.
- Is **resume-safe**: masks already written to Drive are skipped, so an interrupted run
  can be restarted without redoing work.

## Output

```
MyDrive/worm-morphometry/out/twardis/
    masks/<name>_mask.png          uint16 label image — one integer per animal
    qc/<name>_qc.png               overlay, for eyeballing
    objects_downscaled.csv         per-object properties + the downscale factor
    run_settings.json              the settings used, for the methods section
```

Download `out/twardis/` to `colab_out/twardis/` in this repository. The notebook never
writes into `photos/`.

## The two things that fail silently

### 1. `downscale` is load-bearing

The masks are at roughly 1 px/µm. `objects_downscaled.csv` carries a `downscale` column
giving the ratio of downscaled pixels to original pixels — about 0.264 at 2.5x, because
the 3264-px frame became an 861-px one. **`measure` divides by that factor to recover
original pixels.** Break it, or point `measure` at masks from a different scale, and
every length and width in the output is wrong by a constant, with no error raised.

### 2. `C11` has no recorded magnification

`C11`'s magnification was never written down, so the notebook falls back to the 2.5x
value (3.7908 px/µm). That is a documented assumption, not a measurement, which is why
`C11` is excluded from all quantitative work in this repository. It is a real plate - it
was checked directly, worms on a bacterial lawn - so the label is right and the missing
magnification is a genuine gap in the record. Do not "fix" it by guessing.

## After this stage

`measure` reads `colab_out/twardis/`, and `run_settings.json` ships with the results
because it records the segmentation settings the measurements depend on.
