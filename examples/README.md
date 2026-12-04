# Examples

```
frames/                        three real plate frames, downscaled to 861x485
segmentation_examples.png     raw beside segmentation, one row per frame
make_overlays.py               the generator for the figure above
```

The three frames show the contrast the analysis is built around:

| frame | plate | |
|---|---|---|
| `C8_f01_IMG02043.jpg` | N2 + empty vector | wild-type control |
| `C12_f01_IMG02050.jpg` | Strain A + empty vector | that strain's own control |
| `C13_f01_IMG02020.jpg` | Strain A + *dpy-5* | the Dumpy phenotype |

Strain A's *dpy-5* animals are visibly shorter and fatter than its own control, which is
the effect the pipeline measures. N2 and Strain B do not show it.

Rebuild the figure with:

```bash
PYTHONPATH=src python examples/make_overlays.py
```

## What these frames are, and are not

They are **illustrations**. They are downscaled copies of the original JPEGs, and no
measurement is taken from them. The pixel size was chosen only so the frame matches the
size of the mask that ships in `colab_out/`, which makes the overlay register.

Measurements come from the masks, through `worm_morphometry measure`. The full runnable
example is `colab_out/twardis/`, which ships the masks and the object table for all 55
imaged frames, so the CPU-only steps can be run end to end without a GPU:

```bash
python -m worm_morphometry measure \
    --masks colab_out/twardis/masks \
    --objects colab_out/twardis/objects_downscaled.csv \
    --manifest config/manifest.csv \
    --calibration config/calibration.csv
```

The original full-resolution photographs are not in this repository. Laboratory images
are gitignored; see [RECONCILIATION.md](../RECONCILIATION.md).
