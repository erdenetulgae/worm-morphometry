# Methods

Definitions as the code implements them, so a number in `results/` can be checked against
its definition. Where a method was superseded during the rebuild, `RECONCILIATION.md`
says so.

## Imaging and scale

Plates were imaged on a dissecting scope at 0.67x, 1.4x, 2.5x or 4.5x, giving 3264x1840
JPEGs (and 1920x1080 videos at 0.67x). Only 2.5x images are used for body morphometry.

`config/calibration.csv` gives px/µm per magnification:

| magnification | px/µm | how it was obtained |
|---|---|---|
| 4.5 | 6.8235 | **measured**: 20 notches x 10 µm = 200 µm = 1364.7 px (image `IMG02015`) |
| 2.5 | 3.7908 | derived from 4.5x by linear zoom, same 3264-px sensor |
| 1.4 | 2.1229 | derived |
| 0.67 | 0.5978 | derived, then scaled for the 1920x1080 capture |

Only the 4.5x value is measured; the rest assume linear zoom. Absolute lengths in µm
therefore rest on that one measurement and inherit its error.

**Do not pool magnifications.** Width:length is compared only within 2.5x. `C11` has no
recorded magnification at all and is excluded from quantitative work.

## Segmentation

SAM2 (`facebook/sam2.1-hiera-large`) proposes masks; a ViT-H-14 classifier keeps the
worm-like ones. This is the TWARDIS approach. See `docs/COLAB_HANDOFF.md` for the
input/output contract and the scale factor that must be respected.

Contour-based and classical segmenters were tried and rejected — agar-lawn rims, clipped
heads and fragmentation. A pretrained brightfield U-Net (SegBio) was tested and does not
transfer to these images; that negative result is in `RECONCILIATION.md` §1, since it
matters for anyone planning to reimage.

## Measurement

For each segmented object, on the mask:

- **Body length** — the length of the longest geodesic path through the 1-pixel skeleton,
  counting diagonal steps as sqrt(2), divided by the scale factor. *Not* the total
  skeleton length: a clumped object's total counts the second animal's skeleton too, which
  in one measured case over-read by 1561 px.
- **Midbody width** — the median of 2 x (distance to background) across the central 40%
  (0.30-0.70) of that ordered centreline. Taking a median over a band rather than sampling
  one point stops the measurement landing on a curled tip.
- **Width:length ratio** (`BL/BW` in the reports) — midbody width / body length. This is
  the Dumpy metric. **Dumpy is a LOW value.**

## Quality control

Applied in this order, each writing a `qc_flag`:

1. **Plausibility guard** — an object longer than 3x its own image's median length is
   flagged `long_outlier`.
2. **Ring and clump flags** — `ring_loop` if the skeleton has a cycle (or no endpoints);
   `branched_cluster` if the skeleton length not on the longest geodesic path exceeds
   10 px, which is two animals fused into one outline.
3. **Size clump guard** — within a condition, `size_clump` if width > 1.7x, area > 2.2x,
   or length > 2.5x the condition median.

Then, separately and independently:

4. **Blinded human review** — every object is shown as a crop (raw beside mask, skeleton,
   centreline and the midbody marker) and accepted or rejected by a person who cannot see
   the condition.

The blinded review is the quality control for the reported results; the geometric gate is
the model-free cross-check. `artefact_audit.py` and `exclusion_bound.py` quantify their
agreement. Concretely, of 301 reviewed objects 215 were kept and 86 rejected.

## Statistics

- **Kruskal-Wallis** across conditions, for an omnibus test.
- **Mann-Whitney U**, two-sided, per strain: the *dpy-5* plate against that strain's own
  empty-vector (L4440) plate.
- **Holm** correction across the three within-strain contrasts.
- **Control pooling is within one magnification.** Pooling 2.5x controls with 0.67x ones
  is not valid and was a real bug here; see `RECONCILIATION.md` §2.
- **Average width** ≈ area / length, which under-reads a non-elliptical object; reported
  for completeness, not used for the phenotype.

The phenotype is read as a **percentile crossing** against that strain's control
distribution — the fraction of treated animals below the control's 5th percentile — not
as a threshold on a fitted mixture. `analysis/phenotype_heterogeneity.py` additionally
fits a two-component Gaussian mixture and reports dBIC for descriptive purposes.

## Comparing against Cho et al. 2021

`analysis/cho2021_comparison.py` expresses the effect as the percentage change in BL/BW
against control, so the direction and rough magnitude can be read against the published
values. Cho's penetrance figures come from DIC-imaged adults at a higher magnification
than these plates, so the comparison is of direction and magnitude, not an exact
replication.

## The honest limitations

- **n = 1 plate per condition.** Animals are the unit of measurement, the plate is the
  unit of treatment, and there is one plate per condition. Between-plate variance is not
  identifiable, so plate and treatment are confounded. More plates, not more animals, is
  the fix.
- **No molecular readout.** Knockdown is inferred from phenotype and never measured.
- **No second, non-overlapping clone**, which is what would actually settle off-target
  effects.
- **One imaging session per condition**, at a single time point (t = 48 h after
  synchronisation).
