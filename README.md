# worm-morphometry

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erdenetulgae/worm-morphometry/blob/main/notebooks/colab_twardis_run.ipynb)

Brightfield segmentation and body morphometry for *C. elegans* RNAi screens.

Plate photographs go in; per-animal body length and midbody width come out; a blinded
human review decides which segmentations were good enough to count. Built for an RNAi
screen of **dpy-5**, **unc-22** and **bli-3** in three genetic backgrounds, where a
Dumpy phenotype (short and fat) is the readout of interest.

The measurements and every figure and statistic in this repository come from this
pipeline. **[RECONCILIATION.md](RECONCILIATION.md) explains what was cut, what
conflicted, and what this repository does not reproduce** — read it before quoting a
number.

![Segmentation examples](examples/segmentation_examples.png)

*Raw brightfield on the left, SAM2 masks with skeleton and centreline on the right, for
the wild-type control, Strain A's own control, and Strain A under dpy-5. The dpy-5 animals
are visibly shorter and fatter. Frames in `examples/`.*

## The pipeline

```
raw/  IMG_*.JPG  VID_*.AVI
  │
  │  1  ingest.rename_and_manifest        assign condition + frame names, write manifest.csv
  │  2  ingest.calibrate_manifest         attach px/um per magnification
  │  3  ingest.package_for_colab          zip the photographs + manifest for the GPU stage
  ▼
     ┌──────────────────────── off-machine: Google Colab, needs a GPU ────────────────────────┐
     │  notebooks/colab_twardis_run.ipynb                                                      │
     │  SAM2 (sam2.1-hiera-large) proposes masks; a ViT-H-14 classifier keeps the worm-like    │
     │  ones. Input  = the zip, unpacked to MyDrive/worm-morphometry/.                            │
     │  Output = MyDrive/worm-morphometry/out/twardis/{masks,qc,objects_downscaled.csv,           │
     │           run_settings.json}.  Never writes into the photographs.                        │
     └─────────────────────────────────────────────────────────────────────────────────────────┘
  ▼   download out/twardis/ to colab_out/twardis/
  │
  │  4  measure.measure_masks             masks -> per-object table (length, width, QC flags)
  │  5  review.run_review                 blinded accept/reject, the record's quality control
  ▼
per-object measurements  ->  analysis/  ->  results/
```

Steps 1–3 and 4–5 are one package with one CLI; the Colab stage is a notebook because it
needs a GPU. Its exact input/output contract, including the two details that fail
silently when configured incorrectly, is in [docs/COLAB_HANDOFF.md](docs/COLAB_HANDOFF.md).

## Install

```bash
pip install -e .          # or: pip install -r requirements.txt
```

Python 3.10+. The Colab stage is separate and installs its own GPU dependencies in the
notebook. The one core dependency with a functional role is `scikit-image`, which
`measure` needs to skeletonise masks.

## Use

```bash
# 1-3: ingest.  Nothing in raw/ is modified unless you pass --move.
python -m worm_morphometry rename    --src raw --out renamed
python -m worm_morphometry calibrate --manifest renamed/manifest.csv --calibration config/calibration.csv
cp renamed/manifest.csv config/manifest.csv   # install it as the shipped record: measure reads this
python -m worm_morphometry package   --renamed renamed --out photos_for_colab.zip

#   ... upload the zip to Drive, run notebooks/colab_twardis_run.ipynb,
#       download out/twardis/ back to colab_out/twardis/ ...

# 4: measure every segmented object.
python -m worm_morphometry measure \
    --masks colab_out/twardis/masks \
    --objects colab_out/twardis/objects_downscaled.csv \
    --manifest config/manifest.csv \
    --calibration config/calibration.csv

# 5: blinded review in a browser, then the summary.
python -m worm_morphometry review --clicks qc_review
python -m worm_morphometry review --clicks qc_review --analyze
```

`review` requires the original photographs, which are not distributed with this
repository (see Data, below). Supply their location with `--photos DIR`.

Then run the analysis:

```bash
for s in analysis/*.py; do python "$s"; done
```

## Layout

Organised by responsibility, not by pipeline order. There are no numbered scripts: a
file's name says what it does.

| module | responsibility |
|---|---|
| `config.py` | repository paths and typed loaders for the four tables in `config/` |
| `ingest.py` | raw media → renamed files + manifest; calibration; Colab packaging |
| `geometry.py` | **pure** skeleton, geodesic centreline, width profile, curl, and the QC diagnostics |
| `qc.py` | **pure** filtering: plausibility guard, clump/ring flags, the geometric gate |
| `measure.py` | masks + Colab objects + manifest → the per-object measurement table |
| `arm.py` | the study's one analysis entry point: the body-length arm, and the wider reviewed set |
| `summarise.py` | per-condition summary and control comparisons |
| `statistics.py` | Kruskal-Wallis, Mann-Whitney, Holm, bootstrap, BIC mixture |
| `figures.py` | every shipped figure, so `analysis/` is analysis and not matplotlib |
| `review.py` | the blinded accept/reject server |

`analysis/` holds ten thin drivers, each named for what it shows — `body_length_phenotype.py`,
`cho2021_comparison.py`, `phenotype_heterogeneity.py`, `artefact_audit.py`,
`length_matched_shape.py`, `exclusion_bound.py`, `heterogeneity_distributions.py`,
`length_width_gating.py`, `supplementary_qc_grids.py`, `selector_benchmark.py`.

### Two measurement decisions worth knowing

- **Body length is the geodesic centreline length**, not the total skeleton length. On a
  clumped object the total over-reads badly (1561 px in one measured case) because it
  counts the second animal's skeleton too.
- **Midbody width is the median diameter across the central 40% of that centreline**
  (0.30–0.70), so it cannot land on a curled tip. `geometry.midbody_width` is the only
  width definition in the codebase; an earlier version of this project had two.

### Quality control, and why there are two of them

- **The blinded human review is the arm's QC.** A person accepts or rejects each crop in
  `review` without seeing the condition. The body-length arm is computed on what they kept.
- **The geometric gate** (`qc.geometric_gate`) is the alternative, model-free cross-check:
  a deterministic rule flagging rings, branched clusters and per-condition size outliers.
  `analysis/artefact_audit.py` and `exclusion_bound.py` quantify how far it agrees with the
  human call. Agreement between an independent deterministic rule and the human call is
  what establishes that neither is artefactual.

## Data

No laboratory images ship with this repository; `raw/`, `renamed/` and the review crops
are gitignored. What does ship:

- `config/` — the plate map, the condition table, the calibration table, and the manifest
  of the 62 files that were renamed. All metadata, no image content.
- `colab_out/twardis/` — the Colab masks, one copy, so the CPU-only steps run without a GPU.
- `results/` — the measurement tables, the reports, and the figures in vector form.
  Every file here is written by a script in this repository. The two exceptions are
  `manual_qc_decisions.csv`, which is irreplaceable human judgement, and
  `selector_benchmark.{csv,json}`, which needs the optional torch extras.

## Results

Six of the imaged conditions form the body-length arm. Against each strain's own
empty-vector control, on blinded-QC-validated animals (301 reviewed, 215 kept):

The arm's measure is width:length ratio (w:l), which rises as an animal gets dumpier.

| strain | effect on w:l under *dpy-5* | Holm-adjusted p |
|---|---|---|
| N2 (wild type) | falls slightly, the opposite direction to Dumpy | 0.0083 |
| Strain A | rises, and the population is a two-component mixture (65% dumpy) | 0.00082 |
| Strain B | no detectable change | 0.40 |

Read the N2 row with the control caveat below: its empty-vector plate is the outlier of the
three controls, and N2's *dpy-5* animals sit at the other controls' baseline rather than
below it. Against its own control they show no Dumpy excess; against the two controls that
corroborate each other they show a small one. One plate per condition cannot settle which
reference is right, so treat the direction of the N2 effect as unresolved.

Strain A also shows up as 50% of animals inside the Dumpy gate against 0% for its own
control. A learned selector does **not** beat the deterministic geometric rule
(F1 0.834 vs 0.855), which is why `analysis/selector_benchmark.py` documents the decision
rather than shipping a model.

## Limitations

Stated in full in [RECONCILIATION.md](RECONCILIATION.md) §5. The three most consequential:

- **n = 1 plate per condition.** Between-plate variance is not identifiable, so plate and
  treatment are confounded for every condition. Resolving this requires more plates, not
  more animals.
- **No molecular readout of knockdown.** Knockdown is inferred from phenotype, never measured.
- **Strain identities are unconfirmed.** A and B are hypothesised, on the basis of their
  *dpy-5* responses, to be an enhanced-RNAi (Eri) and an RNAi-resistant background.
- **The empty-vector controls are not interchangeable.** They differ across strains
  (Kruskal-Wallis H=15.47, p=0.0004), with N2's the outlier, so the controls cannot be pooled
  and no strain-independent baseline exists. Since one plate stands for each control, a
  control that is not typical of its strain is indistinguishable from a strain difference,
  and every between-strain statement inherits that ambiguity.
  `analysis/control_equivalence.py` measures it.

## Citation

Segmentation is performed by TWARDIS, which this pipeline calls rather than
reimplements. Work reporting results from this repository should cite the segmentation
method and the models it is built on.

**Segmentation method**

> Guisnet, A., & Hendricks, M. (2026). Large vision model framework for automated
> *C. elegans* analysis: From static morphometry to dynamic neural activity.
> *PLoS Computational Biology*, 22(7), e1013441.
> https://doi.org/10.1371/journal.pcbi.1013441

TWARDIS source: https://github.com/lillyguisnet/TWARDISv0.1. Its multiworm morphometry
pipeline generates masks with SAM and filters them with a fine-tuned ViT-H/14
classifier, so the underlying models are also cited:

> Kirillov, A., Mintun, E., Ravi, N., et al. (2023). Segment Anything.
> *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*,
> 4015-4026. https://arxiv.org/abs/2304.02643

> Ravi, N., Gabeur, V., Hu, Y.-T., et al. (2024). SAM 2: Segment Anything in Images and
> Videos. *arXiv preprint* arXiv:2408.00714. https://arxiv.org/abs/2408.00714

The fine-tuned worm/not-worm classifier is published at
https://huggingface.co/lillyguisnet/celegans-classifier-vit-h-14-finetuned. Mask
generation is run through the SAM implementation in Hugging Face Transformers:

> Wolf, T., Debut, L., Sanh, V., et al. (2020). Transformers: State-of-the-Art Natural
> Language Processing. *Proceedings of the 2020 Conference on Empirical Methods in
> Natural Language Processing: System Demonstrations*, 38-45.
> https://aclanthology.org/2020.emnlp-demos.6

**This repository**

Machine-readable metadata for this software is in `CITATION.cff`.

```bibtex
@software{enkhbold2026wormmorphometry,
  author = {Enkhbold, Erka},
  title  = {worm-morphometry: morphometric analysis of a C. elegans RNAi screen},
  year   = {2026},
  url    = {https://github.com/erdenetulgae/worm-morphometry}
}
```

## Licence

Released under the MIT License. See [LICENSE](LICENSE).

The MIT terms cover the source code in this repository. The segmentation models
(TWARDIS, SAM, SAM 2 and the fine-tuned classifier) are not redistributed here and
remain under their own licences, which govern their reuse.
