"""worm-morphometry: brightfield segmentation and body morphometry for C. elegans RNAi screens.

The package is organised by responsibility, not by pipeline order:

    config      repository paths and the plate/condition/calibration tables
    ingest      raw images -> renamed/ + manifest, and packaging for the Colab stage
    geometry    pure skeleton / centreline / width maths
    qc          pure filtering: plausibility guard, clump and ring flags, geometric gate
    measure     masks + Colab objects + manifest -> the per-object measurement table
    summarise   per-condition summary and the control comparisons
    statistics  Kruskal-Wallis, Mann-Whitney, Holm, bootstrap, BIC mixture
    figures     the shipped figures
    review      the blinded accept/reject review server

The Colab stage (SAM2 + ViT worm classifier) is not Python here: it is a notebook,
``notebooks/colab_segmentation.ipynb``. Its input/output contract is documented in
``docs/COLAB_HANDOFF.md``.
"""

__version__ = "1.0.0"
