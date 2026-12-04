# Reconciliation

This repository is a reconciled record of one experiment: an RNAi screen in
*C. elegans* where body length and midbody width were measured from dissecting-scope
brightfield plates, and the Dumpy phenotype was characterised in three strains.

It was rebuilt from a working directory that had accumulated five abandoned
segmentation approaches, three copies of several scripts, two competing definitions of
the same measurement, and 210 MB of regenerable output. This document records what was
cut, what conflicted, and how each conflict was resolved. It is deliberately not a
changelog: it exists so that a reader can tell whether a number here is trustworthy.

## 1. What was cut, and why

**Abandoned segmentation approaches.** Only TWARDIS (SAM2 + a ViT worm classifier, in
the Colab notebook) produced the measurements used here. Three other routes were tried
and dropped, and none of their scripts or outputs ship:

- **SegBio** (pretrained brightfield U-Net). A measured negative result, not a failed
  install: across five preprocessing variants and two threshold sets on five
  clump-heavy frames it found 4-8 objects where TWARDIS found 44. The model's
  foreground channel fires over 9.5% of pixels on `C13_f01` but 0.12% on `C16_f01`, an
  ~80x swing between frames of the same experiment, and the `C13` count inverts between
  letterbox and stretch preprocessing, so the output is unstable to aspect ratio. That
  is a domain mismatch, not a tuning problem, and SegBio's own documentation anticipates
  it. Its architecture is still the right fix for the one thing geometry cannot do -
  split clumps that fuse into a smooth outline with no skeleton branch point - but that
  is a finetuning project, not part of this pipeline. (For the record: the committed
  `FlexiUnet.py` in `zaslab/SegBio` does not compile as shipped; line 64 lost its
  leading `#`.)
- **Omnipose.** Rejected on inspection: agar-lawn rims, clipped heads, fragmentation.
- **Cellpose.** Never used for this experiment. The original README described a
  Cellpose-based notebook as step 3; that notebook was abandoned and the README was
  rewritten.

**A parked sub-project.** A head-proportion axis (scripts 18-29 in the old tree) was
built and then parked. Its code and 490 tracked files of output are not here. The
finding that killed it is worth keeping: at these magnifications the only reliable head
landmark, the posterior end of the terminal bulb, is too small to locate with the
required precision, and the Cho HS/PL metric needs DIC/pharyngeal resolution we do not
have. The measurements it produced were biased toward the null by phenotype-dependent
dropout (skipped animals were dumpier in 6/6 conditions). This was one of the
frustrations that pointed at re-imaging rather than more analysis.

**Tierpsy.** Evaluated and not adopted. It runs correctly on the video data and
produces a rich feature set (49-point skeletons, head/tail orientation, ~113 features
per trajectory), but at 0.67x the worm is only ~7.3 px wide at midbody and it
skeletonises just **34%** of worm observations. Loosening the mask threshold made it
worse (40 tracks collapsed to 8). The failure falls preferentially on the more curved
animals - i.e. on the *unc-22* phenotype itself - so it is a resolution limit, not a
software limit. The designed readout could not be automated from this footage
regardless of tool, because no clip reaches the 30 s the protocol assumes.

**Duplicated and regenerable files.** The same Colab output was tracked three times
(`colab_out/`, a Drive-download copy carrying the service's duplicate-download suffix,
and the zip). One copy ships, at the path the handoff command expects, because it lets
a collaborator run the CPU-only steps without a GPU. Everything else that was
regenerable was dropped before the first commit, which is why this repository is 25 MB
and not 210 MB: a fresh repository keeps junk out of history instead of rewriting it.

**Third-party images.** A `_mocktest/` harness in the old tree was assembled from
web-sourced microscopy images and carried a visible "© Microscope World" watermark.
Publishing someone else's images in a repository about this project's own data would be an
own-goal, so it was excluded rather than migrated. Any example data here is the
project's own.

## 2. Conflicts found, and how each was resolved

**Three copies of each script, one already divergent.** The old tree held the same
scripts at the root, under `pipeline/`, and again under `pipeline/final/` - and root
`03_measure_masks.py` had already drifted from its sibling. There is now one copy of
each, and `pipeline/` no longer exists.

**Two competing definitions of every measurement.** `03_measure_masks.py` sampled
midbody width at a single skeleton pixel nearest the centroid and took body length as
the *total* skeleton length. `04_dpy_25x_revised.py` took width as the *median diameter
over the central 40% of the ordered geodesic centreline* and length as the *geodesic*
length. On a branched or clumped object these differ enormously - 1561 px in one case.
`04` is the corrected method and the one the published analysis uses, so `04` wins:
`geometry.midbody_width` is now the only definition in the codebase, and length is
always the geodesic length.

**The blinded-QC join key was rebuilt in six scripts, in two spellings.** It is now
`arm.obj_id()`.

**Four overlapping loaders.** After the rewrite there were `load_dpy_arm`,
`load_25x_reviewed`, `load_25x_gated` and `plate_25x_layout`, each re-implementing part
of the same filter chain. Consolidated to one code path with two deliberately different
public loaders.

**The control set was wrong.** `EV_CONTROL = {"C1", "C8", "C12", "C16"}` - no condition
is named `C1` (they are `C1A`-`C1D`, which the experiment did not actually use). As
written this silently dropped real controls from the polled set *and* tested them as
treatments. Controls are now derived from `config/plates.csv`, never listed inline.

**Controls were being pooled across magnifications.** Even after deriving the control
set, pooling every empty-vector plate into one comparison puts 0.67x plates alongside
2.5x plates, which the methods explicitly forbid. Controls now pool within the tested
condition's own magnification only.

**The arm applied a quality gate it should not have.** The blinded human review *is*
the arm's quality control: `heterogeneity_report.txt` is computed on 195 reviewed
animals. The deterministic geometric gate is the alternative, model-free cross-check,
and the validation scripts quantify how far it agrees with the human call. Applying
both by default silently shrank the arm; the gate is now opt-in.

**A minimum-area threshold that discarded reviewed animals.** `measure` used 200
(downscaled px) where `04` used 50, which silently dropped four objects a human had
actually reviewed and turned "86 rejected" into "82". Now 50.

**Two candidate condition tables.** One mapped `C11` to the stage micrometer rather
than to a plate. The other is correct and is what ships. There were also two candidate
image sets (`renamed/`, `renamed_v2/`); their 55 JPEGs are byte-identical and both
manifests already cover the same 18 conditions, so the distinction was empty and no
re-run was needed. The one that ships is the calibrated one.

**Two stale READMEs, both describing an abandoned approach.** Rewritten.

**Superseded summary tables and confusingly-named outputs.** Four of the old
`dpy_25x_*` files came from the geometric-gate-only path (`297 raw -> 291 after
long-outlier -> 265 after clump guard`), not from the blinded-QC arm the figures use,
and `04` no longer exists. They were dropped: `dpy_25x_stats.txt`,
`dpy_25x_summary.csv`, `dpy_25x_revised_summary.csv`, and the old names
`dpy_25x_manual_qc_summary.csv` / `dpy_25x_manual_qc_flow.png` (now
`manual_qc_summary.csv` / `fig_manual_qc_flow.png`). An ad-hoc
`processed_data_twardis.csv`, referenced by nothing and produced by nothing, went too,
as did the vague `dpy_figure.png` and `dpy_25x_flow_gating.png` (now
`fig_condition_overview.png` and `fig_length_width_gating.png`, so every figure follows
the same `fig_*` convention).

**Every file now in `results/` is written by a script in this repository** - the two
exceptions are `manual_qc_decisions.csv`, which is irreplaceable human judgement, and
`selector_benchmark.{csv,json}`, which the shipped `analysis/selector_benchmark.py`
writes but which needs the optional torch extras and the raw photographs to regenerate.

## 3. Bugs fixed in the rewrite

Beyond the conflicts above, the rewrite corrected two defects that would have produced
wrong numbers:

- **A quality gate that could never fire.** The clump and ring flags read
  `extra_branch_px` / `n_endpoints` / `has_cycle`, but the measurement step never
  populated them, so `branched_cluster` and `ring_loop` were dead code and downstream
  scripts re-derived the values by re-reading masks. The measurement step now applies
  the full gate and ships the evidence columns.
- **Mixed length and width definitions.** The rewritten measurement initially took
  `04`'s width but `03`'s length. Both now come from `04`.

## 4. A residual difference that is a fix, not a regression

Three reported p-values differ from the previously published ones in the last digit,
all for Strain B (C16 vs C17):

```
artefact_audit.txt         DT width p           0.41   -> 0.40
length_matched_shape.txt   C16 vs C17 length    p=0.0097 -> p=0.0095
body_length_phenotype.py   Strain B             p_raw 0.4069 -> 0.4034
```

The cause was measured, not guessed. `04` accumulated geodesic length with a truncated
`1.41421356` instead of `sqrt(2)`. Correcting that moves `length_px` by ~9e-7 px and
`width_length_ratio` by ~1.5e-10 - which is enough to create or destroy an *exact*
tie. `scipy.stats.mannwhitneyu` applies its tie correction only when ties are present,
so a single tie shifts the asymptotic p in the third digit. On the Strain B arm the new
table has 67/68 unique values (one genuine tie) where the old had 68/68; U is 508
either way, and the exact test agrees at 0.40934.

**The new value is the correct one** - the old omitted a tie correction that should
have been applied. The conclusion is unchanged: Strain B remains non-significant. This
is recorded rather than "fixed", because reintroducing a truncated constant to
reproduce a tie artefact would be worse than the discrepancy.

## 5. What this repository does NOT reproduce

The measurements and every figure and statistic in `results/` are the body-length
(*dpy-5*) arm: **six of the eighteen conditions imaged.** Everything else was either
scored by eye or failed, and has no analysis code here:

| arm | plates | readout | in this repo |
|---|---|---|---|
| *dpy-5* body length | C8, C9, C12, C13, C16, C17 | length, width, Dumpy | **yes** |
| *unc-22* twitching | C10, C14, C18 | % twitching, by eye | no - video only, no analysis code |
| *bli-3* blistering | C11, C15, C19 | qualitative | no - and C11 has no recorded magnification at all |
| *gfp* / JR667 seam cells | C5, C6, C7, C1A-C1B, C2A-C2B, C4 | seam cell count | no - arm 1 was not quantified |
| 0.67x series | C1A-C1D, C19 | various | ingested, not analysed |

Three further limitations a reader should carry:

- **No molecular readout of knockdown.** Knockdown is inferred from phenotype, never
  measured.
- **n = 1 plate per condition.** Between-plate variance is not identifiable, so plate
  and treatment are confounded for every condition. This is the single biggest
  statistical limitation; resolving it requires more plates, not more animals.
- **The plate map is not in the primary source material.** The practical's own data
  table has no strain or treatment column. `config/plates.csv` encodes the map as it is
  known; the residual uncertainty is in section 6.

## 6. Open provenance

An honest record names what it does not know.

- **Images 2013 and 2014 carry no resolved condition.** They are real, dense frames (74 and
  68 objects). They were labelled `C1C`/`C1D` in the manifest and neither condition exists. The
  imaging list assigns no condition to them, and arm 1's `C5` is the one condition without an
  image ID, so `C5` is the natural candidate - but that is an inference, not a record. The
  fabricated labels have been removed from `config/conditions.csv`, so these two plates now
  carry no condition: their objects stay in `per_object.csv` flagged `unconditioned` and are
  excluded from every per-condition table. They entered the summary table and two pairwise
  tests as a condition until this was fixed. To reinstate them, give them a row in
  `config/conditions.csv` and in `config/plates.csv` once their provenance is known.
- **42 further raw files have no table entry** (1912-1951, 1976, 2015). `rename` reports them
  as FOUND BUT NOT IN TABLE, and they were never measured. `2015` sits beside `C11`'s `2016`
  and is the likelier `C11` frame, but the imaging list gives `C11` no image ID and the
  condition table gives it `2016`, so this is left as found.
- **Images 1997-2000 (`C2A`, `C2B`, `C3`, `C4`) were never captured.**
- **`C11` has no recorded magnification.** It was checked directly and is a genuine
  plate (worms on a bacterial lawn), not the stage micrometer as one earlier note
  claimed, so the label is right and the missing magnification is a data gap. It is
  excluded from all quantitative work.
- **`C3` appears in the imaging list but not in the condition table.** Left unused.
- **`C9` behaves anomalously** - N2 responds to *unc-22* on C10 but not to *dpy-5*
  here. Unresolved.
- **Strain identities are not confirmed.** A and B are hypothesised to be an
  enhanced-RNAi (Eri) mutant and an RNAi-resistant (Rde/sid-1/rrf-1) background
  respectively, on the basis of their *dpy-5* responses. Not genetically confirmed.

## 7. Statistical scope

Every condition in this study is one plate, so plate and treatment are the same variable and no
contrast separates the two. The repository is scoped to that fact.

- **`measure` now writes a descriptive summary only.** It previously also printed a
  Kruskal-Wallis across all conditions and eight Mann-Whitney tests of each treated condition
  against every empty-vector plate at the same magnification, pooled across strains. Both are
  gone, for three reasons. The Kruskal-Wallis mixed three genotypes, four magnifications and two
  conditions that do not exist. The pairwise tests pooled controls that are demonstrably
  different populations into a single reference, and were uncorrected across eight tests. And
  they contradicted the arm on the same plates: `C9` read p=0.589 there against p=0.0041 in the
  arm, because the pooled control contains the two thinner control plates.
- **Exclusions are attributed to the rule that made them.** The old line reported the whole
  gate's total against one rule's name, which read as 151 plausibility outliers when that rule
  flagged 10 of the larger set, and 4 of the current one.
- **The arm is the one inferential analysis**, and its contrasts are animal-level, conditional
  on a single plate each. `analysis/control_equivalence.py` quantifies the limitation that
  governs every between-condition statement: the three empty-vector controls are not
  interchangeable (H=15.47, p=0.0004, N2 the outlier), and a strain's penetrance changes
  depending on which control is used as the reference (N2 reads 0.0% against its own control and
  25.9% against the two that corroborate each other).
- **The fix is experimental, not analytical**: two or more plates per condition, and a
  per-strain positive control for knockdown. Without the latter, "no response" cannot be
  distinguished from "no knockdown".

## 8. Old script to new location

For anyone translating a note that cites a script number.

| old | now |
|---|---|
| `01_rename_and_manifest.py` | `ingest.rename_and_manifest` / `rename` |
| `02b_calibrate_manifest.py` | `ingest.calibrate_manifest` / `calibrate` |
| `02_package_for_colab.py` | `ingest.package_for_colab` / `package` |
| `03_measure_masks.py` + `04_dpy_25x_revised.py` | `measure.py` (one length, one width) |
| `06_worm_tinder_qc.py` | `review.py` / `review` |
| `05_dpy_flow_gating.py` | `analysis/length_width_gating.py` |
| `07_make_final_dpy_figure.py` | `analysis/body_length_phenotype.py` |
| `08_make_clean_dpy_figure.py` | `analysis/body_length_phenotype.py` |
| `09_make_cho2021_figure.py` | `analysis/cho2021_comparison.py` |
| `10_make_supp_worm_grids.py` | `analysis/supplementary_qc_grids.py` |
| `11a`/`11b`/`11c` | `analysis/selector_benchmark.py` |
| `12_phenotype_heterogeneity.py` | `analysis/phenotype_heterogeneity.py` |
| `13_artefact_audit.py` | `analysis/artefact_audit.py` |
| `14_length_matched_shape.py` | `analysis/length_matched_shape.py` |
| `16_exclusion_bound.py` | `analysis/exclusion_bound.py` |
| `17_heterogeneity_rug.py` | `analysis/heterogeneity_distributions.py` |
| `18`-`29` (head landmark) | cut - see section 1 |
| `15_segbio_inference.py` + `pipeline/segbio/` | cut - see section 1 |
