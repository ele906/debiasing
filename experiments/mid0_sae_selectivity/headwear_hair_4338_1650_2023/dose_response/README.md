# mid.0 feature area dose responses

[Browse α / overlay galleries alongside the plots](GALLERIES.md)

Each region has the four views from the [feature 4228 reference](https://github.com/ele906/debiasing/tree/mid0-additive-smoke-20261114/reports/mid0_additive_smoke_20261114/beard_dose_response_4228): all paired seeds, baseline region present, additive offsets, and applied L2 scatterplots.

- [Feature 509 · hair](feature_509_hair/README.md)
- [Feature 1074 · hair](feature_1074_hair/README.md)
- [Feature 1650 · facewear](feature_1650_facewear/README.md)
- [Feature 1650 · hair](feature_1650_hair/README.md)
- [Feature 2023 · forehead](feature_2023_forehead/README.md)
- [Feature 2023 · headwear](feature_2023_headwear/README.md)
- [Feature 2361 · face](feature_2361_face/README.md)
- [Feature 4228 · beard](feature_4228_beard/README.md)
- [Feature 4338 · forehead](feature_4338_forehead/README.md)
- [Feature 4338 · headwear](feature_4338_headwear/README.md)
- [Feature 4586 · hair](feature_4586_hair/README.md)
- [Feature 5094 · forehead](feature_5094_forehead/README.md)

Paired changes use each image's saved same-prompt, same-seed control. Beard uses the reference's edited-minus-control beard fraction of parsed face area. The other regions use percentage points of the full 512×512 image. Baseline presence requires at least 1% of baseline parsed face area for beard or 512 baseline pixels for the other regions. Thin lines show seed trajectories and shading shows a descriptive 95% seed bootstrap interval. Gray end bands flag |α|≥50 for review.

The main archived multiplicative sweeps cover seeds 30–49. Additive curves use recorded offsets +10, +20, and +50 on seeds 30–34. The scatter uses corrected post-cast block-output L2 for both methods. Marker shape distinguishes negative multipliers, nonnegative multipliers, and additive edits.

Forehead uses the eyebrow-based proxy from the peak galleries and the four shared gallery multipliers −7, 0, +1, and +7, plus saved additive conditions. Pairs missing either brow in either image are excluded from forehead plots and counted in coverage. Feature 509 uses the saved runs for seeds 30, 35, and 39 at those four multipliers. It has no archived additive sweep.

Hair masks cover visible scalp hair, so changes in curl texture require visual review. Headwear and facewear remain separate parser classes. Inspect raw images and masks when a large area change coincides with distortion or ambiguous fabric/hair boundaries.

[Paired region data](paired_region_scores.csv.gz) · [Panel coverage](plot_coverage.csv)
