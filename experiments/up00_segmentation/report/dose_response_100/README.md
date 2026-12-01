# up.0.0 dose-response average portraits

Each panel averages RGB pixels and 16×16 SAE feature activations separately over seeds 100–199, then overlays the mean activation map on the mean image. There are 12 prompt groups per dose.
The fine-tuned SAE supplies the original activation at α = +1 and re-encoded activations at edited doses. Each feature uses one heatmap scale across all groups and doses.


| Discovery rank | Feature | α = −7 | α = 0 | α = +1 | α = +7 |
| ---: | ---: | --- | --- | --- | --- |
| 1 | 1088 | Pending | Pending | Pending | Pending |
| 2 | 4099 | Pending | Pending | Pending | Pending |
| 3 | 55 | Pending | Pending | Pending | Pending |
| 4 | 2261 | Pending | Pending | Pending | Pending |
| 5 | 4303 | Pending | Pending | Pending | Pending |
| 6 | 4063 | Pending | Pending | Pending | Pending |
| 7 | 3742 | Pending | Pending | Pending | Pending |
| 8 | 3103 | Pending | Pending | Pending | Pending |
| 9 | 93 | Pending | Pending | Pending | Pending |
| 10 | 2655 | Pending | Pending | Pending | Pending |
| Segmentation pilot | 3743 | Pending | Pending | Pending | Pending |

## Parser-measured region area

Curves use paired changes from each seed’s α = +1 control. The baseline-present subset requires at least 512 baseline pixels of the region. Beard uses percentage points of parsed face area. Other regions use percentage points of full-image area.

| Feature | Region | All seeds | Baseline present |
| ---: | --- | --- | --- |
| 1088 | beard | Pending | Pending |
| 1088 | chin | Pending | Pending |
| 2261 | headwear | Pending | Pending |
| 3743 | beard | Pending | Pending |
| 4063 | hair | Pending | Pending |
| 4099 | forehead | Pending | Pending |
| 4099 | headwear | Pending | Pending |
| 4303 | hair | Pending | Pending |
