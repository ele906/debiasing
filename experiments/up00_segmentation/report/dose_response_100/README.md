# up.0.0 dose-response average portraits

Each panel averages RGB pixels and 16×16 SAE feature activations separately over seeds 100–199, then overlays the mean activation map on the mean image. There are 12 prompt groups per dose.
The fine-tuned SAE supplies the original activation at α = +1 and re-encoded activations at edited doses. Each feature uses one heatmap scale across all groups and doses.


| Discovery rank | Feature | α = −7 | α = 0 | α = +1 | α = +7 |
| ---: | ---: | --- | --- | --- | --- |
| 1 | 1088 | [Overlay](average_pixel_overlays/feature_1088_alpha_m7_all_categories.png) | [Overlay](average_pixel_overlays/feature_1088_alpha_p0_all_categories.png) | [Overlay](average_pixel_overlays/feature_1088_alpha_p1_all_categories.png) | [Overlay](average_pixel_overlays/feature_1088_alpha_p7_all_categories.png) |
| 2 | 4099 | [Overlay](average_pixel_overlays/feature_4099_alpha_m7_all_categories.png) | [Overlay](average_pixel_overlays/feature_4099_alpha_p0_all_categories.png) | [Overlay](average_pixel_overlays/feature_4099_alpha_p1_all_categories.png) | [Overlay](average_pixel_overlays/feature_4099_alpha_p7_all_categories.png) |
| 3 | 55 | [Overlay](average_pixel_overlays/feature_55_alpha_m7_all_categories.png) | [Overlay](average_pixel_overlays/feature_55_alpha_p0_all_categories.png) | [Overlay](average_pixel_overlays/feature_55_alpha_p1_all_categories.png) | [Overlay](average_pixel_overlays/feature_55_alpha_p7_all_categories.png) |
| 4 | 2261 | [Overlay](average_pixel_overlays/feature_2261_alpha_m7_all_categories.png) | [Overlay](average_pixel_overlays/feature_2261_alpha_p0_all_categories.png) | [Overlay](average_pixel_overlays/feature_2261_alpha_p1_all_categories.png) | [Overlay](average_pixel_overlays/feature_2261_alpha_p7_all_categories.png) |
| 5 | 4303 | [Overlay](average_pixel_overlays/feature_4303_alpha_m7_all_categories.png) | [Overlay](average_pixel_overlays/feature_4303_alpha_p0_all_categories.png) | [Overlay](average_pixel_overlays/feature_4303_alpha_p1_all_categories.png) | [Overlay](average_pixel_overlays/feature_4303_alpha_p7_all_categories.png) |
| 6 | 4063 | [Overlay](average_pixel_overlays/feature_4063_alpha_m7_all_categories.png) | [Overlay](average_pixel_overlays/feature_4063_alpha_p0_all_categories.png) | [Overlay](average_pixel_overlays/feature_4063_alpha_p1_all_categories.png) | [Overlay](average_pixel_overlays/feature_4063_alpha_p7_all_categories.png) |
| 7 | 3742 | [Overlay](average_pixel_overlays/feature_3742_alpha_m7_all_categories.png) | [Overlay](average_pixel_overlays/feature_3742_alpha_p0_all_categories.png) | [Overlay](average_pixel_overlays/feature_3742_alpha_p1_all_categories.png) | [Overlay](average_pixel_overlays/feature_3742_alpha_p7_all_categories.png) |
| 8 | 3103 | [Overlay](average_pixel_overlays/feature_3103_alpha_m7_all_categories.png) | [Overlay](average_pixel_overlays/feature_3103_alpha_p0_all_categories.png) | [Overlay](average_pixel_overlays/feature_3103_alpha_p1_all_categories.png) | [Overlay](average_pixel_overlays/feature_3103_alpha_p7_all_categories.png) |
| 9 | 93 | [Overlay](average_pixel_overlays/feature_93_alpha_m7_all_categories.png) | [Overlay](average_pixel_overlays/feature_93_alpha_p0_all_categories.png) | [Overlay](average_pixel_overlays/feature_93_alpha_p1_all_categories.png) | [Overlay](average_pixel_overlays/feature_93_alpha_p7_all_categories.png) |
| 10 | 2655 | [Overlay](average_pixel_overlays/feature_2655_alpha_m7_all_categories.png) | [Overlay](average_pixel_overlays/feature_2655_alpha_p0_all_categories.png) | [Overlay](average_pixel_overlays/feature_2655_alpha_p1_all_categories.png) | [Overlay](average_pixel_overlays/feature_2655_alpha_p7_all_categories.png) |
| Segmentation pilot | 3743 | [Overlay](average_pixel_overlays/feature_3743_alpha_m7_all_categories.png) | [Overlay](average_pixel_overlays/feature_3743_alpha_p0_all_categories.png) | [Overlay](average_pixel_overlays/feature_3743_alpha_p1_all_categories.png) | [Overlay](average_pixel_overlays/feature_3743_alpha_p7_all_categories.png) |

## Parser-measured region area

Curves use paired changes from each seed’s α = +1 control. The baseline-present subset requires at least 512 baseline pixels of the region. Beard uses percentage points of parsed face area. Other regions use percentage points of full-image area.

| Feature | Region | All seeds | Baseline present |
| ---: | --- | --- | --- |
| 1088 | beard | [Curve](region_area/feature_1088_beard_all.png) | [Curve](region_area/feature_1088_beard_baseline.png) |
| 1088 | chin | [Curve](region_area/feature_1088_chin_all.png) | [Curve](region_area/feature_1088_chin_baseline.png) |
| 2261 | headwear | [Curve](region_area/feature_2261_headwear_all.png) | [Curve](region_area/feature_2261_headwear_baseline.png) |
| 3743 | beard | [Curve](region_area/feature_3743_beard_all.png) | [Curve](region_area/feature_3743_beard_baseline.png) |
| 4063 | hair | [Curve](region_area/feature_4063_hair_all.png) | [Curve](region_area/feature_4063_hair_baseline.png) |
| 4099 | forehead | [Curve](region_area/feature_4099_forehead_all.png) | [Curve](region_area/feature_4099_forehead_baseline.png) |
| 4099 | headwear | [Curve](region_area/feature_4099_headwear_all.png) | [Curve](region_area/feature_4099_headwear_baseline.png) |
| 4303 | hair | [Curve](region_area/feature_4303_hair_all.png) | [Curve](region_area/feature_4303_hair_baseline.png) |
