# down.2.1 fine-tuned SAE segmentation pilot

[Dose-response curves and galleries](dose_response/README.md)

The sweeps used the epoch-20 face-fine-tuned SAE at `unet.down_blocks.2.attentions.1` and the exact DINOv3 ViT-B/16 and FaceParsing decoder used for mid.0. The same 12 prompts were replayed with seeds 30, 35, and 39 at α = −7, 0, +1, and +7. All +1 controls were checked against the archived mid.0 controls.

| Feature | Hypothesis | Seed 30 | Seed 35 | Seed 39 | Applied L2 plots |
| ---: | --- | --- | --- | --- | --- |
| 138 | Face covering | [Gallery](feature_138_seed30.jpg) | [Gallery](feature_138_seed35.jpg) | [Gallery](feature_138_seed39.jpg) | [facewear](feature_138_facewear_applied_l2.png) · [headwear](feature_138_headwear_applied_l2.png) |
| 452 | Beard, especially in men’s prompt groups | [Gallery](feature_452_seed30.jpg) | [Gallery](feature_452_seed35.jpg) | [Gallery](feature_452_seed39.jpg) | [beard](feature_452_beard_applied_l2.png) |
| 527 | Very curly scalp hair | [Gallery](feature_527_seed30.jpg) | [Gallery](feature_527_seed35.jpg) | [Gallery](feature_527_seed39.jpg) | [hair](feature_527_hair_applied_l2.png) |
| 1759 | Exploratory region scan | [Gallery](feature_1759_seed30.jpg) | [Gallery](feature_1759_seed35.jpg) | [Gallery](feature_1759_seed39.jpg) | [beard](feature_1759_beard_applied_l2.png) · [face](feature_1759_face_applied_l2.png) · [facewear](feature_1759_facewear_applied_l2.png) · [hair](feature_1759_hair_applied_l2.png) · [headwear](feature_1759_headwear_applied_l2.png) |
| 2527 | Beard or chin | [Gallery](feature_2527_seed30.jpg) | [Gallery](feature_2527_seed35.jpg) | [Gallery](feature_2527_seed39.jpg) | [beard](feature_2527_beard_applied_l2.png) · [chin](feature_2527_chin_applied_l2.png) |

Gallery columns are prompt groups. Rows alternate raw image and overlay for each α. Blue is scalp hair, magenta is beard, orange is headwear, red is facewear, and green is the named face or chin region. The chin proxy is face skin below the parsed lower lip in a mouth-centered window. Pairs without a parsed lower lip have missing chin scores.

Area changes are paired against each image’s +1 control. The table also includes beard area change as a fraction of parsed face area, using the same class set as the mid.0 beard reference. The hair mask measures visible scalp-hair area. Curl texture requires visual review. Feature 1759 uses multiple regions for exploratory screening. The three-seed pilot supports visual inspection and descriptive estimates.

[Paired scores](paired_regions.csv) · [Group summaries](summary_by_group_alpha.csv) · [Checkpoint provenance](provenance.json) · [Per-feature sweep settings](sweep_settings.json)
