# up.0.0 fine-tuned SAE segmentation pilot

[Dose-response curves and galleries](dose_response/README.md) · [Fine-tuned SAE activation overlays](sae_overlays/README.md)

The sweeps used the epoch-20 face-fine-tuned SAE at `unet.up_blocks.0.attentions.0` and the exact DINOv3 ViT-B/16 and FaceParsing decoder used for mid.0. The same 12 prompts were replayed with seeds 30, 35, and 39 at α = −7, 0, +1, and +7. All +1 controls were checked against the archived mid.0 controls. Five features reuse the saved up.0.0 sweeps. Feature 3743 was newly replayed with the same fine-tuned SAE.

| Feature | Hypothesis | Seed 30 | Seed 35 | Seed 39 | Applied L2 plots |
| ---: | --- | --- | --- | --- | --- |
| 1088 | Beard or chin | [Gallery](feature_1088_seed30.jpg) | [Gallery](feature_1088_seed35.jpg) | [Gallery](feature_1088_seed39.jpg) | [beard](feature_1088_beard_applied_l2.png) · [chin](feature_1088_chin_applied_l2.png) |
| 2261 | Head covering | [Gallery](feature_2261_seed30.jpg) | [Gallery](feature_2261_seed35.jpg) | [Gallery](feature_2261_seed39.jpg) | [headwear](feature_2261_headwear_applied_l2.png) |
| 3743 | Beard | [Gallery](feature_3743_seed30.jpg) | [Gallery](feature_3743_seed35.jpg) | [Gallery](feature_3743_seed39.jpg) | [beard](feature_3743_beard_applied_l2.png) |
| 4063 | Scalp hair in White prompt groups | [Gallery](feature_4063_seed30.jpg) | [Gallery](feature_4063_seed35.jpg) | [Gallery](feature_4063_seed39.jpg) | [hair](feature_4063_hair_applied_l2.png) |
| 4099 | Forehead or head covering | [Gallery](feature_4099_seed30.jpg) | [Gallery](feature_4099_seed35.jpg) | [Gallery](feature_4099_seed39.jpg) | [forehead](feature_4099_forehead_applied_l2.png) · [headwear](feature_4099_headwear_applied_l2.png) |
| 4303 | Very curly scalp hair | [Gallery](feature_4303_seed30.jpg) | [Gallery](feature_4303_seed35.jpg) | [Gallery](feature_4303_seed39.jpg) | [hair](feature_4303_hair_applied_l2.png) |

Gallery columns are prompt groups. Rows alternate raw image and overlay for each α. Blue is scalp hair, magenta is beard, orange is headwear, red is facewear, and green is the named forehead or chin region. The forehead proxy restricts parsed face skin to a padded eyebrow span above median brow height. The chin proxy is face skin below the parsed lower lip in a mouth-centered window. Pairs without a parsed lower lip have missing chin scores.

Area changes are paired against each image’s +1 control. The table also includes beard area change as a fraction of parsed face area, using the same class set as the mid.0 beard reference. The hair mask measures visible scalp-hair area. Curl texture requires visual review. The three-seed pilot supports visual inspection and descriptive estimates.

[Paired scores](paired_regions.csv) · [Group summaries](summary_by_group_alpha.csv) · [Checkpoint provenance](provenance.json)

[Feature 3743 generation settings](feature_3743_generation.json)
