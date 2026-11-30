# Fine-tuned up.0.0 SAE overlays

These galleries use the same images as the [segmentation report](../README.md). At α=+1, JET shows the original SAE feature activation. For an edit, JET shows the activation obtained by re-encoding the edited UNet residual with the fine-tuned SAE. Each feature uses one color scale across every seed, prompt group, and multiplier. Zero-activation cells are transparent.

SAE overlays show where the selected feature is active on the 16×16 grid. The paired segmentation scatterplots use the separate DINOv3 FaceParsing masks to measure changes in visible attributes.

| Feature | Seed 30 | Seed 35 | Seed 39 |
| ---: | --- | --- | --- |
| 1088 | [Gallery](feature_1088_seed30.jpg) | [Gallery](feature_1088_seed35.jpg) | [Gallery](feature_1088_seed39.jpg) |
| 2261 | [Gallery](feature_2261_seed30.jpg) | [Gallery](feature_2261_seed35.jpg) | [Gallery](feature_2261_seed39.jpg) |
| 3743 | [Gallery](feature_3743_seed30.jpg) | [Gallery](feature_3743_seed35.jpg) | [Gallery](feature_3743_seed39.jpg) |
| 4063 | [Gallery](feature_4063_seed30.jpg) | [Gallery](feature_4063_seed35.jpg) | [Gallery](feature_4063_seed39.jpg) |
| 4099 | [Gallery](feature_4099_seed30.jpg) | [Gallery](feature_4099_seed35.jpg) | [Gallery](feature_4099_seed39.jpg) |
| 4303 | [Gallery](feature_4303_seed30.jpg) | [Gallery](feature_4303_seed35.jpg) | [Gallery](feature_4303_seed39.jpg) |

[Color scales and checkpoint hash](settings.json)
