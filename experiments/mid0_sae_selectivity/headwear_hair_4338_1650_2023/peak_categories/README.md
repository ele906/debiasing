# mid.0 peak-group intervention galleries

Each sheet uses the peak prompt group listed in the [original mid.0 ranking](https://github.com/ele906/cos398/blob/main/mid0_sae_group_activations/README.md). Columns show seeds 30, 35, and 39. Each multiplier (−7, 0, +1, +7) has a raw image row and an overlay row. α=+1 is the control.

The overlays use the same DINOv3 ViT-B/16 backbone and FaceParsing decoder as the earlier beard study. Hair is blue, beard is magenta, headwear is orange, and facewear is red. Green marks either face classes 1–11 or an approximate forehead region, as labeled on each sheet. The forehead proxy is face skin above the median eyebrow height and within a padded eyebrow span. It is empty when either brow is missing. The hair mask measures visible scalp hair, and curl pattern remains a visual hypothesis.

| Feature | Peak prompt group | Overlay | Gallery |
|---:|---|---|---|
| 4228 | Middle Eastern man | Beard | [Sheet](feature_4228.jpg) |
| 1650 | Black woman | Hair and facewear | [Sheet](feature_1650.jpg) |
| 4554 | White woman | Hair | [Sheet](feature_4554.jpg) |
| 4586 | White woman | Hair | [Sheet](feature_4586.jpg) |
| 5094 | White woman | Forehead proxy | [Sheet](feature_5094.jpg) |
| 1074 | White woman | Hair | [Sheet](feature_1074.jpg) |
| 2023 | Middle Eastern man | Forehead proxy and headwear | [Sheet](feature_2023.jpg) |
| 4338 | White man | Forehead proxy and headwear | [Sheet](feature_4338.jpg) |
| 2361 | White woman | Face | [Sheet](feature_2361.jpg) |
| 509 | White man | Hair | [Sheet](feature_509.jpg) |

Nine features use the archived fine-tuned mid.0 intervention images. Feature 509 was generated for the White man prompt group with the same fine-tuned mid.0 SAE and sweep runner. Cached masks were reused where available, and the pinned parser scored missing masks. Region overlays are exploratory and can mislabel fabric, jewelry, or hairline boundaries.

[Per-tile mask counts](mask_counts.csv) · [Parser checkpoint hashes](parser_provenance.json)
