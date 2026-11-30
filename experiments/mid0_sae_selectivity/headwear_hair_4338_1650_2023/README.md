# mid.0 hair and headwear review

Paired DINOv3-backed FaceParsing predictions for features 4338, 1650, and 2023, across 12 prompt groups, evaluation seeds 30–49, and α = −7, 0, +1, and +7. Each edit is compared with its α=+1 control. Area changes are in percentage points of the full 512×512 image. The baseline-present subset requires at least 512 baseline pixels of the relevant class.

The gallery shows seeds 30, 35, and 39. Blue marks predicted hair and orange marks predicted headwear. Some archived cases have class counts but lack a saved class map. The sheets mark those overlays as unavailable.

| Feature | Review sheets | Main observation |
|---|---|---|
| 4338 | [Indian man](4338_indian_man.jpg) · [East Asian man](4338_east_asian_man.jpg) | At α=+7, predicted headwear fell in 20/20 Indian man prompt samples. The mean change was −6.48 points. One example shows retained turban fabric labeled as hair. |
| 2023 | [Middle Eastern woman](2023_middle_eastern_woman.jpg) · [Indian man](2023_indian_man.jpg) | At α=−7, predicted headwear fell in 16/20 and 19/20 samples, respectively. Examples show changes in scarf drape or coverage. |
| 1650 | [Black woman](1650_black_woman.jpg) · [Middle Eastern woman](1650_middle_eastern_woman.jpg) | One Black woman prompt example gains a visible headband at α=−7. The parser also labels some hoop earrings as headwear. |

These are exploratory parser measurements and visual examples. The sheets support review of coverage and shape changes.

[Paired results](paired.csv) · [Group summaries](summary.csv)

[Peak-group galleries for all ten features](peak_categories/README.md)

[All 12 prompt categories for seeds 30, 35, and 39](category_galleries/README.md)

[Region area dose responses and applied-L2 scatterplots](dose_response/README.md)
