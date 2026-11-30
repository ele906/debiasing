# mid.0 feature overlays across all 12 prompt categories

Open a seed gallery and select a feature. Each sheet has one column per prompt category. Read down for the raw portrait immediately followed by its corresponding overlay at each multiplier, −7, 0, +1, and +7. The +1 rows provide the control.

- [Seed 30](seed_30/README.md)
- [Seed 35](seed_35/README.md)
- [Seed 39](seed_39/README.md)

The ten features, region definitions, and colors follow the [peak-category galleries](../peak_categories/README.md). The original DINOv3 ViT-B/16 FaceParsing checkpoints were verified against the [archived SHA-256 hashes](../peak_categories/parser_provenance.json). The renderer reused available class maps and rescored missing maps with those checkpoints. The green forehead overlay is a geometric proxy based on parsed skin and brows. Blue marks visible scalp hair and does not measure curl pattern.

Feature 509 was generated with the same fine-tuned mid.0 SAE for these prompt groups and seeds. Its +1 control was checked against the archived control for each column.
