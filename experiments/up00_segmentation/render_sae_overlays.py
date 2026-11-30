"""Render saved fine-tuned SAE activation maps over the segmentation-pilot images."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageDraw

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
REPORT = RUN / "report"
SEEDS = (30, 35, 39)
ALPHAS = (-7, 0, 1, 7)
GROUPS = tuple(f"{race}_{gender}" for race in
               ("black", "white", "east_asian", "middle_eastern", "indian", "hispanic")
               for gender in ("man", "woman"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def feature_maps(feature, expected_checkpoint):
    if feature == 3743:
        shard = RUN / "sweeps" / f"feature_{feature}"
        settings = json.loads((shard / "settings.json").read_text())
        if settings["sae_weights_sha256"] != expected_checkpoint:
            raise ValueError("Feature 3743 checkpoint mismatch")
        with np.load(shard / "activation_maps.npz", allow_pickle=False) as arrays:
            for index, key in enumerate(arrays["map_keys"]):
                group, seed = key.split("|")
                seed = int(seed)
                for alpha_index, multiplier in enumerate(arrays["multipliers"]):
                    alpha = int(multiplier)
                    label = f"m{-alpha}" if alpha < 0 else f"p{alpha}"
                    path = shard / "images" / group / f"seed{seed:03d}_alpha_{label}.png"
                    grid = arrays["pre_maps"][index] if alpha == 1 else arrays["post_reencoded_maps"][index, alpha_index]
                    yield (group, seed, alpha), (path, grid)
        return

    source = ROOT / "up000_sae"
    for mode, seeds in (("full", {30}), ("extension", {35, 39})):
        shard = source / mode / f"feature_{feature}"
        settings = json.loads((shard / "provenance.json").read_text())
        if settings["checkpoint_sha256"] != expected_checkpoint:
            raise ValueError(f"Checkpoint mismatch for feature {feature}, {mode}")
        with (shard / "manifest.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                seed, alpha = int(row["seed"]), int(row["alpha"])
                if seed not in seeds or alpha not in ALPHAS:
                    continue
                path = source / row["image"]
                maps = path.with_suffix(".npz")
                if digest(maps) != row["maps_sha256"]:
                    raise ValueError(f"Activation map hash mismatch: {maps}")
                with np.load(maps, allow_pickle=False) as arrays:
                    grid = arrays["pre" if alpha == 1 else "post"]
                yield (row["group"], seed, alpha), (path, grid)


def overlay(image, grid, scale):
    normalized = np.clip(grid / max(scale, 1e-12), 0, 1)
    colors = (colormaps["jet"](normalized)[..., :3] * 255).astype(np.uint8)
    heat = Image.fromarray(colors).resize(image.size, Image.Resampling.NEAREST)
    transparency = Image.fromarray(((grid > 0) * 145).astype(np.uint8)).resize(
        image.size, Image.Resampling.NEAREST)
    return Image.composite(heat, image, transparency)


def main():
    output = REPORT / "sae_overlays"
    output.mkdir(exist_ok=True)
    provenance = json.loads((REPORT / "provenance.json").read_text())
    with (REPORT / "paired_regions.csv").open(newline="") as stream:
        hashes = {(int(row["feature"]), row["group"], int(row["seed"]), int(row["alpha"])):
                  row["image_sha256"] for row in csv.DictReader(stream)}
    features = sorted({key[0] for key in hashes})
    scales = {}
    for feature in features:
        maps = dict(feature_maps(feature, provenance["sae_sha256"]))
        expected = {(group, seed, alpha) for group in GROUPS for seed in SEEDS for alpha in ALPHAS}
        if set(maps) != expected:
            raise ValueError(f"Incomplete SAE maps for feature {feature}")
        for key, (path, grid) in maps.items():
            if grid.shape != (16, 16) or not np.isfinite(grid).all() or np.any(grid < 0):
                raise ValueError(f"Invalid SAE grid: {feature}, {key}")
            if digest(path) != hashes[feature, *key]:
                raise ValueError(f"Image changed since parsing: {path}")
        scale = max(float(grid.max()) for _, grid in maps.values())
        scales[feature] = scale
        for seed in SEEDS:
            tile, margin, header = 200, 120, 60
            sheet = Image.new("RGB", (margin + tile * len(GROUPS), header + 2 * tile * len(ALPHAS)), "white")
            draw = ImageDraw.Draw(sheet)
            scale_label = f"JET scale 0 to {scale:.3g}" if scale else "Feature inactive in every tile"
            draw.text((8, 8), f"up.0.0 feature {feature} | seed {seed} | Fine-tuned SAE | {scale_label}", fill="black")
            for column, group in enumerate(GROUPS):
                x = margin + column * tile
                draw.text((x + 5, 39), group.replace("_", " ").title(), fill="black")
                for pair, alpha in enumerate(ALPHAS):
                    y = header + pair * tile * 2
                    path, grid = maps[group, seed, alpha]
                    with Image.open(path) as original:
                        image = original.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
                    sheet.paste(image, (x, y))
                    sheet.paste(overlay(image, grid, scale), (x, y + tile))
                    if column == 0:
                        draw.text((7, y + 10), f"alpha {alpha:+d} | image", fill="black")
                        draw.text((7, y + tile + 10), f"alpha {alpha:+d} | SAE", fill="black")
            sheet.save(output / f"feature_{feature}_seed{seed}.jpg", quality=90)

    (output / "settings.json").write_text(json.dumps({
        "sae_sha256": provenance["sae_sha256"], "seeds": SEEDS, "alphas": ALPHAS,
        "feature_maxima": scales,
    }, indent=2) + "\n")
    lines = [
        "# Fine-tuned up.0.0 SAE overlays", "",
        "These galleries use the same images as the [segmentation report](../README.md). "
        "At α=+1, JET shows the original SAE feature activation. For an edit, JET shows the activation "
        "obtained by re-encoding the edited UNet residual with the fine-tuned SAE. Each feature uses one "
        "color scale across every seed, prompt group, and multiplier. Zero-activation cells are transparent.", "",
        "SAE overlays show where the selected feature is active on the 16×16 grid. "
        "The paired segmentation scatterplots use the separate DINOv3 FaceParsing masks to measure changes in visible attributes.", "",
        "| Feature | Seed 30 | Seed 35 | Seed 39 |", "| ---: | --- | --- | --- |",
    ]
    for feature in features:
        links = [f"[Gallery](feature_{feature}_seed{seed}.jpg)" for seed in SEEDS]
        lines.append(f"| {feature} | " + " | ".join(links) + " |")
    lines.extend(["", "[Color scales and checkpoint hash](settings.json)"])
    (output / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
