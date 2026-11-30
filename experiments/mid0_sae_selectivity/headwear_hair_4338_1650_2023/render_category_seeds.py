"""Render one 12-category sheet per feature for a specified evaluation seed."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from PIL import Image, ImageChops, ImageDraw
from render_peak_categories import (
    ALPHAS, ARCHIVE, COLORS, FEATURES, OUT, SEEDS, helpers, predict, region,
)

ROOT = OUT.parent
RACES = ("black", "white", "east_asian", "middle_eastern", "indian", "hispanic")
GROUPS = tuple(f"{race}_{gender}" for race in RACES for gender in ("man", "woman"))
COLOR_NAMES = dict(hair="blue", beard="magenta", headwear="orange", facewear="red",
                   forehead="green", face="green")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=SEEDS)
    seed = parser.parse_args().seed
    out = ROOT / "category_galleries" / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    settings = json.loads((ARCHIVE / "config/experiment_config.json").read_text())
    for path, digest in zip(settings["checkpoint_paths"], settings["checkpoint_hashes"], strict=True):
        with open(path, "rb") as stream:
            checksum = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
            if checksum.hexdigest() != digest:
                raise ValueError(f"Checkpoint mismatch: {path}")
    device = torch.device("cuda")
    model = helpers.load_model(Path(settings["parser_repo"]), device)
    rows, maps = {}, {}
    with (ARCHIVE / "results/per_image_scores.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["probabilities_path"]:
                maps[row["asset_id"]] = ARCHIVE / row["probabilities_path"]
            if row["method"] == "multiplicative" and int(row["seed"]) == seed:
                key = (int(row["feature_id"]), row["prompt_group"], float(row["multiplier"]))
                if key[0] in FEATURES and key[2] in ALPHAS:
                    rows[key] = row
    cache, counts = {}, []
    for feature, (_, targets) in FEATURES.items():
        tile, margin, header = 224, 122, 60
        sheet = Image.new("RGB", (margin + tile * len(GROUPS), header + 2 * tile * len(ALPHAS)), "white")
        draw = ImageDraw.Draw(sheet)
        legend = " | ".join(f"{name} {COLOR_NAMES[name]}" for name in targets)
        draw.text((8, 8), f"mid.0 feature {feature} | seed {seed} | {legend}", fill="black")
        for col, group in enumerate(GROUPS):
            x = margin + col * tile
            draw.text((x + 5, 39), group.replace("_", " ").title(), fill="black")
            for pair, alpha in enumerate(ALPHAS):
                y = header + pair * 2 * tile
                reference = rows[(4228, group, 1)]
                if feature == 509:
                    suffix = f"m{-alpha}" if alpha < 0 else f"p{alpha}"
                    path = ROOT / f"category_source_509_{seed}/images/{group}/seed{seed:03d}_alpha_{suffix}.png"
                    asset = hashlib.sha256(path.read_bytes()).hexdigest()
                else:
                    row = rows[feature, group, alpha]
                    path, asset = ARCHIVE / row["image_path"], row["asset_id"]
                with Image.open(path) as source:
                    rgb = source.convert("RGB")
                if feature == 509 and alpha == 1:
                    with Image.open(ARCHIVE / reference["image_path"]) as control:
                        if ImageChops.difference(rgb, control.convert("RGB")).getbbox():
                            raise ValueError(f"Feature 509 control mismatch for {group}, seed {seed}")
                    asset = reference["asset_id"]
                if asset not in cache:
                    if asset in maps:
                        with np.load(maps[asset], allow_pickle=False) as data:
                            cache[asset] = (data["class_map"], "archived")
                    else:
                        mask, _, _ = predict(model, rgb, device)
                        cache[asset] = (mask, "rescored")
                mask, origin = cache[asset]
                if mask.shape != (512, 512):
                    raise ValueError(f"Unexpected parser mask shape for {feature}, {group}, {alpha}")
                pixels = np.array(rgb)
                for name in targets:
                    selected = region(mask, name)
                    pixels[selected] = (0.5 * pixels[selected] + 0.5 * np.array(COLORS[name])).astype(np.uint8)
                    counts.append(dict(feature=feature, group=group, seed=seed, alpha=alpha,
                                       region=name, pixels=int(selected.sum()), mask_source=origin))
                sheet.paste(rgb.resize((tile, tile), Image.Resampling.LANCZOS), (x, y))
                sheet.paste(Image.fromarray(pixels).resize((tile, tile), Image.Resampling.LANCZOS), (x, y + tile))
                if col == 0:
                    draw.text((7, y + 10), f"alpha {alpha:+d} | image", fill="black")
                    draw.text((7, y + tile + 10), f"alpha {alpha:+d} | overlay", fill="black")
        sheet.save(out / f"feature_{feature}.jpg", quality=91)
        print(f"Rendered feature {feature}, seed {seed}", flush=True)
    with (out / "mask_counts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(counts[0]))
        writer.writeheader()
        writer.writerows(counts)
    (out / "feature_509_generation.json").write_text(
        (ROOT / f"category_source_509_{seed}/settings.json").read_text()
    )
    links = [f"- [Feature {feature}](feature_{feature}.jpg)" for feature in FEATURES]
    (out / "README.md").write_text(f"# Seed {seed} · all 12 prompt categories\n\n"
                                  + "\n".join(links) + "\n\n[Mask counts](mask_counts.csv)\n")


if __name__ == "__main__":
    main()
