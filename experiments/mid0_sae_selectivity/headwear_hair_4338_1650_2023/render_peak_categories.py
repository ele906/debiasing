"""Render peak-group galleries with feature-specific FaceParsing overlays."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent / "peak_categories"
ARCHIVE = OUT.parents[1] / "beard_all_features_20261117_021807_655293"
sys.path.insert(0, str(ARCHIVE / "config/code"))
from infer import predict, helpers

SEEDS = (30, 35, 39)
ALPHAS = (-7, 0, 1, 7)
FEATURES = {
    4228: ("middle_eastern_man", ("beard",)),
    1650: ("black_woman", ("hair", "facewear")),
    4554: ("white_woman", ("hair",)),
    4586: ("white_woman", ("hair",)),
    5094: ("white_woman", ("forehead",)),
    1074: ("white_woman", ("hair",)),
    2023: ("middle_eastern_man", ("forehead", "headwear")),
    4338: ("white_man", ("forehead", "headwear")),
    2361: ("white_woman", ("face",)),
    509: ("white_man", ("hair",)),
}
COLORS = {
    "hair": (35, 180, 245), "beard": (205, 65, 215),
    "headwear": (251, 142, 37), "facewear": (243, 85, 70),
    "forehead": (70, 235, 120), "face": (70, 235, 120),
}
CLASSES = {"hair": 13, "beard": 14, "headwear": 17, "facewear": 18}


def region(mask, name):
    if name in CLASSES:
        return mask == CLASSES[name]
    if name == "face":
        return np.isin(mask, range(1, 12))
    ys, xs = np.where(np.isin(mask, (5, 6)))
    if not len(ys) or not (np.any(mask == 5) and np.any(mask == 6)):
        return np.zeros_like(mask, dtype=bool)
    height, width = mask.shape
    y, x = np.ogrid[:height, :width]
    padding = (xs.max() - xs.min()) * 0.2
    return ((mask == 1) & (y < np.median(ys)) &
            (x >= xs.min() - padding) & (x <= xs.max() + padding))


def main():
    OUT.mkdir(exist_ok=True)
    settings = json.loads((ARCHIVE / "config/experiment_config.json").read_text())
    for path, digest in zip(settings["checkpoint_paths"], settings["checkpoint_hashes"], strict=True):
        with open(path, "rb") as stream:
            checksum = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
        if checksum.hexdigest() != digest:
            raise ValueError(f"Checkpoint mismatch: {path}")
    model = helpers.load_model(Path(settings["parser_repo"]), torch.device("cuda"))
    rows, paths = {}, {}
    with (ARCHIVE / "results/per_image_scores.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["probabilities_path"]:
                paths[row["asset_id"]] = ARCHIVE / row["probabilities_path"]
            if row["method"] != "multiplicative":
                continue
            feature = int(row["feature_id"])
            seed, alpha = int(row["seed"]), float(row["multiplier"])
            if feature in FEATURES and row["prompt_group"] == FEATURES[feature][0] and seed in SEEDS and alpha in ALPHAS:
                rows[feature, seed, int(alpha)] = (ARCHIVE / row["image_path"], row["asset_id"])

    counts = []
    for feature, (group, targets) in FEATURES.items():
        tile, left, header = 205, 108, 55
        sheet = Image.new("RGB", (left + tile * len(SEEDS), header + 2 * tile * len(ALPHAS)), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((8, 6), f"mid.0 feature {feature} | {group.replace('_', ' ')}", fill="black")
        draw.text((8, 21), " | ".join(f"{name}: {color}" for name, color in zip(
            targets, [dict(hair="blue", beard="magenta", headwear="orange", facewear="red", forehead="green", face="green")[n] for n in targets]
        )), fill="black")
        for col, seed in enumerate(SEEDS):
            x = left + col * tile
            draw.text((x + 3, 38), f"Seed {seed}", fill="black")
            for pair, alpha in enumerate(ALPHAS):
                y = header + pair * 2 * tile
                if feature == 509:
                    suffix = f"m{-alpha}" if alpha < 0 else f"p{alpha}"
                    path = OUT.parent / "peak_source_509" / "images" / group / f"seed{seed:03d}_alpha_{suffix}.png"
                    asset = ""
                else:
                    path, asset = rows[feature, seed, alpha]
                with Image.open(path) as source:
                    rgb = source.convert("RGB")
                if asset in paths:
                    with np.load(paths[asset], allow_pickle=False) as data:
                        mask = data["class_map"]
                    origin = "archived"
                else:
                    mask, _, _ = predict(model, rgb, torch.device("cuda"))
                    origin = "rescored"
                pixels = np.asarray(rgb).copy()
                for name in targets:
                    selected = region(mask, name)
                    pixels[selected] = (0.5 * pixels[selected] + 0.5 * np.array(COLORS[name])).astype(np.uint8)
                    counts.append(dict(feature=feature, group=group, seed=seed, alpha=alpha,
                                       region=name, pixels=int(selected.sum()), mask_source=origin))
                sheet.paste(rgb.resize((tile, tile), Image.Resampling.LANCZOS), (x, y))
                sheet.paste(Image.fromarray(pixels).resize((tile, tile), Image.Resampling.LANCZOS), (x, y + tile))
                if col == 0:
                    draw.text((6, y + 8), f"alpha {alpha:+d} | image", fill="black")
                    draw.text((6, y + tile + 8), f"alpha {alpha:+d} | overlay", fill="black")
        sheet.save(OUT / f"feature_{feature}.jpg", quality=91)
        print(f"Rendered {feature}", flush=True)
    with (OUT / "mask_counts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(counts[0]))
        writer.writeheader()
        writer.writerows(counts)
    (OUT / "parser_provenance.json").write_text(json.dumps(
        {key: settings[key] for key in ("checkpoint_paths", "checkpoint_hashes")}, indent=2) + "\n")


if __name__ == "__main__":
    main()
