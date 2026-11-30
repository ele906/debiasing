"""Score the down.2.1 pilot with the pinned mid.0 FaceParsing pipeline."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageChops, ImageDraw

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
MID = ROOT / "experiments/mid0_sae_selectivity"
ARCHIVE = MID / "beard_all_features_20261117_021807_655293"
sys.path.insert(0, str(ARCHIVE / "config/code"))
from infer import helpers, predict

SEEDS = (30, 35, 39)
ALPHAS = (-7, 0, 1, 7)
GROUPS = tuple(f"{race}_{gender}" for race in
               ("black", "white", "east_asian", "middle_eastern", "indian", "hispanic")
               for gender in ("man", "woman"))
TARGETS = {138: ("facewear", "headwear"), 527: ("hair",),
           1759: ("hair", "beard", "headwear", "facewear", "face"),
           2527: ("beard", "chin"), 452: ("beard",)}
LABELS = dict(hair=13, beard=14, headwear=17, facewear=18)
COLORS = dict(hair=(35, 180, 245), beard=(205, 65, 215), headwear=(251, 142, 37),
              facewear=(245, 75, 65), chin=(70, 235, 120), face=(70, 235, 120))
COLOR_NAMES = dict(hair="blue", beard="magenta", headwear="orange", facewear="red",
                   chin="green", face="green")
CHECKPOINT_HASH = "4622aa020e9e14fd75d4494f5b9c5b36cee7f0009feba3b7eb07b046c3216b39"


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def mask_region(mask, name):
    if name in LABELS:
        return mask == LABELS[name]
    if name == "face":
        return np.isin(mask, range(1, 12))
    ys, xs = np.where(mask == 11)
    if not len(xs):
        return None
    y, x = np.ogrid[:mask.shape[0], :mask.shape[1]]
    half_width = max(int(xs.max() - xs.min()), 1)
    return ((mask == 1) & (y > ys.max()) & (np.abs(x - np.median(xs)) <= half_width))


def slug(alpha):
    return f"m{-alpha}" if alpha < 0 else f"p{alpha}"


def main():
    out = RUN / "report"
    out.mkdir(exist_ok=True)
    mask_dir = RUN / "class_maps"
    mask_dir.mkdir(exist_ok=True)
    settings = json.loads((ARCHIVE / "config/experiment_config.json").read_text())
    for path, expected in zip(settings["checkpoint_paths"], settings["checkpoint_hashes"], strict=True):
        if digest(path) != expected:
            raise ValueError(f"Parser checkpoint changed: {path}")
    if digest(ROOT / "sae-training/runs/face_sae_020/sae/state_dict.pth") != CHECKPOINT_HASH:
        raise ValueError("Unexpected down.2.1 SAE checkpoint")
    device = torch.device("cuda")
    model = helpers.load_model(Path(settings["parser_repo"]), device)
    archive_mid = ROOT / "layers/runs/mid0_sae_face_001/interventions"
    records = []
    for feature, targets in TARGETS.items():
        shard = RUN / "sweeps" / f"feature_{feature}"
        sweep_settings = json.loads((shard / "settings.json").read_text())
        if (sweep_settings["sae_weights_sha256"] != CHECKPOINT_HASH
                or sweep_settings["block"] != "unet.down_blocks.2.attentions.1"):
            raise ValueError(f"Unexpected generation checkpoint for feature {feature}")
        with (shard / "metrics.csv").open(newline="") as stream:
            metrics = {(row["group"], int(row["seed"]), int(row["alpha"])): row
                       for row in csv.DictReader(stream)}
        expected = {(group, seed, alpha) for group in GROUPS for seed in SEEDS for alpha in ALPHAS}
        if set(metrics) != expected:
            raise ValueError(f"Unexpected conditions for {feature}")
        for seed in SEEDS:
            tile, margin, header = 200, 120, 60
            sheet = Image.new("RGB", (margin + tile * len(GROUPS), header + 2 * tile * len(ALPHAS)), "white")
            draw = ImageDraw.Draw(sheet)
            legend = " | ".join(f"{name} {COLOR_NAMES[name]}" for name in targets)
            draw.text((8, 8), f"down.2.1 feature {feature} | seed {seed} | {legend}", fill="black")
            for column, group in enumerate(GROUPS):
                x = margin + column * tile
                draw.text((x + 5, 39), group.replace("_", " ").title(), fill="black")
                images = {}
                for alpha in ALPHAS:
                    path = shard / "images" / group / f"seed{seed:03d}_alpha_{slug(alpha)}.png"
                    with Image.open(path) as source:
                        rgb = source.convert("RGB")
                    key = digest(path)
                    cache = mask_dir / f"{key}.png"
                    if cache.is_file():
                        with Image.open(cache) as source:
                            mask = np.array(source)
                    else:
                        mask, _, _ = predict(model, rgb, device)
                        temp = cache.with_suffix(".tmp.png")
                        Image.fromarray(mask).save(temp)
                        temp.replace(cache)
                    images[alpha] = (rgb, mask, key)
                base_image, base_mask, _ = images[1]
                mid_run = "stability_top10_4243081" if seed == 30 else "stability_extra15_4243220"
                mid_control = archive_mid / mid_run / "feature_4228/images" / group / f"seed{seed:03d}_alpha_p1.png"
                with Image.open(mid_control) as reference:
                    if ImageChops.difference(base_image, reference.convert("RGB")).getbbox() is not None:
                        raise ValueError(f"Control mismatch: {feature}, {group}, seed {seed}")
                for pair, alpha in enumerate(ALPHAS):
                    rgb, mask, key = images[alpha]
                    metric = metrics[group, seed, alpha]
                    applied = float(metric["delta_fro_applied"])
                    if alpha == 1 or float(metric["pre_mean_activation"]) == 0:
                        if applied or ImageChops.difference(rgb, base_image).getbbox() is not None:
                            raise ValueError(f"No-op mismatch: {feature}, {group}, {seed}, {alpha}")
                    y = header + pair * tile * 2
                    pixels = np.array(rgb)
                    for name in targets:
                        selected, original = mask_region(mask, name), mask_region(base_mask, name)
                        if selected is not None:
                            pixels[selected] = (0.5 * pixels[selected] + 0.5 * np.array(COLORS[name])).astype(np.uint8)
                        edited = int(selected.sum()) if selected is not None else None
                        baseline = int(original.sum()) if original is not None else None
                        change = 100 * (edited - baseline) / 512**2 if None not in (edited, baseline) else None
                        beard_face_delta = None
                        if name == "beard":
                            facial = [*range(1, 12), 14]
                            denominator = int(np.isin(mask, facial).sum())
                            baseline_denominator = int(np.isin(base_mask, facial).sum())
                            if denominator and baseline_denominator:
                                beard_face_delta = 100 * (edited / denominator - baseline / baseline_denominator)
                        records.append(dict(feature=feature, region=name, group=group, seed=seed, alpha=alpha,
                                            applied_l2=applied, baseline_pixels=baseline, edited_pixels=edited,
                                            delta_image_pp=change, delta_beard_face_pp=beard_face_delta,
                                            image_sha256=key))
                    sheet.paste(rgb.resize((tile, tile), Image.Resampling.LANCZOS), (x, y))
                    sheet.paste(Image.fromarray(pixels).resize((tile, tile), Image.Resampling.LANCZOS),
                                (x, y + tile))
                    if column == 0:
                        draw.text((7, y + 10), f"alpha {alpha:+d} | image", fill="black")
                        draw.text((7, y + tile + 10), f"alpha {alpha:+d} | overlay", fill="black")
            sheet.save(out / f"feature_{feature}_seed{seed}.jpg", quality=90)
        print(f"Completed feature {feature}", flush=True)
    with (out / "paired_regions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (out / "provenance.json").write_text(json.dumps({
        "layer": "unet.down_blocks.2.attentions.1", "sae_sha256": CHECKPOINT_HASH,
        "parser_checkpoint_hashes": settings["checkpoint_hashes"], "seeds": SEEDS, "alphas": ALPHAS,
        "matched_mid0_alpha1": True,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
