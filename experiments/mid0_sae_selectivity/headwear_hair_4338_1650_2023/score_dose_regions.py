"""Build paired region areas using archived FaceParsing scores and missing class maps."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from render_peak_categories import ARCHIVE, CLASSES, FEATURES, OUT, helpers, predict, region

ROOT = OUT.parent
DEST = ROOT / "dose_response"
TARGETS = {f: names for f, (_, names) in FEATURES.items() if f != 4554}
FOREHEAD_ALPHAS = {-7, 0, 1, 7}
ADDITIVE_LABELS = {"fixed_10", "fixed_20", "fixed_50"}


def main():
    corrected = ARCHIVE.parent / "advisor_audit_20261118_190242_238263/all_features/results/per_image_scores.csv"
    with corrected.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if int(row["feature_id"]) in TARGETS]
    by_id = {r["condition_id"]: r for r in rows}
    settings = json.loads((ARCHIVE / "config/experiment_config.json").read_text())
    for path, expected in zip(settings["checkpoint_paths"], settings["checkpoint_hashes"], strict=True):
        checksum = hashlib.sha256()
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
        if checksum.hexdigest() != expected:
            raise ValueError(f"Parser checkpoint mismatch: {path}")
    device = torch.device("cuda")
    model = helpers.load_model(Path(settings["parser_repo"]), device)
    saved_maps = {r["asset_id"]: r["probabilities_path"] for r in rows if r["probabilities_path"]}
    area_cache = {}

    def area(row, name):
        def count(label):
            return int(row[f"class_{label}_pixels"])

        if name in CLASSES and row.get("class_0_pixels"):
            return count(CLASSES[name])
        if name == "face":
            return sum(count(i) for i in range(1, 12))
        key = (row["asset_id"], name)
        if key not in area_cache:
            if row["asset_id"] in saved_maps:
                with np.load(ARCHIVE / saved_maps[row["asset_id"]], allow_pickle=False) as data:
                    mask = data["class_map"]
            else:
                with Image.open(ARCHIVE / row["image_path"]) as image:
                    mask, _, _ = predict(model, image.convert("RGB"), device)
            if name == "forehead" and not (np.any(mask == 5) and np.any(mask == 6)):
                area_cache[key] = None
            else:
                area_cache[key] = int(region(mask, name).sum())
        return area_cache[key]

    def pair(row, base, name):
        edited, original = area(row, name), area(base, name)
        if name == "beard":
            pre_den = int(base["parser_face_pixels"])
            post_den = int(row["parser_face_pixels"])
            present = pre_den > 0 and original / pre_den >= .01
        else:
            pre_den = post_den = 512**2
            present = original is not None and original >= 512
        delta = (100 * (edited / post_den - original / pre_den)
                 if edited is not None and original is not None and pre_den and post_den else None)
        return dict(feature=row["feature_id"], region=name, group=row["prompt_group"],
                    seed=row["seed"], method=row["method"], alpha=row["multiplier"],
                    beta=row.get("additive_offset", ""), applied_l2=row["applied_l2"],
                    area_delta_pp=delta, baseline_present=present,
                    baseline_region_pixels=original, edited_region_pixels=edited)

    output = []
    for row in rows:
        feature = int(row["feature_id"])
        if row["method"] == "baseline" or (row["method"] == "additive"
                                             and row["strength_label"] not in ADDITIVE_LABELS):
            continue
        base = by_id[row["control_condition_id"]]
        for name in TARGETS[feature]:
            if (name == "forehead" and row["method"] == "multiplicative"
                    and float(row["multiplier"]) not in FOREHEAD_ALPHAS):
                continue
            output.append(pair(row, base, name))
    print(f"Scored {len(output)} archived region pairs", flush=True)
    for seed in (30, 35, 39):
        source = ROOT / f"category_source_509_{seed}"
        with (source / "metrics.csv").open(newline="") as stream:
            additional = []
            for row in csv.DictReader(stream):
                alpha = int(row["alpha"])
                suffix = f"m{-alpha}" if alpha < 0 else f"p{alpha}"
                group = row["group"]
                image = source / f"images/{group}/seed{seed:03d}_alpha_{suffix}.png"
                additional.append(dict(feature_id=509, method="multiplicative", prompt_group=group,
                                       seed=seed, multiplier=alpha, applied_l2=row["delta_fro_applied"],
                                       asset_id=hashlib.sha256(image.read_bytes()).hexdigest(),
                                       image_path=str(image.resolve())))
        controls = {row["prompt_group"]: row for row in additional if row["multiplier"] == 1}
        if len(controls) != 12 or len(additional) != 48:
            raise ValueError(f"Unexpected feature 509 coverage for seed {seed}")
        output.extend(pair(row, controls[row["prompt_group"]], "hair") for row in additional)

    with gzip.open(DEST / "paired_region_scores.csv.gz", "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(f"Wrote {len(output)} paired rows", flush=True)


if __name__ == "__main__":
    main()
