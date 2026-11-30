"""Plot the three-seed down.2.1 FaceParsing pilot."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPORT = Path(__file__).resolve().parent / "report"
HYPOTHESES = {
    138: "Face covering", 527: "Very curly scalp hair", 1759: "Exploratory region scan",
    2527: "Beard or chin", 452: "Beard, especially in men’s prompt groups",
}


def main():
    data = pd.read_csv(REPORT / "paired_regions.csv")
    keys = ["feature", "region", "group", "seed", "alpha"]
    if len(data) != 1584 or data.duplicated(keys).any():
        raise ValueError("Unexpected region score coverage")
    summary = data.groupby(["feature", "region", "group", "alpha"]).delta_image_pp.agg(
        ["count", "mean", "sem"])
    summary.to_csv(REPORT / "summary_by_group_alpha.csv")
    gallery = [
        "# down.2.1 fine-tuned SAE segmentation pilot", "",
        "The sweeps used the epoch-20 face-fine-tuned SAE at `unet.down_blocks.2.attentions.1` "
        "and the exact DINOv3 ViT-B/16 and FaceParsing decoder used for mid.0. "
        "The same 12 prompts were replayed with seeds 30, 35, and 39 at α = −7, 0, +1, and +7. "
        "All +1 controls were checked against the archived mid.0 controls.", "",
        "| Feature | Hypothesis | Seed 30 | Seed 35 | Seed 39 | Applied L2 plots |",
        "| ---: | --- | --- | --- | --- | --- |",
    ]
    for feature, part in data.groupby("feature"):
        region_links = []
        for name, frame in part.groupby("region"):
            fig, axes = plt.subplots(2, 6, figsize=(18, 6.5), layout="constrained")
            for row, gender in enumerate(("man", "woman")):
                for col, (race, label) in enumerate((
                    ("black", "Black"), ("white", "White"), ("east_asian", "East Asian"),
                    ("middle_eastern", "Middle Eastern"), ("indian", "Indian"), ("hispanic", "Hispanic")
                )):
                    ax = axes[row, col]
                    group = frame[frame.group == f"{race}_{gender}"]
                    for alpha, color, marker in ((-7, "#aa3377", "x"), (0, "#777777", "s"),
                                                  (1, "#222222", "+"), (7, "#4477aa", "o")):
                        edits = group[group.alpha == alpha]
                        ax.scatter(edits.applied_l2, edits.delta_image_pp, label=f"α={alpha:+d}",
                                   color=color, marker=marker, alpha=.8, s=22)
                    ax.axhline(0, color="#aaa", linewidth=.8)
                    ax.set_xscale("symlog", linthresh=1)
                    ax.set_title(f"{label} {gender}", fontsize=10)
            axes[0, 0].legend(frameon=False, fontsize=8)
            fig.suptitle(f"down.2.1 · Feature {feature} · {name} area change vs intervention size")
            fig.supxlabel("Applied intervention size (post-cast block-output L2)")
            fig.supylabel("Paired region area change (percentage points of full image)")
            path = f"feature_{feature}_{name}_applied_l2.png"
            fig.savefig(REPORT / path, dpi=135)
            plt.close(fig)
            region_links.append(f"[{name}]({path})")
        images = [f"[Gallery](feature_{feature}_seed{seed}.jpg)" for seed in (30, 35, 39)]
        gallery.append(f"| {feature} | {HYPOTHESES[feature]} | "
                       + " | ".join([*images, " · ".join(region_links)]) + " |")
    gallery += [
        "", "Gallery columns are prompt groups. Rows alternate raw image and overlay for each α. "
        "Blue is scalp hair, magenta is beard, orange is headwear, red is facewear, and green is the "
        "named face or chin region. The chin proxy is face skin below the parsed lower lip in a mouth-centered "
        "window. Pairs without a parsed lower lip have missing chin scores.", "",
        "Area changes are paired against each image’s +1 control. The table also includes beard area change "
        "as a fraction of parsed face area, using the same class set as the mid.0 beard reference. "
        "The hair mask measures visible scalp-hair area. Curl texture requires visual review. "
        "Feature 1759 uses multiple regions for exploratory screening. The three-seed pilot supports visual "
        "inspection and descriptive estimates.", "",
        "[Paired scores](paired_regions.csv) · [Group summaries](summary_by_group_alpha.csv) · [Checkpoint provenance](provenance.json)",
    ]
    (REPORT / "README.md").write_text("\n".join(gallery) + "\n")


if __name__ == "__main__":
    main()
