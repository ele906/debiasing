"""Plot the three-seed up.0.0 FaceParsing pilot."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPORT = Path(__file__).resolve().parent / "report"
HYPOTHESES = {
    1088: "Beard or chin", 4099: "Forehead or head covering", 2261: "Head covering",
    4303: "Very curly scalp hair", 4063: "Scalp hair in White prompt groups", 3743: "Beard",
}


def main():
    data = pd.read_csv(REPORT / "paired_regions.csv")
    keys = ["feature", "region", "group", "seed", "alpha"]
    if len(data) != 1152 or data.duplicated(keys).any():
        raise ValueError("Unexpected region score coverage")
    summary = data.groupby(["feature", "region", "group", "alpha"]).delta_image_pp.agg(
        ["count", "mean", "sem"])
    summary.to_csv(REPORT / "summary_by_group_alpha.csv")
    gallery = [
        "# up.0.0 fine-tuned SAE segmentation pilot", "",
        "The sweeps used the epoch-20 face-fine-tuned SAE at `unet.up_blocks.0.attentions.0` "
        "and the exact DINOv3 ViT-B/16 and FaceParsing decoder used for mid.0. "
        "The same 12 prompts were replayed with seeds 30, 35, and 39 at α = −7, 0, +1, and +7. "
        "All +1 controls were checked against the archived mid.0 controls. Five features reuse the saved up.0.0 sweeps. Feature 3743 was newly replayed with the same fine-tuned SAE.", "",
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
            fig.suptitle(f"up.0.0 · Feature {feature} · {name} area change vs intervention size")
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
        "named forehead or chin region. The forehead proxy restricts parsed face skin to a padded eyebrow span above median brow height. The chin proxy is face skin below the parsed lower lip in a mouth-centered "
        "window. Pairs without a parsed lower lip have missing chin scores.", "",
        "Area changes are paired against each image’s +1 control. The table also includes beard area change "
        "as a fraction of parsed face area, using the same class set as the mid.0 beard reference. "
        "The hair mask measures visible scalp-hair area. Curl texture requires visual review. "
        "The three-seed pilot supports visual "
        "inspection and descriptive estimates.", "",
        "[Paired scores](paired_regions.csv) · [Group summaries](summary_by_group_alpha.csv) · [Checkpoint provenance](provenance.json)",
    ]
    (REPORT / "README.md").write_text("\n".join(gallery) + "\n")


if __name__ == "__main__":
    main()
