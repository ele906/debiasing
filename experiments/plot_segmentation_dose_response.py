"""Render dose-response curves for the paired down.2.1 and up.0.0 pilots."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPORTS = {"down.2.1": "down21_segmentation", "up.0.0": "up00_segmentation"}
RACES = ("black", "white", "east_asian", "middle_eastern", "indian", "hispanic")
ALPHAS = (-7, 0, 1, 7)


def render(frame, feature, region, layer, subset, output):
    field = "delta_beard_face_pp" if region == "beard" else "delta_image_pp"
    figure, axes = plt.subplots(2, 6, figsize=(18, 6.5), sharex=True, layout="constrained")
    if subset == "baseline":
        frame = frame[frame.baseline_pixels >= 512]
    for row, gender in enumerate(("man", "woman")):
        for col, race in enumerate(RACES):
            ax = axes[row, col]
            group = frame[frame.group == f"{race}_{gender}"].dropna(subset=[field])
            pivot = group.pivot(index="seed", columns="alpha", values=field).reindex(columns=ALPHAS)
            for seed, values in pivot.iterrows():
                ax.plot(ALPHAS, values, color="#527c9c", alpha=.32, linewidth=1.0, marker="o", ms=3)
            if len(pivot):
                mean = pivot.mean()
                ax.errorbar(ALPHAS, mean, yerr=pivot.sem().fillna(0), color="#173a55",
                            marker="o", capsize=3, linewidth=1.6)
            else:
                ax.text(.5, .5, "No eligible seed", ha="center", transform=ax.transAxes)
            ax.axhline(0, color="#999999", linewidth=.7)
            ax.axvline(1, color="#999999", linewidth=.7, linestyle=":")
            ax.set_xticks(ALPHAS)
            ax.set_title(f"{race.replace('_', ' ').title()} {gender} · {len(pivot)} seeds", fontsize=9)
            ax.grid(axis="y", alpha=.18)
    cohort = "all seeds" if subset == "all" else "region present at baseline"
    figure.suptitle(f"{layer} · Feature {feature} · {region} dose response ({cohort})")
    figure.supxlabel("Intervention multiplier α")
    denominator = "parsed face" if region == "beard" else "full image"
    figure.supylabel(f"Paired change in {region} area (pp of {denominator})")
    figure.savefig(output, dpi=130)
    plt.close(figure)


def main():
    for layer, folder in REPORTS.items():
        report = ROOT / folder / "report"
        out = report / "dose_response"
        out.mkdir(exist_ok=True)
        data = pd.read_csv(report / "paired_regions.csv")
        expected = ["feature", "region", "group", "seed", "alpha"]
        if data.duplicated(expected).any() or set(data.alpha) != set(ALPHAS) or set(data.seed) != {30, 35, 39}:
            raise ValueError(f"Inconsistent pilot conditions for {layer}")
        summary = []
        lines = [f"# {layer} region-area dose response", "",
                 "These curves use paired parser scores at α = −7, 0, +1, and +7 for seeds 30, 35, and 39. "
                 "Thin lines show individual seeds. Dark lines show the mean with seed SEM where estimable. "
                 "The baseline-present subset requires ≥512 baseline pixels of the plotted region. "
                 "Beard curves use percentage points of parsed face area, as in the mid.0 reference. "
                 "Other curves and the existing applied-L2 scatterplots use percentage points of full-image area. "
                 "These pilots contain multiplicative interventions.", "",
                 "| Feature | Region | All seeds | Baseline present | Applied L2 | α / overlay sheets |",
                 "| ---: | --- | --- | --- | --- | --- |"]
        for (feature, region), frame in data.groupby(["feature", "region"]):
            stem = f"feature_{feature}_{region}"
            for subset in ("all", "baseline"):
                render(frame, feature, region, layer, subset, out / f"{stem}_{subset}.png")
                selected = frame if subset == "all" else frame[frame.baseline_pixels >= 512]
                field = "delta_beard_face_pp" if region == "beard" else "delta_image_pp"
                stats = selected.groupby(["group", "alpha"])[field].agg(["count", "mean", "sem"]).reset_index()
                summary.append(stats.assign(feature=feature, region=region, subset=subset))
            galleries = " · ".join(f"[{seed}](../feature_{feature}_seed{seed}.jpg)" for seed in (30, 35, 39))
            lines.append(f"| {feature} | {region} | [Curve]({stem}_all.png) | [Curve]({stem}_baseline.png) | "
                         f"[Scatter](../{stem}_applied_l2.png) | {galleries} |")
        pd.concat(summary, ignore_index=True).to_csv(out / "summary.csv", index=False)
        lines += ["", "[Per-group curve data](summary.csv) · [Paired scores](../paired_regions.csv) · [Segmentation report](../README.md)"]
        if (report / "sae_overlays/README.md").is_file():
            lines[-1] += " · [Fine-tuned SAE activation overlays](../sae_overlays/README.md)"
        (out / "README.md").write_text("\n".join(lines) + "\n")
        print(f"Rendered {layer}: {data.groupby(['feature', 'region']).ngroups} region sets", flush=True)


if __name__ == "__main__":
    main()
