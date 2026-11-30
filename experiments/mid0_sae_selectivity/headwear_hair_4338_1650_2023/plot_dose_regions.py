"""Render per-group region dose responses and applied-L2 scatterplots."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "dose_response"
RACES = ("indian", "middle_eastern", "east_asian", "black", "hispanic", "white")
KINDS = {
    "all": "Multiplicative · all seeds",
    "baseline_present": "Multiplicative · baseline region present",
    "additive": "Additive · fixed offsets",
    "applied_l2": "Area change vs applied intervention size",
}


def curve(ax, frame, x, color, rng):
    matrix = frame.pivot(index="seed", columns=x, values="area_delta_pp").sort_index(axis=1)
    if matrix.empty:
        ax.text(.5, .5, "No eligible paired scores", ha="center", transform=ax.transAxes)
        return
    values = matrix.to_numpy()
    doses = matrix.columns.to_numpy(dtype=float)
    for trace in values:
        ax.plot(doses, trace, color=color, alpha=.17, lw=.7)
    mean = np.nanmean(values, axis=0)
    draws = rng.integers(0, len(values), size=(2000, len(values)))
    sampled = values[draws]
    count = np.isfinite(sampled).sum(axis=1)
    boot = np.divide(np.nansum(sampled, axis=1), count,
                     out=np.full(count.shape, np.nan), where=count > 0)
    low, high = np.nanquantile(boot, [.025, .975], axis=0)
    ax.fill_between(doses, low, high, color=color, alpha=.24, linewidth=0)
    ax.plot(doses, mean, color=color, marker="o", ms=3, lw=1.7)
    if x == "alpha":
        ax.axvline(1, color="#909090", linestyle=":", lw=.8)
        if np.min(doses) <= -50:
            ax.axvspan(np.min(doses), -50, color="#d8d8d8", alpha=.22)
        if np.max(doses) >= 50:
            ax.axvspan(50, np.max(doses), color="#d8d8d8", alpha=.22)


def scatter(ax, frame):
    mult = frame.method == "multiplicative"
    branches = [
        (mult & (frame.alpha < 0), "#aa3377", "x", "α < 0"),
        (mult & (frame.alpha >= 0), "#4477aa", "o", "α ≥ 0"),
        (frame.method == "additive", "#228833", "^", "Additive"),
    ]
    for mask, color, marker, label in branches:
        rows = frame[mask]
        if not rows.empty:
            ax.scatter(rows.applied_l2, rows.area_delta_pp, color=color, marker=marker,
                       s=13, alpha=.34, label=label)
    ax.set_xscale("symlog", linthresh=1)


def main():
    data = pd.read_csv(OUT / "paired_region_scores.csv.gz")
    if data.duplicated(["feature", "region", "group", "seed", "method", "alpha", "beta"]).any():
        raise ValueError("Duplicate paired region condition")
    if set(data.feature) != {1074, 1650, 2023, 2361, 4228, 4338, 4586, 509, 5094}:
        raise ValueError("Unexpected feature coverage")
    rng = np.random.default_rng(4228)
    index = []
    availability = []
    for (feature, region), frame in data.groupby(["feature", "region"], sort=True):
        folder = OUT / f"feature_{feature}_{region}"
        folder.mkdir(exist_ok=True)
        links = []
        for kind, title in KINDS.items():
            for gender in ("man", "woman"):
                portion = frame[frame.group.str.endswith("_" + gender)]
                if kind == "all":
                    portion = portion[portion.method == "multiplicative"]
                elif kind == "baseline_present":
                    portion = portion[(portion.method == "multiplicative") & portion.baseline_present]
                elif kind == "additive":
                    portion = portion[portion.method == "additive"]
                if portion.empty and kind == "additive":
                    links.append((kind, gender, None))
                    continue
                fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.5), layout="constrained")
                for ax, race in zip(axes.flat, RACES):
                    raw = portion[portion.group == f"{race}_{gender}"]
                    rows = raw.dropna(subset=["area_delta_pp"])
                    ax.set_title(f"{race.replace('_', ' ').title()} · {rows.seed.nunique()} seeds", fontsize=10)
                    ax.axhline(0, color="#777777", lw=.7)
                    ax.grid(axis="y", alpha=.17)
                    if kind == "applied_l2":
                        scatter(ax, rows.dropna(subset=["applied_l2"]))
                    else:
                        curve(ax, rows, "beta" if kind == "additive" else "alpha",
                              "#228833" if kind == "additive" else "#4477aa", rng)
                    availability.append(dict(feature=feature, region=region, kind=kind,
                                              group=f"{race}_{gender}", conditions=len(raw),
                                              finite_conditions=len(rows), seeds=rows.seed.nunique()))
                if kind == "applied_l2":
                    handles = {}
                    for ax in axes.flat:
                        marks, labels = ax.get_legend_handles_labels()
                        handles.update(zip(labels, marks))
                    axes.flat[0].legend(handles.values(), handles.keys(), frameon=False, fontsize=8)
                fig.suptitle(f"Feature {feature} · {region} · {title}", fontsize=15)
                fig.supxlabel({"additive": "Additive offset β", "applied_l2": "Applied intervention size (L2)"
                              }.get(kind, "Multiplier α"), fontsize=11)
                ylabel = "Beard / parsed face area change (pp)" if region == "beard" else "Full-image area change (pp)"
                fig.supylabel(ylabel, fontsize=11)
                path = folder / f"{kind}_{gender}.png"
                fig.savefig(path, dpi=145)
                plt.close(fig)
                links.append((kind, gender, path.name))
        lines = [f"# Feature {feature} · {region}", "",
                 "| View | Men’s prompt groups | Women’s prompt groups |", "| --- | --- | --- |"]
        for kind, label in KINDS.items():
            cells = [f"[Plot]({path})" if path else "No saved additive conditions"
                     for k, _, path in links if k == kind]
            lines.append(f"| {label} | {' | '.join(cells)} |")
        for kind, gender, path in links:
            if path and kind == "applied_l2":
                lines.extend(["", f"![Applied L2 scatterplot for {gender} prompt groups]({path})"])
        (folder / "README.md").write_text("\n".join(lines) + "\n")
        index.append(f"- [Feature {feature} · {region}]({folder.name}/README.md)")
        print(f"Plotted feature {feature}, {region}", flush=True)

    pd.DataFrame(availability).to_csv(OUT / "plot_coverage.csv", index=False)
    guide = [
        "# mid.0 feature area dose responses", "",
        "Each region has the four views from the [feature 4228 reference](https://github.com/ele906/debiasing/tree/mid0-additive-smoke-20261114/reports/mid0_additive_smoke_20261114/beard_dose_response_4228): all paired seeds, baseline region present, additive offsets, and applied L2 scatterplots.", "",
        *index, "",
        "Paired changes use each image's saved same-prompt, same-seed control. Beard uses the reference's edited-minus-control beard fraction of parsed face area. The other regions use percentage points of the full 512×512 image. Baseline presence requires at least 1% of baseline parsed face area for beard or 512 baseline pixels for the other regions. Thin lines show seed trajectories and shading shows a descriptive 95% seed bootstrap interval. Gray end bands flag |α|≥50 for review.", "",
        "The main archived multiplicative sweeps cover seeds 30–49. Additive curves use recorded offsets +10, +20, and +50 on seeds 30–34. The scatter uses corrected post-cast block-output L2 for both methods. Marker shape distinguishes negative multipliers, nonnegative multipliers, and additive edits.", "",
        "Forehead uses the eyebrow-based proxy from the peak galleries and the four shared gallery multipliers −7, 0, +1, and +7, plus saved additive conditions. Pairs missing either brow in either image are excluded from forehead plots and counted in coverage. Feature 509 uses the saved runs for seeds 30, 35, and 39 at those four multipliers. It has no archived additive sweep.", "",
        "Hair masks cover visible scalp hair, so changes in curl texture require visual review. Headwear and facewear remain separate parser classes. Inspect raw images and masks when a large area change coincides with distortion or ambiguous fabric/hair boundaries.", "",
        "[Paired region data](paired_region_scores.csv.gz) · [Panel coverage](plot_coverage.csv)",
    ]
    (OUT / "README.md").write_text("\n".join(guide) + "\n")


if __name__ == "__main__":
    main()
