"""Plot the 25 archived measurements. Only matplotlib is required."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).resolve().parents[1]
STEPS = [800, 1600, 2400, 3200, 4000]
SERIES = [
    ("Baseline_0", "Baseline", "#546477", "o", "-"),
    ("VGG_1e-4", "VGG  1e−4", "#ae4211", "s", "-"),
    ("VGG_3e-4", "VGG  3e−4", "#e58828", "D", "--"),
    ("Depth_1e-4", "Depth  1e−4", "#1666b1", "^", "-"),
    ("Depth_3e-4", "Depth  3e−4", "#00846d", "P", "--"),
]
METRICS = [
    ("CLIP", "Prompt alignment", "↑", "%.1f"),
    ("LPIPS", "Perceptual distance", "↓", "%.3f"),
    ("FID", "Distance to input distribution", "↓", "%.0f"),
    ("LAION", "Predicted aesthetics", "↑", "%.2f"),
]


def main():
    with (ROOT / "results/metrics.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    data = {r["run"]: r for r in rows}
    assert len(data) == len(rows) == len(STEPS) * len(SERIES)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
    fig.subplots_adjust(left=.08, right=.975, top=.797, bottom=.10, hspace=.52, wspace=.23)
    navy = "#162e46"
    fig.text(.035, .933, "Style transfer across five checkpoints", fontsize=23, weight="bold", color=navy)
    for ax, (metric, detail, direction, fmt) in zip(axes.flat, METRICS):
        for prefix, label, color, marker, line in SERIES:
            points = [data[f"{prefix}_{t}"] for t in STEPS]
            assert [int(p["step"]) for p in points] == STEPS
            ax.plot(STEPS, [float(p[metric]) for p in points], color=color,
                    label=label, marker=marker, ls=line, lw=2.1, ms=6.8, mec="white", mew=.7)
        ax.set_title(f"{metric} {direction}    {detail}", loc="left", color=navy, pad=12, weight="bold", fontsize=13)
        ax.set_xticks(STEPS)
        ax.yaxis.set_major_formatter(FormatStrFormatter(fmt))
        ax.tick_params(length=0, pad=7, colors="#486078", labelsize=10)
        ax.margins(x=.045, y=.12)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce5ee", lw=1)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=5, loc="upper left",
               bbox_to_anchor=(.027, .916), frameon=False, fontsize=11)
    fig.text(.035,.023,"Training steps     /     Arrows indicate the preferred direction. Each panel uses its own scale.",
             color="#486078", fontsize=11)
    fig.savefig(ROOT / "assets/checkpoints.png", dpi=160)


if __name__ == "__main__":
    main()
