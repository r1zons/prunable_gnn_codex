"""Draw the paired primary gaps and within-checkpoint tolerance curves."""

import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = (
    ("original", "Исходный 13 + 3", "#3260a8"),
    ("boundary", "Одна граничная проба", "#c9402d"),
    ("relaxed", "Ослабленный порог", "#277756"),
)
DATASETS = (("arxiv", "ogbn-arxiv"), ("products", "ogbn-products"))


def draw(source):
    """Save two Russian-labeled figures alongside the analysis CSVs."""
    with (source / "checkpoints.csv").open(newline="") as stream:
        primary = list(csv.DictReader(stream))
    with (source / "tolerance_sweep.csv").open(newline="") as stream:
        sweep = list(csv.DictReader(stream))
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, constrained_layout=True)
    for ax, (dataset, title) in zip(axes, DATASETS):
        group = [r for r in primary if r["dataset"] == dataset]
        for x, r in enumerate(group):
            values = [float(r[method + "_gap_pct"]) for method, _, _ in METHODS]
            ax.plot([x - .17, x, x + .17], values, color="#a8afbb", lw=1.6, zorder=1)
        for i, (method, label, color) in enumerate(METHODS):
            ax.scatter([x + (i - 1) * .17 for x in range(len(group))],
                       [float(r[method + "_gap_pct"]) for r in group], label=label, color=color, zorder=2)
        ax.axhline(3, color="#555555", linestyle="--", linewidth=1)
        ax.set_xticks(range(len(group)), [r["training_seed"] for r in group])
        ax.set_title(title)
        ax.set_xlabel("Seed обучения")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Отставание от допустимого минимума, %")
    axes[0].legend(frameon=False, fontsize=8)
    figure.suptitle("Одинаковые 16 запросов при допуске 0,50 п.п.")
    figure.savefig(source / "paired_gaps.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, constrained_layout=True)
    for ax, (dataset, title) in zip(axes, DATASETS):
        for method, label, color in METHODS:
            groups = {}
            for r in sweep:
                if r["dataset"] == dataset and r["policy"] == method:
                    groups.setdefault(float(r["tolerance_pp"]), []).append(float(r["gap_pct"]))
            if groups:
                xs = sorted(groups)
                ax.plot(xs, [median(groups[x]) for x in xs], color=color, label=label, lw=1.6)
                ax.fill_between(xs, [min(groups[x]) for x in xs], [max(groups[x]) for x in xs], color=color, alpha=.10)
        ax.axhline(3, color="#555555", linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Допустимая потеря validation accuracy, п.п.")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_yscale("symlog", linthresh=3)
    axes[0].set_yticks([0, 1, 3, 10, 30, 100], ["0", "1", "3", "10", "30", "100"])
    axes[0].set_ylabel("Отставание от допустимого минимума, %")
    axes[0].legend(frameon=False, fontsize=8)
    figure.suptitle("Медианы и диапазоны по трём обученным моделям")
    figure.savefig(source / "tolerance_gaps.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("analysis", type=Path)
    draw(cli.parse_args().analysis)
