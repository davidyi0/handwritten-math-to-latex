"""Plot exact-match accuracy by expression difficulty."""

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from ours.plot_curves import (
    COLORS, NAMES, SURFACE, TEXT, TEXT_2, GRID
)

MODELS = [
    "baseline",
    "imagenet",
    "photo_aug_imagenet",
    "curriculum_imagenet",
    "zero_shot",
]

DIFFICULTIES = ["easy", "medium", "hard"]


def read_results(path):
    """Extract exact-match accuracy and confidence intervals."""

    results = {}
    counts = {}
    model = None
    difficulty = None

    for line in path.read_text().splitlines():
        line = line.strip()

        header = re.match(
            r"(\w+)_clean\.jsonl among "
            r"(easy|medium|hard): (\d+) records",
            line,
        )

        if header:
            model = header.group(1)
            difficulty = header.group(2)
            counts[difficulty] = int(header.group(3))
            continue

        match = re.match(
            r"exact\s+([\d.]+)%\s+95%\s+"
            r"\[\s*([\d.]+)%,\s*([\d.]+)%\]",
            line,
        )

        if match and model and difficulty:
            results[model, difficulty] = tuple(
                float(v) for v in match.groups()
            )
            model = None

    return results, counts


def plot(results, counts, out):
    """Create grouped bars with 95% confidence intervals."""

    fig, ax = plt.subplots(
        figsize=(8.5, 4.8),
        facecolor=SURFACE,
    )

    ax.set_facecolor(SURFACE)

    x = np.arange(len(DIFFICULTIES))
    width = 0.16

    for i, model in enumerate(MODELS):
        values = [
            results[model, d][0]
            for d in DIFFICULTIES
        ]

        lower = [
            results[model, d][0] - results[model, d][1]
            for d in DIFFICULTIES
        ]

        upper = [
            results[model, d][2] - results[model, d][0]
            for d in DIFFICULTIES
        ]

        positions = x + (i - 2) * width

        color = COLORS.get(model, "#999999")
        name = NAMES.get(model, "Zero-shot")

        ax.bar(
            positions,
            values,
            width=width * 0.9,
            color=color,
            label=name,
            yerr=[lower, upper],
            capsize=3,
            error_kw={
                "elinewidth": 0.8,
                "ecolor": TEXT_2,
            },
        )

        for pos, value, error in zip(
            positions, values, upper
        ):
            ax.text(
                pos,
                value + error + 1,
                f"{value:.2f}" if model == "zero_shot"
                else f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=TEXT,
            )

    ax.set_xticks(
        x,
        [
            f"{d.title()}\n(n = {counts[d]})"
            for d in DIFFICULTIES
        ],
    )

    ax.set_ylabel("Exact match (%)", color=TEXT_2)
    ax.set_xlabel("Expression difficulty", color=TEXT_2)
    ax.set_ylim(0, 85)

    ax.set_title(
        "Exact-Match Accuracy by Difficulty",
        fontsize=15,
        fontweight="bold",
        color=TEXT,
        pad=12,
    )

    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_2)

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)

    legend = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=2,
        frameon=False,
        fontsize=9,
    )

    for text in legend.get_texts():
        text.set_color(TEXT)

    fig.tight_layout()

    out.parent.mkdir(parents=True, exist_ok=True)

    for extension in (".png", ".pdf"):
        path = out.with_suffix(extension)

        fig.savefig(
            path,
            dpi=300,
            facecolor=SURFACE,
            bbox_inches="tight",
        )

        print(f"Saved: {path}")

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot accuracy by difficulty."
    )

    parser.add_argument("input", type=Path)

    parser.add_argument(
        "--out",
        type=Path,
        default=Path("figures/accuracy_by_difficulty.png"),
    )

    args = parser.parse_args()

    results, counts = read_results(args.input)

    for model in MODELS:
        for difficulty in DIFFICULTIES:
            if (model, difficulty) not in results:
                raise ValueError(
                    f"Missing result: {model}, {difficulty}"
                )

    plot(results, counts, args.out)


if __name__ == "__main__":
    main()
