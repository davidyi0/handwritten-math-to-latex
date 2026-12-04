"""Plot curriculum augmentation gains over the ImageNet encoder."""

import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from ours.plot_curves import (
    COLORS, NAMES, SURFACE, TEXT, TEXT_2, GRID
)

REFERENCE = "imagenet"
TARGET = "curriculum_imagenet"

KINDS = (
    "shadow", "low_light", "tilt", "blur",
    "low_res", "jpeg", "noise"
)

STRENGTHS = (0.33, 0.67, 1.0)
TEST_KINDS = ("jpeg", "noise")

TITLES = {
    "shadow": "Shadow",
    "low_light": "Low light",
    "tilt": "Tilt",
    "blur": "Blur",
    "low_res": "Low resolution",
    "jpeg": "JPEG compression",
    "noise": "Sensor noise",
}


def read_csv(path):
    """Read the original robustness scores CSV."""
    rows = {}

    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (
                row["model"],
                row["degradation"],
                round(float(row["strength"]), 2),
            )

            if key in rows:
                raise ValueError(f"Duplicate condition: {key}")

            rows[key] = row

    results = {}

    for kind in KINDS:
        for strength in STRENGTHS:
            base = rows[REFERENCE, kind, strength]
            curr = rows[TARGET, kind, strength]

            if int(base["n"]) != int(curr["n"]):
                raise ValueError(
                    f"Different sample counts: {kind}, {strength}"
                )

            # Prefer the reported paired difference when available.
            diff = curr.get(f"exact_minus_{REFERENCE}", "")

            if diff:
                gain = float(diff)
            else:
                gain = float(curr["exact"]) - float(base["exact"])

            significant = False

            # Paired intervals are usable only if ImageNet
            # was the reference model in the scoring script.
            if diff and curr.get("diff_low") and curr.get("diff_high"):
                low = float(curr["diff_low"])
                high = float(curr["diff_high"])
                significant = low > 0 or high < 0

            results[kind, strength] = (gain, significant)

    return results


def read_text(path):
    """Read the printed robustness results table."""
    lines = path.read_text(encoding="utf-8").splitlines()

    if not any(
        f"reference model: {REFERENCE}" in line
        for line in lines
    ):
        raise ValueError("Expected ImageNet as reference model.")

    header = next(
        line for line in lines
        if line.startswith("condition")
    )

    models = header.split()[1:]
    target_index = models.index(TARGET)

    results = {}

    for line in lines:
        parts = re.split(r"\s{2,}", line.strip())

        if not parts:
            continue

        condition = parts[0].split()

        if len(condition) != 2 or condition[0] not in KINDS:
            continue

        kind = condition[0]
        strength = round(float(condition[1]), 2)

        if len(parts) != len(models) + 1:
            raise ValueError(f"Unexpected table row: {line}")

        cell = parts[target_index + 1]

        match = re.search(
            r"\(([+-]?\d+(?:\.\d+)?)\)\s*(\*)?",
            cell,
        )

        if match is None:
            raise ValueError(f"Missing gain: {line}")

        gain = float(match.group(1))
        significant = bool(match.group(2))

        key = (kind, strength)

        if key in results:
            raise ValueError(f"Duplicate condition: {key}")

        results[key] = (gain, significant)

    return results


def plot(results, out):
    """Draw a 7 x 3 heatmap and export PNG and PDF."""
    values = np.zeros((len(KINDS), len(STRENGTHS)))
    significant = np.zeros_like(values, dtype=bool)

    for i, kind in enumerate(KINDS):
        for j, strength in enumerate(STRENGTHS):
            values[i, j], significant[i, j] = results[kind, strength]

    # Symmetric color scale centered at zero.
    limit = max(float(np.abs(values).max()), 0.1)

    cmap = LinearSegmentedColormap.from_list(
        "augmentation_gain",
        ["#e34948", SURFACE, COLORS[TARGET]],
    )

    norm = TwoSlopeNorm(
        vmin=-limit,
        vcenter=0,
        vmax=limit,
    )

    fig, ax = plt.subplots(
        figsize=(6.5, 5.2),
        facecolor=SURFACE,
    )

    ax.set_facecolor(SURFACE)

    image = ax.imshow(
        values,
        cmap=cmap,
        norm=norm,
        aspect="auto",
    )

    # Annotate each cell with its gain.
    for i in range(len(KINDS)):
        for j in range(len(STRENGTHS)):
            label = f"{values[i, j]:+.1f}"

            if significant[i, j]:
                label += "*"

            ax.text(
                j, i, label,
                ha="center",
                va="center",
                fontsize=12,
                color=TEXT,
                fontweight=(
                    "bold" if significant[i, j] else "normal"
                ),
            )

    ax.set_xticks(
        range(len(STRENGTHS)),
        ["0.33", "0.67", "1.00"],
    )

    ax.set_yticks(
        range(len(KINDS)),
        [
            TITLES[k] + ("†" if k in TEST_KINDS else "")
            for k in KINDS
        ],
    )

    ax.set_xlabel("Degradation strength", color=TEXT_2)

    ax.tick_params(
        colors=TEXT_2,
        labelsize=10,
        length=0,
        pad=8,
    )

    # Cell boundaries.
    ax.set_xticks(
        np.arange(-0.5, len(STRENGTHS), 1),
        minor=True,
    )

    ax.set_yticks(
        np.arange(-0.5, len(KINDS), 1),
        minor=True,
    )

    ax.grid(
        which="minor",
        color=GRID,
        linewidth=1,
    )

    ax.tick_params(which="minor", length=0)

    # Separate training and held-out degradations.
    ax.axhline(
        4.5,
        color=TEXT_2,
        linestyle="--",
        linewidth=1.2,
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.suptitle(
        "Curriculum Augmentation Gain",
        fontsize=15,
        fontweight="bold",
        color=TEXT,
        y=0.91,
    )

    ax.set_title(
        f"{NAMES[TARGET]} vs. {NAMES[REFERENCE]}",
        fontsize=10,
        color=TEXT_2,
        pad=4,
    )

    cbar = fig.colorbar(
        image,
        ax=ax,
        fraction=0.05,
        pad=0.04,
    )

    cbar.set_ticks([-limit, 0, limit])
    cbar.set_ticklabels([
        f"{-limit:.1f}", "0", f"+{limit:.1f}"
    ])

    cbar.set_label(
        "Exact-match gain (percentage points)",
        fontsize=10,
        color=TEXT_2,
    )

    cbar.ax.tick_params(
        colors=TEXT_2,
        labelsize=9,
        length=0,
    )

    cbar.outline.set_visible(False)

    fig.text(
        0.5, 0.07,
        "* Paired 95% confidence interval excludes zero.",
        ha="center",
        fontsize=9,
        color=TEXT_2,
    )

    fig.text(
        0.5, 0.035,
        "† Degradation unseen during training.",
        ha="center",
        fontsize=9,
        color=TEXT_2,
    )

    fig.tight_layout(rect=(0, 0.10, 1, 0.95))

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

    print(f"Positive gains: {(values > 0).sum()}/{values.size}")
    print(f"Significant positive gains: "
          f"{(significant & (values > 0)).sum()}/{values.size}")
    print(f"Maximum gain: {values.max():+.1f} pp")


def main():
    parser = argparse.ArgumentParser(
        description="Plot curriculum augmentation gains."
    )

    parser.add_argument(
        "input",
        type=Path,
        help="robustness_scores.csv or table3_robustness.txt",
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path("figures/augmentation_gain_heatmap.png"),
    )

    args = parser.parse_args()

    if args.input.suffix.lower() == ".csv":
        results = read_csv(args.input)
    else:
        results = read_text(args.input)

    plot(results, args.out)


if __name__ == "__main__":
    main()
