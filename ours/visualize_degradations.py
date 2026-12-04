"""Generate a report-ready degradation grid using the team's actual pipeline.

From the repository root:
    python -m ours.visualize_degradations path/to/image.jpg
    python -m ours.visualize_degradations path/to/image.jpg --theme dark
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures even on headless machines (e.g. Colab).
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .degrade import TRAIN_KINDS, TEST_KINDS, degrade

LABELS = {
    "shadow": "Shadow",
    "low_light": "Low light",
    "tilt": "Tilt",
    "blur": "Blur",
    "low_res": "Low resolution",
    "jpeg": "JPEG compression",
    "noise": "Sensor noise",
}
STRENGTHS = (0.0, 0.33, 0.67, 1.0)
HEADINGS = ("Original", "Light (0.33)", "Medium (0.67)", "Heavy (1.00)")


def load_image(path, polarity):
    """Return grayscale uint8 in the polarity expected by degrade()."""
    with Image.open(path) as source:
        # Composite transparent pixels onto white paper instead of black.
        rgba = source.convert("RGBA")
        paper = Image.new("RGBA", rgba.size, "white")
        paper.alpha_composite(rgba)
        image = np.array(paper.convert("L"), dtype=np.uint8)
    border = np.concatenate((image[0], image[-1], image[:, 0], image[:, -1]))
    inverted = polarity == "light-on-dark" or (
        polarity == "auto" and np.median(border) < 128
    )
    if inverted:
        image = 255 - image
    print(f"Input: {path} | {image.shape[1]} x {image.shape[0]} px | "
          f"inverted: {inverted}")
    return image


def draw_grid(panels, kinds, output, seed=42, theme="light", dpi=300):
    """Compact layout, with row heights based on each image's true aspect ratio."""
    dark = theme == "dark"
    bg = "#111111" if dark else "#ffffff"
    fg = "#f1f1f1" if dark else "#17212b"
    muted = "#bcbcbc" if dark else "#56616d"
    edge = "#777777" if dark else "#d0d5da"

    # Layout in inches; no cropping or stretching of mathematical symbols.
    width = 10.0
    margin = 0.20
    label_width = 1.65
    gap = 0.11
    panel_width = (width - 2 * margin - label_width - 3 * gap) / 4
    header_height = 0.84
    footer_height = 0.37
    # Fit tall samples in a reasonable maximum-height box, preserving aspect.
    panel_height = min(1.05, panel_width * panels[0][0].shape[0] / panels[0][0].shape[1])
    row_height = max(0.43, panel_height + 0.10)
    height = header_height + len(kinds) * row_height + footer_height
    fig = plt.figure(figsize=(width, height), facecolor=bg)
    fig.text(margin / width, 1 - 0.12 / height, "Photo degradation pipeline",
             fontsize=18, weight="bold", color=fg, va="top")
    fig.text(margin / width, 1 - 0.40 / height,
             "One handwritten expression · independent transformations",
             fontsize=9.5, color=muted, va="top")

    for c, heading in enumerate(HEADINGS):
        x = margin + label_width + c * (panel_width + gap)
        fig.text((x + panel_width / 2) / width, 1 - 0.69 / height,
                 heading, fontsize=10.5, weight="bold", color=fg,
                 ha="center", va="center")

    for r, kind in enumerate(kinds):
        center_y = height - header_height - (r + 0.5) * row_height
        fig.text(margin / width, (center_y + 0.073) / height,
                 LABELS.get(kind, kind), fontsize=10.5, weight="bold",
                 color=fg, va="center")
        fig.text(margin / width, (center_y - 0.09) / height,
                 "Train + test" if kind in TRAIN_KINDS else "Test only",
                 fontsize=8, color=muted, va="center")
        for c, transformed in enumerate(panels[r]):
            x = margin + label_width + c * (panel_width + gap)
            ax = fig.add_axes([x / width, (center_y - panel_height / 2) / height,
                               panel_width / width, panel_height / height])
            ax.imshow(transformed, cmap="gray", vmin=0, vmax=255,
                      interpolation="nearest", aspect="equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color(edge)
                spine.set_linewidth(0.5)
    fig.text(margin / width, 0.14 / height,
             f"Seed: {seed}  |  Fixed grayscale scale: 0–255  |  JPEG and sensor noise held out of training.",
             fontsize=8, color=muted, va="bottom")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, facecolor=bg)
    plt.close(fig)
    print(f"Saved: {output.resolve()}")


def make_grid(image, output, seed=42, theme="light", dpi=300):
    kinds = TRAIN_KINDS + TEST_KINDS
    panels = [[degrade(image, kind, strength, seed) for strength in STRENGTHS]
              for kind in kinds]
    assert all(p.shape == image.shape and p.dtype == np.uint8
               for row in panels for p in row)
    draw_grid(panels, kinds, output, seed, theme, dpi)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to a real handwritten equation image")
    parser.add_argument("--output", type=Path, default=Path("degradation_grid.png"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--theme", choices=("light", "dark"), default="light")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--polarity", choices=("auto", "dark-on-light", "light-on-dark"),
                        default="auto", help="Override automatic border-based polarity detection")
    args = parser.parse_args()
    if args.dpi < 1:
        parser.error("--dpi must be positive")
    image = load_image(args.image, args.polarity)
    make_grid(image, args.output, args.seed, args.theme, args.dpi)


if __name__ == "__main__":
    main()
