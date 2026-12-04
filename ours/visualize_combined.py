
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from ours.degrade import degrade


# Use the same sample as our individual degradation grid
IMAGE_PATH = Path("figure_samples/sample_09.png")
OUTPUT_DIR = Path("figures")

image = np.array(
    Image.open(IMAGE_PATH).convert("L"),
    dtype=np.uint8
)

# Manually selected training degradation combinations
# Format: (kind, strength, seed)
combinations = [
    (
        ("shadow", 0.8, 42),
        ("blur", 0.7, 43)
    ),
    (
        ("low_light", 0.8, 42),
        ("low_res", 0.7, 43)
    ),
    (
        ("tilt", 0.8, 42),
        ("blur", 0.7, 43)
    ),
]

labels = {
    "shadow": "Shadow",
    "low_light": "Low light",
    "tilt": "Tilt",
    "blur": "Blur",
    "low_res": "Low resolution",
}

fig, axes = plt.subplots(
    3, 3,
    figsize=(9, 4.2)
)

fig.suptitle(
    "Combined Photo Degradations",
    fontsize=18,
    fontweight="bold"
)

headers = [
    "Original",
    "First degradation",
    "Combined result"
]

for col, header in enumerate(headers):
    axes[0, col].set_title(
        header,
        fontsize=11,
        fontweight="bold",
        pad=8
    )

for row, (first, second) in enumerate(combinations):

    kind1, strength1, seed1 = first
    kind2, strength2, seed2 = second

    # Apply the first degradation
    intermediate = degrade(
        image.copy(),
        kind1,
        strength1,
        seed1
    )

    # Apply the second degradation
    # to the already degraded image
    combined = degrade(
        intermediate.copy(),
        kind2,
        strength2,
        seed2
    )

    images = [image, intermediate, combined]

    captions = [
        "Clean",
        f"{labels[kind1]} ({strength1:.1f})",
        f"+ {labels[kind2]} ({strength2:.1f})"
    ]

    for col, (img, caption) in enumerate(
        zip(images, captions)
    ):
        ax = axes[row, col]

        ax.imshow(
            img,
            cmap="gray",
            vmin=0,
            vmax=255,
            interpolation="nearest"
        )

        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.set_xlabel(
            caption,
            fontsize=10,
            labelpad=3
        )

fig.tight_layout(
    rect=[0, 0, 1, 0.93],
    pad=0.7,
    h_pad=0.8,
    w_pad=0.5
)

OUTPUT_DIR.mkdir(exist_ok=True)

fig.savefig(
    OUTPUT_DIR / "combined_degradation_grid.png",
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.1
)

fig.savefig(
    OUTPUT_DIR / "combined_degradation_grid.pdf",
    bbox_inches="tight",
    pad_inches=0.1
)

plt.close(fig)

print("Saved figures/combined_degradation_grid.png")
print("Saved figures/combined_degradation_grid.pdf")
