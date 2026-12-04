
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ours.degrade import max_strength

# Match our training curriculum
NUM_EPOCHS = 15
epochs = np.arange(NUM_EPOCHS)

# Retrieve strengths from our actual implementation
curriculum = [
    max_strength(epoch, NUM_EPOCHS)
    for epoch in epochs
]

standard = np.ones(NUM_EPOCHS)

fig, ax = plt.subplots(figsize=(9, 5))

# Standard photo augmentation
ax.plot(
    epochs, standard,
    linestyle="--",
    color="#64748b",
    linewidth=2,
    label="Standard photo augmentation"
)

# Curriculum augmentation
ax.plot(
    epochs, curriculum,
    color="#2563eb",
    linewidth=2.8,
    marker="o",
    markersize=5,
    label="Curriculum augmentation"
)

ax.fill_between(
    epochs, 0, curriculum,
    color="#2563eb",
    alpha=0.08
)

# Highlight when maximum strength is reached
ax.axvline(9, color="#94a3b8", linestyle=":", alpha=0.8)

ax.annotate(
    "Full strength reached",
    xy=(9, 1.0),
    xytext=(7, 0.65),
    arrowprops=dict(arrowstyle="->", color="#475569"),
    fontsize=11
)

ax.set_title(
    "Curriculum Learning Schedule",
    fontsize=18,
    fontweight="bold",
    pad=18
)

ax.set_xlabel("Training epoch (zero-indexed)", fontsize=12)
ax.set_ylabel("Maximum degradation strength", fontsize=12)

ax.set_xticks(epochs)
ax.set_ylim(0, 1.12)
ax.set_xlim(0, 14)

ax.grid(alpha=0.15)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="lower right", frameon=False)

fig.tight_layout()

output = Path("figures")
output.mkdir(exist_ok=True)

fig.savefig(output / "curriculum_schedule.png", dpi=300)
fig.savefig(output / "curriculum_schedule.pdf")

plt.close(fig)

print("Saved figures/curriculum_schedule.png")
print("Saved figures/curriculum_schedule.pdf")
