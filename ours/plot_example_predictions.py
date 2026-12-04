"""Compare curriculum and Gemini predictions on test images."""

import argparse
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.mathtext import MathTextParser
import numpy as np
from PIL import Image

from ours.config import load_hme100k
from ours.normalize import normalize
from ours.test_splits import read_test_subset
from ours.degrade import degrade
from ours.robustness_set import image_seed
from ours.plot_curves import COLORS, NAMES, SURFACE, TEXT, TEXT_2

PREDICTIONS = Path("comer_runs/predictions")
IMAGE_CACHE = Path("data/figure8_images")

TITLES = {
    "none": "Clean",
    "shadow": "Shadow",
    "low_light": "Low light",
    "tilt": "Tilt",
    "blur": "Blur",
    "low_res": "Low resolution",
    "jpeg": "JPEG compression",
    "noise": "Sensor noise",
}

parser = MathTextParser("agg")


def read_predictions(path):
    """Load successful prediction records by image ID."""
    records = {}

    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            r = json.loads(line)

            if not r.get("error") and r.get("prediction"):
                records[r["id"]] = r

    return records


def compare(curriculum, gemini, labels):
    """Match both models' predictions against ground truth."""
    examples = []

    for key in sorted(curriculum.keys() & gemini.keys()):
        a = curriculum[key]
        b = gemini[key]

        image_id = key.rsplit("/", 1)[-1]

        if image_id not in labels:
            continue

        kind = a.get("degradation") or "none"
        strength = float(a.get("strength") or 0)

        if kind != (b.get("degradation") or "none"):
            continue

        if strength != float(b.get("strength") or 0):
            continue

        gt = normalize(labels[image_id]["label"])
        curr = normalize(a["prediction"])
        gem = normalize(b["prediction"])

        examples.append({
            "id": image_id,
            "kind": kind,
            "strength": strength,
            "gt": gt,
            "curriculum": curr,
            "gemini": gem,
            "curriculum_correct": curr == gt,
            "gemini_correct": gem == gt,
        })

    return examples


def renderable(example):
    """Keep readable expressions supported by math rendering."""
    for key in ("gt", "curriculum", "gemini"):
        expression = example[key]

        if not expression or len(expression.split()) > 25:
            return False

        try:
            parser.parse(f"${expression}$", dpi=100)
        except Exception:
            return False

    return True


def select_examples(clean, degraded):
    """Choose balanced examples of successes and failures."""
    groups = [
        (clean, True, True),
        (clean, True, False),
        (clean, False, True),
        (degraded, True, False),
        (degraded, False, True),
        (degraded, False, False),
    ]

    selected = []
    used = set()

    for pool, curr_correct, gem_correct in groups:
        candidates = [
            e for e in pool
            if e["curriculum_correct"] == curr_correct
            and e["gemini_correct"] == gem_correct
            and e["id"] not in used
        ]

        # Prefer stronger degradations and readable expressions.
        candidates.sort(key=lambda e: (
            -e["strength"],
            abs(len(e["gt"].split()) - 12),
            e["id"],
        ))

        for example in candidates:
            if renderable(example):
                selected.append(example)
                used.add(example["id"])
                break
        else:
            print("Warning: no suitable example for one category")

    return selected


def fetch_images(examples, labels):
    """Retrieve selected images from the pinned HME100K test set."""
    IMAGE_CACHE.mkdir(parents=True, exist_ok=True)

    wanted = {
        labels[e["id"]]["image_path"]: e["id"]
        for e in examples
        if not (IMAGE_CACHE / f"{e['id']}.png").exists()
    }

    if not wanted:
        print("Using cached test images")
        return

    print(f"Retrieving {len(wanted)} test images")

    dataset = load_hme100k("test", streaming=True)

    for sample in dataset:
        path = sample["image_path"]

        if path not in wanted:
            continue

        image_id = wanted.pop(path)
        image = sample["image"]

        if isinstance(image, dict):
            if image.get("bytes") is not None:
                image = Image.open(io.BytesIO(image["bytes"]))
            else:
                image = Image.open(image["path"])

        image.convert("L").save(
            IMAGE_CACHE / f"{image_id}.png"
        )

        print(f"Retrieved {image_id}")

        if not wanted:
            break

    if wanted:
        raise ValueError(f"Missing test images: {wanted}")


def get_image(example):
    """Load the original image and recreate its degradation."""
    path = IMAGE_CACHE / f"{example['id']}.png"

    image = np.array(Image.open(path).convert("L"))

    kind = example["kind"]
    strength = example["strength"]

    if kind != "none":
        seed = image_seed(example["id"], kind, strength)
        image = degrade(image, kind, strength, seed)

    return image


def plot(examples, out):
    """Draw handwritten inputs and rendered LaTeX predictions."""
    plt.rcParams["mathtext.fontset"] = "stix"

    fig, axes = plt.subplots(
        len(examples), 4,
        figsize=(10, 0.95 * len(examples) + 0.8),
        facecolor=SURFACE,
        squeeze=False,
    )

    headers = [
        "Handwritten input",
        "Ground truth",
        NAMES["curriculum_imagenet"],
        NAMES["gemini"],
    ]

    header_colors = [
        TEXT,
        TEXT,
        COLORS["curriculum_imagenet"],
        COLORS["gemini"],
    ]

    for i, example in enumerate(examples):
        for ax in axes[i]:
            ax.set_facecolor(SURFACE)
            ax.axis("off")

        # Handwritten input image.
        ax = axes[i, 0]
        image_ax = ax.inset_axes([0.03, 0.25, 0.94, 0.70])

        image_ax.imshow(
            get_image(example),
            cmap="gray",
            vmin=0,
            vmax=255,
        )

        image_ax.axis("off")

        condition = TITLES[example["kind"]]

        if example["kind"] != "none":
            condition += f" ({example['strength']:.2f})"

        ax.text(
            0.5, 0.15, condition,
            ha="center", va="center",
            fontsize=9, color=TEXT_2,
            transform=ax.transAxes,
        )

        # Ground truth and both model predictions.
        for j, key in enumerate(
            ("gt", "curriculum", "gemini"), start=1
        ):
            ax = axes[i, j]

            ax.text(
                0.5, 0.58,
                f"${example[key]}$",
                ha="center", va="center",
                fontsize=15, color=TEXT,
                transform=ax.transAxes,
            )

            if key != "gt":
                correct = example[f"{key}_correct"]

                ax.text(
                    0.5, 0.15,
                    "Correct" if correct else "Incorrect",
                    ha="center", va="center",
                    fontsize=9,
                    color="#16835e" if correct else "#e34948",
                    transform=ax.transAxes,
                )

        print(
            example["id"], condition,
            "curriculum:", example["curriculum_correct"],
            "gemini:", example["gemini_correct"],
        )

    for ax, name, color in zip(
        axes[0], headers, header_colors
    ):
        ax.set_title(
            name, fontsize=11,
            fontweight="bold", color=color,
            pad=10,
        )

    fig.suptitle(
        "Example Predictions",
        fontsize=16,
        fontweight="bold",
        color=TEXT,
        y=0.95,
    )

    fig.text(
        0.5, 0.025,
        "Selected qualitative examples, not representative of overall accuracy.\n"
        "Correctness is based on normalized exact-match scoring.",
        ha="center", fontsize=9, color=TEXT_2,
    )

    fig.subplots_adjust(
        left=0.02, right=0.98,
        top=0.86, bottom=0.07,
        hspace=0.08, wspace=0.10,
    )

    out.parent.mkdir(parents=True, exist_ok=True)

    for extension in (".png", ".pdf"):
        path = out.with_suffix(extension)
        fig.savefig(
            path, dpi=300,
            facecolor=SURFACE,
            bbox_inches="tight",
        )
        print(f"Saved: {path}")

    plt.close(fig)


def main():
    args = argparse.ArgumentParser()

    args.add_argument(
        "--out",
        type=Path,
        default=Path("figures/example_predictions.png"),
    )

    options = args.parse_args()

    labels = {
        r["id"]: r for r in read_test_subset()
    }

    clean = compare(
        read_predictions(
            PREDICTIONS / "curriculum_imagenet_clean.jsonl"
        ),
        read_predictions(
            PREDICTIONS / "gemini_clean.jsonl"
        ),
        labels,
    )

    degraded = compare(
        read_predictions(
            PREDICTIONS / "robustness/curriculum_imagenet.jsonl"
        ),
        read_predictions(
            PREDICTIONS / "robustness/gemini.jsonl"
        ),
        labels,
    )

    print(f"Shared clean predictions: {len(clean)}")
    print(f"Shared degraded predictions: {len(degraded)}")

    examples = select_examples(clean, degraded)

    if not examples:
        raise ValueError("No suitable examples found")

    print(f"Selected {len(examples)} examples")

    fetch_images(examples, labels)
    plot(examples, options.out)


if __name__ == "__main__":
    main()
