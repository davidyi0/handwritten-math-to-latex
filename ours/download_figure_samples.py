
from pathlib import Path
import json
from datasets import load_dataset

from ours.config import HME100K_HF_REPO, HME100K_REVISION

# Stream the same dataset version used by our team
dataset = load_dataset(
    HME100K_HF_REPO,
    revision=HME100K_REVISION,
    split="train",
    streaming=True
)

output = Path("figure_samples")
output.mkdir(exist_ok=True)

metadata = []

# Download 10 genuine handwritten expressions
for i, sample in enumerate(dataset.take(10)):
    image = sample["image"].convert("RGB")
    filename = f"sample_{i:02d}.png"

    image.save(output / filename)

    metadata.append({
        "filename": filename,
        "original_path": sample["image_path"],
        "label": sample["label"]
    })

    print(f"Saved {filename}: {sample['label']}")

# Preserve the original dataset paths and LaTeX labels
with open(output / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("Download complete!")
