# The robustness test set: a fixed, difficulty-balanced slice of the test subset, degraded by every kind at three strengths
# and saved once (run: python -m ours.robustness_set --images /content/test_subset --out /content/robustness).

import argparse
import csv
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

from ours.degrade import KINDS, degrade
from ours.test_splits import read_test_subset, slice_ids, write_test_subset

STRENGTHS = (0.33, 0.67, 1.0)
PER_DIFFICULTY = 167


# Folder and id prefix for one condition, e.g. blur_0.67.
def condition_name(kind, strength):
    return f"{kind}_{strength:.2f}"


# Seed from the image and condition only, so every run (and every machine) makes the same image.
def image_seed(image_id, kind, strength):
    return zlib.crc32(f"{image_id}/{condition_name(kind, strength)}".encode())


# Degrades every chosen image under every condition; writes the images, one manifest for predict.py, and the labels.
def build(rows, images, out, kinds=KINDS, strengths=STRENGTHS):
    out.mkdir(parents=True, exist_ok=True)
    write_test_subset(rows, out / "labels.tsv")
    clean = {r["id"]: np.array(Image.open(images[r["id"]]).convert("L")) for r in rows}
    with open(out / "manifest.tsv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["id", "path", "degradation", "strength"])
        for kind in kinds:
            for strength in strengths:
                name = condition_name(kind, strength)
                (out / name).mkdir(exist_ok=True)
                for r in rows:
                    image = degrade(clean[r["id"]], kind, strength, image_seed(r["id"], kind, strength))
                    Image.fromarray(image).save(out / name / f"{r['id']}.png")
                    writer.writerow([f"{name}/{r['id']}", f"{name}/{r['id']}.png", kind, strength])
                print(f"{name}: {len(rows)} images")


def main():
    parser = argparse.ArgumentParser(description="Build the saved robustness test set.")
    parser.add_argument("--images", type=Path, required=True, help="the exported test subset (ours.test_splits --export)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-difficulty", type=int, default=PER_DIFFICULTY)
    args = parser.parse_args()

    rows = read_test_subset()
    picked = slice_ids(rows, args.per_difficulty)
    rows = [r for r in rows if r["id"] in picked]
    images = {p.stem: p for p in args.images.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    missing = [r["id"] for r in rows if r["id"] not in images]
    if missing:
        raise SystemExit(f"{len(missing)} chosen images are not in {args.images}, e.g. {missing[0]}")
    build(rows, images, args.out)
    print(f"wrote {len(rows)} images x {len(KINDS) * len(STRENGTHS)} conditions to {args.out}")


if __name__ == "__main__":
    main()
