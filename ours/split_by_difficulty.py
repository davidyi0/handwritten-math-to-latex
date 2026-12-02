# Copies the test subset's labels and each prediction file into easy / medium / hard files, so each difficulty level can be scored on its own.

import argparse
import json
from collections import Counter
from pathlib import Path

from ours.test_splits import DIFFICULTY, read_test_subset, write_test_subset


# Writes <level>_labels.tsv for each level, in the test subset's format
def split_labels(rows, out_dir):
    for level in DIFFICULTY:
        write_test_subset(
            [row for row in rows if row["difficulty"] == level],
            out_dir / f"{level}_labels.tsv",
        )
    return {row["id"]: row["difficulty"] for row in rows}


# Copies each line of a prediction file, unchanged, into <file name>_<level>.jsonl.
# Returns the number of lines per level, and how many were left out because their image is not in the subset.
def split_predictions(path, level_of, out_dir):
    kept = {level: [] for level in DIFFICULTY}
    outside = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            level = level_of.get(json.loads(line)["id"])                       
            if level is None:
                outside += 1                                                   
            else:
                kept[level].append(line if line.endswith("\n") else line + "\n") 
    for level, lines in kept.items():
        (out_dir / f"{path.stem}_{level}.jsonl").write_text(
            "".join(lines),
            encoding="utf-8",
            newline="\n",
        )
    return {level: len(lines) for level, lines in kept.items()}, outside


def main():
    parser = argparse.ArgumentParser(description="Copy labels and predictions into easy / medium / hard files.")
    parser.add_argument("files", nargs="+", type=Path, help="prediction files (JSON lines)")
    parser.add_argument("--out", type=Path, help="default: by_difficulty/ next to the first prediction file")
    args = parser.parse_args()

    out_dir = args.out or args.files[0].parent / "by_difficulty"                
    out_dir.mkdir(parents=True, exist_ok=True)
    level_of = split_labels(read_test_subset(), out_dir)                        
    sizes = Counter(level_of.values())
    print(f"labels in {out_dir}: " + ", ".join(f"{level} {sizes[level]}" for level in DIFFICULTY))
    for path in args.files:
        counts, outside = split_predictions(path, level_of, out_dir)
        parts = [f"{level} {counts[level]}" for level in DIFFICULTY] + [f"not in the subset {outside}"]
        print(f"{path.name}: " + ", ".join(parts))


if __name__ == "__main__":
    main()
