"""Score normalized LaTeX predictions.

Exact-match rate: the percentage of predictions that match exactly.

Near-miss rates: the percentages of expressions within k token edits of the
reference for k = 1, 2, and 3. One edit is an insertion, deletion, or
substitution. Each threshold includes exact matches.

Character error rate (CER): the total edit distance divided by the total
number of reference characters, expressed as a percentage.
"""

import random
from ours.test_splits import TEST_SUBSET, read_test_subset
import numpy as np

SEED = 7
ROUNDS = 10000
CONFIDENCE_INTERVAL = 0.95


def exact_match(references, predictions):
    match_count = 0
    for i in range(len(references)):
        reference = references[i].split(" ")
        prediction = predictions[i].split(" ")
        if len(prediction) != len(reference):
            continue
        match = True
        for j in range(len(prediction)):
            if prediction[j] != reference[j]:
                match = False
                break
        if match:
            match_count += 1
    return match_count / len(references)


def edit_distance(reference, prediction):
    rows, cols = len(reference) + 1, len(prediction) + 1
    table = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        table[i][0] = i
    for j in range(cols):
        table[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            same = reference[i - 1] == prediction[j - 1]
            delete = table[i - 1][j] + 1
            insert = table[i][j - 1] + 1
            substitute = table[i - 1][j - 1] + (0 if same else 1)
            table[i][j] = min(delete, insert, substitute)
    return table[-1][-1]


def near_miss_rates(references, predictions, k):
    count = 0
    for i in range(len(references)):
        reference = references[i].split(" ")
        prediction = predictions[i].split(" ")
        ed = edit_distance(reference, prediction)
        if ed <= k:
            count += 1
    return count / len(references)


def character_error_rate(references, predictions):
    total_edits = 0
    total_characters = 0

    for i in range(len(references)):
        reference = references[i].replace(" ", "")
        prediction = predictions[i].replace(" ", "")
        ed = edit_distance(reference, prediction)
        total_edits += ed
        total_characters += len(reference)

    return total_edits / total_characters


def per_image_scores(references, predictions):
    rows = []

    for reference, prediction in zip(references, predictions):
        tokens = edit_distance(reference.split(), prediction.split())
        characters = edit_distance(
            reference.replace(" ", ""), prediction.replace(" ", "")
        )
        rows.append(
            [
                tokens == 0,
                tokens <= 1,
                tokens <= 2,
                tokens <= 3,
                characters,
                len(reference.replace(" ", "")),
            ]
        )
    return np.array(rows, dtype=float)


def confidence_interval(
    references, predictions, level=CONFIDENCE_INTERVAL, rounds=ROUNDS, seed=SEED
):
    scores = per_image_scores(references, predictions)

    rng = np.random.default_rng(seed)
    n = len(scores)
    results = []
    for _ in range(rounds):
        picked = scores[rng.integers(0, n, n)]
        results.append(
            [*picked[:, :4].mean(axis=0), picked[:, 4].sum() / picked[:, 5].sum()]
        )
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(results, [tail, 100 - tail], axis=0)
    return [(lo, hi) for lo, hi in zip(low, high)]


def paired_difference(
    references,
    predictions_a,
    predictions_b,
    level=CONFIDENCE_INTERVAL,
    rounds=ROUNDS,
    seed=SEED,
):
    scores_a = per_image_scores(references, predictions_a)
    scores_b = per_image_scores(references, predictions_b)

    rng = np.random.default_rng(seed)
    n = len(references)
    differences = []
    for _ in range(rounds):
        idx = rng.integers(0, n, n)
        a, b = scores_a[idx], scores_b[idx]
        differences.append(
            [
                *(b[:, :4].mean(axis=0) - a[:, :4].mean(axis=0)),
                b[:, 4].sum() / b[:, 5].sum() - a[:, 4].sum() / a[:, 5].sum(),
            ]
        )
    tail = (1 - level) * 100 / 2
    low, high = np.percentile(differences, [tail, 100 - tail], axis=0)

    return [(lo, hi) for lo, hi in zip(low, high)]


import argparse
import json
from pathlib import Path

from ours.normalize import normalize

NAMES = ["exact", "within1", "within2", "within3", "cer"]


def read_predictions(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# Pairs each image in `rows` (default: the whole test subset) with its prediction
def line_up(records, rows=None):
    found = {record["id"]: record for record in records}
    if len(found) != len(records):
        raise ValueError("an image appears more than once in this file")
    ids, references, predictions, missing = [], [], [], 0
    for row in read_test_subset() if rows is None else rows:
        record = found.get(row["id"])
        if record is None:
            missing += 1
            text = ""
        elif "error" in record:
            text = ""
        else:
            text = record["prediction"]
        ids.append(row["id"])
        references.append(normalize(row["label"]))
        predictions.append(normalize(text))
    return ids, references, predictions, missing


def scores(references, predictions):
    return [
        exact_match(references, predictions),
        *(near_miss_rates(references, predictions, k) for k in (1, 2, 3)),
        character_error_rate(references, predictions),
    ]


def report(name, references, predictions):
    intervals = confidence_interval(references, predictions)
    print(name)
    for metric, value, (low, high) in zip(
        NAMES, scores(references, predictions), intervals
    ):
        print(f"{metric:<8}{value:8.2%}   95% [{low:7.2%},{high:7.2%}]")


def main():
    parser = argparse.ArgumentParser(
        description="Score prediction files against the test subset."
    )
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument(
        "--labels",
        type=Path,
        default=TEST_SUBSET,
        help="TSV of the images to score, e.g. easy_labels.tsv from ours.split_by_difficulty (default: all 2,000)",
    )
    args = parser.parse_args()

    rows = read_test_subset(args.labels)
    print(f"scoring on {args.labels.name}: {len(rows)} images")
    runs = []
    for path in args.files:
        records = read_predictions(path)
        ids, references, predictions, missing = line_up(records, rows)
        name = records[0]["model"] if records else path.stem

        print(f"\n{path.name}: {len(records)} records, {missing} missing")
        report(name, references, predictions)
        runs.append((name, references, predictions))

    first_name, references, first = runs[0]

    for name, _, predictions in runs[1:]:
        observed = [
            b - a
            for a, b in zip(
                (scores(references, first)), scores(references, predictions)
            )
        ]
        print(f"\n{name} minus {first_name} (paired, same images)")

        for metric, change, (low, high) in zip(
            NAMES, observed, paired_difference(references, first, predictions)
        ):
            print(f"  {metric:<8} {change:+8.2%} [{low:+7.2%}, {high:+7.2%}] ")


if __name__ == "__main__":
    main()
