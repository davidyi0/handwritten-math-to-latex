# Robustness scores: python -m ours.robustness_scores FILE... --labels ROBUST/labels.tsv --out DIR. Clean and degraded
# prediction files in (any order; the first model seen is the reference), a CSV of every model x condition and the figure out.

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from ours.degrade import KINDS, TEST_KINDS
from ours.plot_curves import COLORS, GRID, NAMES, SPARE_COLORS, SURFACE, TEXT, TEXT_2
from ours.scoring import NAMES as METRICS
from ours.scoring import confidence_interval, line_up, paired_difference, read_predictions, scores
from ours.test_splits import read_test_subset, slice_ids

TITLES = {"shadow": "Shadow", "low_light": "Low light", "tilt": "Tilt", "blur": "Blur", "low_res": "Low resolution",
          "jpeg": "JPEG compression", "noise": "Sensor noise"}


# Records grouped by model and condition, each id cut back to the test image's id (degraded ids are "condition/id").
def group(files):
    groups, models = defaultdict(list), []
    for path in files:
        for r in read_predictions(path):
            if r["model"] not in models:
                models.append(r["model"])
            condition = (r.get("degradation") or "none", round(float(r.get("strength") or 0.0), 2))
            groups[r["model"], condition].append({**r, "id": r["id"].rsplit("/", 1)[-1]})
    return groups, models


# One CSV row per model and condition: all metrics with exact match's interval, and exact match minus the reference model's.
def score_all(groups, models, rows):
    table, aligned = [], {}
    for (model, condition), records in groups.items():
        _, references, predictions, missing = line_up(records, rows)
        aligned[model, condition] = (references, predictions)
        values = scores(references, predictions)
        low, high = confidence_interval(references, predictions)[0]
        table.append({"model": model, "degradation": condition[0], "strength": condition[1], "n": len(rows),
                      "missing": missing, **{m: round(v * 100, 2) for m, v in zip(METRICS, values)},
                      "exact_low": round(low * 100, 2), "exact_high": round(high * 100, 2)})
    reference = models[0]
    for row in table:
        condition = (row["degradation"], row["strength"])
        if row["model"] == reference or (reference, condition) not in aligned:
            continue
        references, base = aligned[reference, condition]
        _, predictions = aligned[row["model"], condition]
        low, high = paired_difference(references, base, predictions)[0]
        row[f"exact_minus_{reference}"] = round(row["exact"] - scores(references, base)[0] * 100, 2)
        row["diff_low"], row["diff_high"] = round(low * 100, 2), round(high * 100, 2)
    order = {m: k for k, m in enumerate(models)}
    kinds = {k: n for n, k in enumerate(("none",) + KINDS)}
    return sorted(table, key=lambda r: (kinds.get(r["degradation"], 99), r["strength"], order[r["model"]]))


# One panel per degradation: exact match against strength (0 = the same images, clean), a line and 95% band per model.
def plot(table, models, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(12, 6), sharey=True, facecolor=SURFACE)
    spare = iter(SPARE_COLORS)
    colors = {m: COLORS.get(m) or next(spare) for m in models}
    clean = {r["model"]: r for r in table if r["degradation"] == "none"}
    for ax, kind in zip(axes.flat, KINDS):
        ax.set_facecolor(SURFACE)
        for model in models:
            points = ([clean[model]] if model in clean else []) + [r for r in table if r["model"] == model and r["degradation"] == kind]
            if len(points) < 2:
                continue
            xs = [r["strength"] for r in points]
            ax.fill_between(xs, [r["exact_low"] for r in points], [r["exact_high"] for r in points], color=colors[model],
                            alpha=0.12, linewidth=0)
            ax.plot(xs, [r["exact"] for r in points], color=colors[model], linewidth=2, marker="o", markersize=4,
                    markeredgecolor=SURFACE, markeredgewidth=1, label=NAMES.get(model, model))
        ax.set_title(TITLES[kind] + (" (unseen in training)" if kind in TEST_KINDS else ""), fontsize=10, color=TEXT)
        ax.set_xticks([0, 0.33, 0.67, 1.0], ["clean", "0.33", "0.67", "1"])
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT_2, labelsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Exact match (%)", color=TEXT_2)
    for ax in axes[1]:
        ax.set_xlabel("Degradation strength", color=TEXT_2)
    legend_ax = axes.flat[len(KINDS)]
    legend_ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    legend = legend_ax.legend(handles, labels, frameon=False, loc="center", fontsize=9)
    for t in legend.get_texts():
        t.set_color(TEXT)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Score clean and degraded predictions on the robustness slice.")
    parser.add_argument("files", nargs="+", type=Path, help="prediction files; clean ones are scored on the same images")
    parser.add_argument("--labels", type=Path, required=True, help="labels.tsv written by ours.robustness_set")
    parser.add_argument("--out", type=Path, required=True, help="folder for robustness_scores.csv and robustness.png")
    parser.add_argument("--per-difficulty", type=int, help="score only slice_ids(..., N), e.g. the images Gemini saw")
    parser.add_argument("--name", default="robustness", help="file names: NAME_scores.csv and NAME.png")
    args = parser.parse_args()

    rows = read_test_subset(args.labels)
    if args.per_difficulty:
        keep = slice_ids(read_test_subset(), args.per_difficulty)
        rows = [r for r in rows if r["id"] in keep]
    groups, models = group(args.files)
    table = score_all(groups, models, rows)
    args.out.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for r in table for k in r))
    with open(args.out / f"{args.name}_scores.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(table)

    print(f"exact match (%) on {len(rows)} images; reference model: {models[0]}")
    print(f"{'condition':<16}" + "".join(f"{m[:20]:>22}" for m in models))
    by_condition = defaultdict(dict)
    for r in table:
        by_condition[r["degradation"], r["strength"]][r["model"]] = r
    for (kind, strength), found in by_condition.items():
        cells = []
        for m in models:
            r = found.get(m)
            if r is None:
                cells.append(f"{'-':>22}")
                continue
            diff = f" ({r[f'exact_minus_{models[0]}']:+.1f})" if f"exact_minus_{models[0]}" in r else ""
            flag = "*" if "diff_low" in r and (r["diff_low"] > 0 or r["diff_high"] < 0) else " "
            cells.append(f"{r['exact']:.1f}{diff}{flag}".rjust(22))
        print(f"{'clean' if kind == 'none' else f'{kind} {strength:.2f}':<16}" + "".join(cells))
    missing = [f"{r['model']} {r['degradation']} {r['strength']}: {r['missing']}" for r in table if r["missing"]]
    if missing:
        print("missing predictions (scored as wrong):", "; ".join(missing))
    print("* the paired 95% interval for the difference excludes zero")
    plot(table, models, args.out / f"{args.name}.png")
    print(f"wrote {args.out / f'{args.name}_scores.csv'} and {args.out / f'{args.name}.png'}")


if __name__ == "__main__":
    main()
