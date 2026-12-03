# Gemini predictions in predict.py's record format: python -m ours.gemini_predict --images DIR [--manifest TSV] --out FILE.
# Several images per request (the free tier limits requests per day); reruns resume and retry images that failed.

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path

from ours.test_splits import read_test_subset, slice_ids

DEFAULT_MODEL = "gemini-2.5-flash-lite"
MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
PROMPT = r"""Each numbered image above is a photo of one handwritten math expression.
Transcribe each one into LaTeX exactly as written: do not solve, simplify, correct or complete it.
Write only the expression: no $ signs, no \[ \], no \begin environments, no words.
Use \frac (not \dfrac), \times and \div for those signs, and ^ { } and _ { } for scripts. If a symbol is unclear, give your best guess.
Answer with a JSON list, one entry per image, in order: [{"image": 1, "latex": "..."}, {"image": 2, "latex": "..."}]"""
WRAPPERS = re.compile(r"^(\$\$|\$|\\\[|\\\()\s*|\s*(\$\$|\$|\\\]|\\\))$")


# (id, path, degradation, strength) for every image: from a manifest (like predict.py's) or every image in the folder.
def list_items(images, manifest, per_difficulty):
    if manifest:
        with open(manifest, encoding="utf-8", newline="") as f:
            items = [(r["id"], images / r["path"], r.get("degradation") or "none", float(r.get("strength") or 0.0))
                     for r in csv.DictReader(f, delimiter="\t")]
    else:
        items = [(p.stem, p, "none", 0.0) for p in sorted(images.iterdir()) if p.suffix.lower() in MIME]
    if per_difficulty:
        keep = slice_ids(read_test_subset(), per_difficulty)
        items = [it for it in items if it[0].rsplit("/", 1)[-1] in keep]
    return items


# Strips code fences, math delimiters and display-only commands Gemini adds around an expression.
def clean(latex):
    latex = re.sub(r"^```\w*|```$", "", latex.strip()).strip()
    latex = WRAPPERS.sub("", latex).strip()
    latex = re.sub(r"\\[dt]frac\b", r"\\frac", latex)
    return latex.replace(r"\displaystyle", "").strip()


# One request for a batch of images; returns one cleaned prediction (or None if Gemini skipped it) per image.
def ask(client, model, batch):
    from google.genai import types

    contents = []
    for k, (_, path, _, _) in enumerate(batch, 1):
        contents += [f"Image {k}:", types.Part.from_bytes(data=path.read_bytes(), mime_type=MIME[path.suffix.lower()])]
    contents.append(PROMPT)
    config = types.GenerateContentConfig(temperature=0, response_mime_type="application/json")
    response = client.models.generate_content(model=model, contents=contents, config=config)
    text = re.sub(r"^```\w*|```$", "", (response.text or "").strip())
    answers = {int(a["image"]): clean(str(a["latex"])) for a in json.loads(text)}
    return [answers.get(k) for k in range(1, len(batch) + 1)]


def record(item, model, prediction, latency, batch_size, error=None):
    rec = {"id": item[0], "model": model, "condition": "clean" if item[2] == "none" else "degraded",
           "degradation": item[2], "strength": item[3], "prediction": prediction or "",
           "latency_s": round(latency, 4), "batch_size": batch_size}
    if error:
        rec["error"] = error
    return rec


# Keeps the finished records in `out` and drops failed ones, so this run retries them; returns the finished ids.
def resume(out):
    if not out.exists():
        return set()
    with open(out, encoding="utf-8") as f:
        kept = [r for r in (json.loads(line) for line in f if line.strip()) if "error" not in r]
    with open(out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in kept)
    return {r["id"] for r in kept}


def main():
    parser = argparse.ArgumentParser(description="Write Gemini predictions as JSON lines.")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="TSV with id, path (relative to --images), degradation, strength")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--name", default="gemini", help="model name in the records")
    parser.add_argument("--per-difficulty", type=int, help="only the test images in slice_ids(..., N)")
    parser.add_argument("--per-request", type=int, default=10)
    parser.add_argument("--rpm", type=float, default=10, help="requests per minute to stay under")
    parser.add_argument("--limit", type=int, help="only the first N images (for quick checks)")
    args = parser.parse_args()

    from google import genai

    items = list_items(args.images, args.manifest, args.per_difficulty)[: args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = resume(args.out)
    todo = [it for it in items if it[0] not in done]
    print(f"{len(items)} images, {len(done)} already in {args.out}, {len(todo)} to go, model {args.model}")
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    last, requests, failed = 0.0, 0, 0
    with open(args.out, "a", encoding="utf-8") as f:
        for start in range(0, len(todo), args.per_request):
            batch = todo[start : start + args.per_request]
            answers, error = None, None
            for attempt in range(5):
                time.sleep(max(0.0, last + 60 / args.rpm - time.time()))
                last = time.time()
                try:
                    begin = time.perf_counter()
                    answers = ask(client, args.model, batch)
                    break
                except Exception as e:
                    message = str(e)
                    if "PerDay" in message:
                        print(f"daily request limit reached after {requests} requests; rerun after the daily reset, or turn on billing for the key, to continue")
                        return
                    error = message.splitlines()[0][:200] if message else type(e).__name__
                    rate_limited = "429" in message or "RESOURCE_EXHAUSTED" in message
                    if not rate_limited and attempt >= 1:
                        break
                    print(f"request failed ({error}); retrying")
                    time.sleep(60 if rate_limited else 5)
            latency = (time.perf_counter() - begin) / len(batch)
            requests += 1
            for k, item in enumerate(batch):
                prediction = answers[k] if answers else None
                problem = None if prediction is not None else (error or "no answer for this image")
                failed += problem is not None
                f.write(json.dumps(record(item, args.name, prediction, latency, len(batch), problem)) + "\n")
            f.flush()
            if requests % 10 == 0 or start + args.per_request >= len(todo):
                print(f"{start + len(batch)}/{len(todo)} images, {requests} requests, {failed} failed")
    print(f"wrote {len(todo)} records to {args.out} ({failed} failed; rerun to retry them)")


if __name__ == "__main__":
    main()
