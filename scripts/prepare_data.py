"""
Prepare V* Bench and HR-Bench datasets into a common format, 
so agent will be fed with the same type of prompt.

Usage:
    python -m scripts.prepare_data --limit n: int
"""

import argparse
import base64
import csv
import hashlib
import io
import json
import re
from itertools import islice
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from PIL import Image
from look_closer.data import save_jsonl_manifest, grouped_dev_test_split
from look_closer.types import Sample, BBox


VSTAR = "https://huggingface.co/datasets/craigwu/vstar_bench/resolve/main/"
HR = "https://huggingface.co/datasets/DreamMr/HR-Bench/resolve/main/"

OUTPUT = Path("data/smoke")

def save_image(raw, dataset):
    with Image.open(io.BytesIO(raw)) as image:
        extension = {
            "JPEG": "jpg",
            "PNG": "png",
            "WEBP": "webp"
        }[image.format]
        image.verify()

    # Use a content hash to avoid storing duplicate images.
    name = hashlib.sha256(raw).hexdigest() + "." + extension
    path = OUTPUT / "images" / dataset / name

    path.parent.mkdir(parents=True, exist_ok=True)

    if not path.exists():
        path.write_bytes(raw)

    return path.as_posix()


def load_vstar_bboxes(row, image_size):
    """Load and normalize the original V* target boxes."""

    annotation_path = Path(row["image"]).with_suffix(".json").as_posix()

    with urlopen(VSTAR + quote(annotation_path, safe="/"), timeout=20) as response:
        annotation = json.load(response)

    w, h = image_size
    boxes = []

    # Convert pixel [x, y, width, height] to normalized corner coordinates.
    for x, y, bw, bh in annotation["bbox"]:
        if bw <= 0 or bh <= 0:
            raise ValueError(f"Invalid target box: {annotation_path}")

        box = BBox(x / w, y / h, (x + bw) / w, (y + bh) / h).clamp()

        if box.area() <= 0:
            raise ValueError(f"Empty target box: {annotation_path}")

        boxes.append(box)

    return boxes


def vstar_sample(row, raw) -> Sample:
    """Convert a V* Bench sample into the common sample format for the agent."""
    
    lines = row["text"].splitlines()
    options = {}
    question = []

    for line in lines:
        match = re.fullmatch(r"\(([A-D])\)\s*(.+)", line.strip())

        if match:
            options[match[1]] = match[2]
        elif not options:
            question.append(line)

    answer = row["label"].strip().upper()

    # V* Bench contains both two-option and four-option questions.
    if len(options) < 2 or answer not in options:
        raise ValueError("Invalid V* options or answer")

    with Image.open(io.BytesIO(raw)) as image:
        boxes = load_vstar_bboxes(row, image.size)
    
    return Sample(
        sample_id="vstar_" + str(row["question_id"]),
        dataset="vstar_bench",
        split="test",
        image_path=save_image(raw, "vstar_bench"),
        question="\n".join(question).strip(),
        options=options,
        answer=answer,
        category=row["category"],
        gt_bbox=boxes[0] if len(boxes) == 1 else None,
        gt_bboxes=boxes
    )


def hr_sample(row, version) -> Sample:
    """Convert an HR-Bench sample into the common sample format for the agent."""
    
    dataset = "hr_bench_" + version
    options = {key: row[key] for key in "ABCD"}
    answer = row["answer"].strip().upper()

    if answer not in options:
        raise ValueError("Invalid HR-Bench answer")

    # HR-Bench stores images as Base64-encoded strings in TSV files.
    raw = base64.b64decode(row["image"], validate=True)

    return Sample(
        sample_id="hr" + version + "_" + str(row["index"]),
        dataset=dataset,
        split="test",
        image_path=save_image(raw, dataset),
        question=row["question"],
        options=options,
        answer=answer,
        category=row["category"]
    )


def load_vstar(limit: int):
    with urlopen(VSTAR + "test_questions.jsonl", timeout=20) as response:
        rows = [json.loads(line) for line in islice(response, limit)]

    for row in rows:
        with urlopen(VSTAR + quote(row["image"], safe="/"), timeout=20) as response:
            yield vstar_sample(row, response.read())


def load_hr(version, limit):
    csv.field_size_limit(64 * 1024 * 1024) # 64 MiB per field

    with urlopen(HR + f"hr_bench_{version}.tsv", timeout=20) as response:
        with io.TextIOWrapper(response, encoding="utf-8-sig", newline="") as text:
            for row in islice(csv.DictReader(text, delimiter="\t"), limit):
                yield hr_sample(row, version)


def main():
    """Prepare samples from both benchmarks and save them into a common manifest."""
    
    global OUTPUT
    parser = argparse.ArgumentParser()
    
    # --limit's range been removed
    # Allow either limited sampling or full dataset preparation.
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int, default=2)
    selection.add_argument("--all", action="store_true")

    parser.add_argument("--dev-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    
    args = parser.parse_args()
    
    if args.limit <= 0:
        parser.error("--limit must be positive")

    if not 0 <= args.dev_ratio < 1:
        parser.error("--dev-ratio must be in [0, 1)")

    # Keep smoke samples separate from the full experiment dataset.
    limit = None if args.all else args.limit 
    OUTPUT = args.output or Path("data" if args.all else "data/smoke")

    samples = []

    sources = [
        ("V* Bench", load_vstar(limit)),
        ("HR-Bench 4K", load_hr("4k", limit)),
        ("HR-Bench 8K", load_hr("8k", limit))
    ]

    for name, rows in sources:
        print("Reading:", name, flush=True)

        for sample in rows:
            samples.append(sample)
            print(name, sample.sample_id, "OK", flush=True)
    
    # Keep related samples together to prevent data leakage.
    dev, test = grouped_dev_test_split(
        samples,
        args.dev_ratio,
        args.seed
    )
    
    save_jsonl_manifest(dev + test, OUTPUT / "manifest.jsonl")

    print(f"Total samples: {len(samples)}")
    print(f"Dev samples: {len(dev)}")
    print(f"Test samples: {len(test)}")


if __name__ == "__main__":
    main()