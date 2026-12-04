"""Prepare V* Bench and HR-Bench datasets into a common format, 
so agent will be fed with the same type of prompt.

Usage:
    python -m scripts.prepare_data --limit 1 # up to 6 is allowed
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
from look_closer.data import save_jsonl_manifest
from look_closer.types import Sample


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

    name = hashlib.sha256(raw).hexdigest() + "." + extension
    path = OUTPUT / "images" / dataset / name

    path.parent.mkdir(parents=True, exist_ok=True)

    if not path.exists():
        path.write_bytes(raw)

    return path.as_posix()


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

    if set(options) != set("ABCD") or answer not in options:
        raise ValueError("Invalid V* options or answer")

    return Sample(
        sample_id="vstar_" + str(row["question_id"]),
        dataset="vstar_bench",
        split="test",
        image_path=save_image(raw, "vstar_bench"),
        question="\n".join(question).strip(),
        options=options,
        answer=answer,
        category=row["category"]
    )


def hr_sample(row, version) -> Sample:
    """Convert an HR-Bench sample into the common sample format for the agent."""
    
    dataset = "hr_bench_" + version
    options = {key: row[key] for key in "ABCD"}
    answer = row["answer"].strip().upper()

    if answer not in options:
        raise ValueError("Invalid HR-Bench answer")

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


def load_vstar(limit):
    with urlopen(VSTAR + "test_questions.jsonl", timeout=20) as response:
        rows = [json.loads(line) for line in islice(response, limit)]

    for row in rows:
        with urlopen(VSTAR + quote(row["image"], safe="/"), timeout=20) as response:
            yield vstar_sample(row, response.read())


def load_hr(version, limit):
    csv.field_size_limit(64 * 1024 * 1024)

    with urlopen(HR + f"hr_bench_{version}.tsv", timeout=20) as response:
        with io.TextIOWrapper(response, encoding="utf-8-sig", newline="") as text:
            for row in islice(csv.DictReader(text, delimiter="\t"), limit):
                yield hr_sample(row, version)


def main():
    """Prepare samples from both benchmarks and save them into a common manifest."""
    
    parser = argparse.ArgumentParser()
    
    # for not it only supports limits(1,6) -> (3, 15)
    # python -m scripts.prepare_data --limit 10 | ERROR 
    parser.add_argument("--limit", type=int, default=2, choices=range(1, 6))
    args = parser.parse_args()

    samples = []

    sources = [
        ("V* Bench", load_vstar(args.limit)),
        ("HR-Bench 4K", load_hr("4k", args.limit)),
        ("HR-Bench 8K", load_hr("8k", args.limit))
    ]

    for name, rows in sources:
        print("Reading:", name, flush=True)

        for sample in rows:
            samples.append(sample)
            print(name, sample.sample_id, "OK", flush=True)

    save_jsonl_manifest(samples, OUTPUT / "manifest.jsonl")
    print(f"Saved {len(samples)} smoke samples")


if __name__ == "__main__":
    main()