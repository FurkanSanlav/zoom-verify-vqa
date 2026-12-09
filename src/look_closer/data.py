"""Dataset loaders for V* Bench & HR-Bench 4K/8K with deterministic dev/test splitting.

Track B (Efe) owns Hugging Face download verification and dataset-specific field mapping.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from look_closer.types import BBox, Sample
from dataclasses import replace


def stratified_dev_test_split(
    samples: list[Sample],
    dev_size: int,
    seed: int = 42
    ) -> tuple[list[Sample], list[Sample]]:
    """Deterministic seperation of samples into held-out dev and test splits by (dataset, category)."""
    
    # Check if OK: positive /\ not empty
    if dev_size <= 0 or not samples:
        return [], [
            Sample(**{**s.__dict__, "split": "test"}) for s in samples
        ]
        
    rng = random.Random(seed)
    
    # Group samples by dataset and category to preserve their distribution.
    buckets = defaultdict(list)
    
    for s in samples:
        buckets[(s.dataset, s.category)].append(s)

    total = len(samples)
    keys = sorted(buckets)

    # Reserve at least one test sample per group.
    capacity = {k: len(buckets[k]) - 1 for k in keys}
    target = min(dev_size, sum(capacity.values()))

    # Calculate the ideal proportional allocation for each group.
    quota = {k: target * len(buckets[k]) / total for k in keys}

    # Include at least one dev sample from each eligible group
    # when the available dev budget permits it.
    minimum = 1 if target >= sum(c > 0 for c in capacity.values()) else 0
    lower = {k: min(minimum, capacity[k]) for k in keys}

    counts = {
        k: min(capacity[k], max(lower[k], int(quota[k])))
        for k in keys
    }

    # THE ACTUAL CORRECTION PART OF THE ALGORITHM
    
    # Distribute remaining dev slots to the most underrepresented groups.
    while sum(counts.values()) < target:
        key = max(
            (k for k in keys if counts[k] < capacity[k]),
            key=lambda k: quota[k] - counts[k]
        )
        counts[key] += 1

    # Remove excess dev slots without violating minimum group coverage.
    while sum(counts.values()) > target:
        key = max(
            (k for k in keys if counts[k] > lower[k]),
            key=lambda k: counts[k] - quota[k]
        )
        counts[key] -= 1

    dev_samples = []
    test_samples = []

    # Shuffle each group deterministically and apply its final allocation.
    for key in keys:
        items = list(buckets[key])
        rng.shuffle(items)
        take = counts[key]

        for s in items[:take]:
            dev_samples.append(Sample(**{**s.__dict__, "split": "dev"}))

        for s in items[take:]:
            test_samples.append(Sample(**{**s.__dict__, "split": "test"}))

    return dev_samples, test_samples


def grouped_dev_test_split(samples, dev_ratio=0.2, seed=42):
    """Keep related samples together to prevent dev/test leakage."""

    if not 0 <= dev_ratio < 1:
        raise ValueError("Invalid dev ratio")

    parent = list(range(len(samples)))

    # Union-Find with path compression for identifying connected samples.
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]] # Path halving
            i = parent[i]
        return i

    # oof, the name so cool
    seen = {}

    # Connect samples sharing an image or an HR-Bench question.
    for i, s in enumerate(samples):
        keys = [("image", s.image_path)]

        if s.dataset in ("hr_bench_4k", "hr_bench_8k"):
            keys.append(
                ("hr_question", " ".join(s.question.casefold().split()))
            )

        for key in keys:
            if key in seen:
                parent[root(i)] = root(seen[key])
            else:
                seen[key] = i

    groups = defaultdict(list)

    for i, s in enumerate(samples):
        groups[root(i)].append(s)

    # Use one representative per group for stratified splitting.
    representatives = [
        replace(
            group[0],
            dataset="hr_bench"
            if group[0].dataset in ("hr_bench_4k", "hr_bench_8k")
            else group[0].dataset
        )
        for group in groups.values()
    ]

    dev_groups, _ = stratified_dev_test_split(
        representatives,
        round(len(groups) * dev_ratio),  # Group count, not sample count
        seed
    )

    dev_ids = {s.sample_id for s in dev_groups}
    dev, test = [], []

    # Assign every member of a group to the same split.
    for group in groups.values():
        split = "dev" if group[0].sample_id in dev_ids else "test"
        destination = dev if split == "dev" else test
        destination.extend(replace(s, split=split) for s in group)

    return dev, test


def load_jsonl_manifest(manifest_path: str | Path) -> list[Sample]:
    """Load pre-normalized samples from a local JSONL manifest."""
    
    path = Path(manifest_path).resolve()
    samples: list[Sample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            gt_raw = row.get("gt_bbox")
            samples.append(
                Sample(
                    sample_id=str(row["sample_id"]),
                    dataset=str(row["dataset"]),
                    split=str(row.get("split", "test")),
                    image_path=str(row["image_path"]),
                    question=str(row["question"]),
                    options={str(k).upper(): str(v) for k, v in row["options"].items()},
                    answer=str(row["answer"]).strip().upper(),
                    category=str(row.get("category", "")),
                    gt_bbox=BBox.from_list(gt_raw) if gt_raw is not None else None,
                    gt_bboxes=[BBox.from_list(b) for b in row.get("gt_bboxes", [])],
                )
            )
    return samples


def save_jsonl_manifest(samples: list[Sample], manifest_path: str | Path) -> None:
    """Persist normalized samples (including dev/test split labels) to JSONL."""
    
    path = Path(manifest_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with path.open("w", encoding="utf-8") as fh:
        for s in samples:
            rec = {
                "sample_id": s.sample_id,
                "dataset": s.dataset,
                "split": s.split,
                "image_path": s.image_path,
                "question": s.question,
                "options": s.options,
                "answer": s.answer,
                "category": s.category,
                "gt_bbox": s.gt_bbox.to_list() if s.gt_bbox else None,
                "gt_bboxes": [b.to_list() for b in s.gt_bboxes],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_dataset_split(
    *,
    data_dir: str | Path,
    split: str = "test",
    datasets: list[str] | None = None,
    limit: int | None = None,
    ) -> list[Sample]:
    """Load dev or test samples from `<data_dir>/manifest.jsonl`.

    Week 1 task (Track B / Efe): populate `data/manifest.jsonl` from Hugging Face
    (`craigwu/vstar_bench` and `DreamMr/HR-Bench`) and lock the stratified split.
    """
    
    manifest = Path(data_dir).resolve() / "manifest.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Dataset manifest not found at {manifest}. "
            "Prepare V* Bench & HR-Bench into data/manifest.jsonl first (see docs/INTERFACES.md)."
        )
    all_samples = load_jsonl_manifest(manifest)
    allowed = set(datasets) if datasets else None
    filtered = [ 
        s
        for s in all_samples
        if s.split == split and (allowed is None or s.dataset in allowed)
    ]
    return filtered[:limit] if limit is not None else filtered
