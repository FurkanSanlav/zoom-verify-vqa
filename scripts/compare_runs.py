#!/usr/bin/env python3
"""Compare result files from different runs on the same questions.

Prints accuracy per benchmark, which questions only one run got right (with a sign test),
the A/B/C/D answer distribution, first vs. final answers, and V* first-zoom coverage.

    python scripts/compare_runs.py --results outputs/fixed_tiling_test.jsonl outputs/agent_k4_test.jsonl
"""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from look_closer.eval import load_results_jsonl
from look_closer.types import BBox

# A first zoom "covers" a target when it contains at least this much of the target box.
COVER_FRACTION = 0.9


def load_run(path):
    """Read one results file into a dict: sample_id -> record."""
    run = {}
    for record in load_results_jsonl(path):
        run[record["sample_id"]] = record
    return run


def accuracy_by_dataset(run):
    """Accuracy over all questions and per benchmark, as {name: (accuracy, count)}."""
    right = {"all": 0}
    total = {"all": 0}
    for record in run.values():
        name = record["dataset"]
        if name not in total:
            right[name] = 0
            total[name] = 0
        total["all"] += 1
        total[name] += 1
        if record["correct"]:
            right["all"] += 1
            right[name] += 1

    result = {}
    for name, count in total.items():
        result[name] = (right[name] / count, count)
    return result


def sign_test(wins, losses):
    """Two-sided sign test: how likely a split at least this uneven is if both runs are equal."""
    count = wins + losses
    if count == 0:
        return 1.0
    # Probability of the bigger side getting this many or more, like coin flips.
    tail = 0
    for k in range(max(wins, losses), count + 1):
        tail += math.comb(count, k)
    return min(1.0, 2 * tail / 2**count)


def paired_counts(run_a, run_b, dataset=None):
    """Questions right only in run A, and right only in run B (shared questions only)."""
    only_a = 0
    only_b = 0
    for sample_id, record_a in run_a.items():
        if sample_id not in run_b:
            continue
        if dataset is not None and record_a["dataset"] != dataset:
            continue
        record_b = run_b[sample_id]
        if record_a["correct"] and not record_b["correct"]:
            only_a += 1
        if record_b["correct"] and not record_a["correct"]:
            only_b += 1
    return only_a, only_b


def answer_distribution(run):
    """How often each option was predicted, and how often it was the right answer."""
    picked = {}
    correct_answer = {}
    for record in run.values():
        prediction = record["prediction"]
        truth = record["ground_truth"]
        picked[prediction] = picked.get(prediction, 0) + 1
        correct_answer[truth] = correct_answer.get(truth, 0) + 1
    return picked, correct_answer


def first_vs_final(run):
    """For questions answered more than once: (first right?, final right?) -> count."""
    counts = {}
    for record in run.values():
        answers = []
        for step in record.get("steps") or []:
            if step["action"] == "answer":
                answers.append(step["args"]["option"])
        if len(answers) < 2:
            continue
        key = (answers[0] == record["ground_truth"], record["correct"])
        counts[key] = counts.get(key, 0) + 1
    return counts


def first_zoom_coverage(run):
    """On questions with target boxes: (first zoom covers a target, questions with boxes).

    Only for agent runs: a baseline's second region is a fixed tile, not a chosen zoom.
    """
    covered = 0
    with_boxes = 0
    for record in run.values():
        if not record.get("steps"):
            continue
        boxes = record.get("gt_bboxes") or []
        regions = record.get("visited_regions") or []
        # regions[0] is the full image; regions[1] is the first zoom.
        if not boxes or len(regions) < 2:
            continue
        with_boxes += 1
        first_zoom = BBox.from_list(regions[1])
        for box in boxes:
            if first_zoom.intersection_over_target(BBox.from_list(box)) >= COVER_FRACTION:
                covered += 1
                break
    return covered, with_boxes


def _print_run(name, run):
    """Print the single-run numbers for one results file."""
    print(f"=== {name} ({len(run)} questions)")
    for dataset, (accuracy, count) in sorted(accuracy_by_dataset(run).items()):
        print(f"  accuracy {dataset}: {accuracy:.3f} ({count})")

    picked, correct_answer = answer_distribution(run)
    for option in sorted(correct_answer):
        print(f"  option {option}: picked {picked.get(option, 0)}, correct answer {correct_answer[option]}")

    changes = first_vs_final(run)
    if changes:
        fixed = changes.get((False, True), 0)
        broken = changes.get((True, False), 0)
        print(f"  answered again: {sum(changes.values())} questions, fixed {fixed}, broken {broken}")

    covered, with_boxes = first_zoom_coverage(run)
    if with_boxes:
        print(f"  first zoom covers a target: {covered}/{with_boxes}")


def _print_pair(name_a, run_a, name_b, run_b):
    """Print the paired comparison of two results files, overall and per benchmark."""
    print(f"=== {name_a} vs {name_b}")
    datasets = []
    for record in run_a.values():
        if record["dataset"] not in datasets:
            datasets.append(record["dataset"])
    for dataset in [None] + sorted(datasets):
        only_a, only_b = paired_counts(run_a, run_b, dataset)
        label = dataset or "all"
        print(f"  {label}: right only in first {only_a}, only in second {only_b}, p = {sign_test(only_a, only_b):.3g}")


def main():
    parser = argparse.ArgumentParser(description="Compare result files from different runs.")
    parser.add_argument("--results", nargs="+", required=True, help="JSONL files; the first is the reference")
    args = parser.parse_args()

    runs = []
    for path in args.results:
        runs.append((Path(path).stem, load_run(path)))

    for name, run in runs:
        _print_run(name, run)

    # Compare every other file with the first one.
    reference_name, reference = runs[0]
    for name, run in runs[1:]:
        if set(run) != set(reference):
            print(f"Warning: {name} and {reference_name} have different questions; comparing shared ones.")
        _print_pair(name, run, reference_name, reference)


if __name__ == "__main__":
    main()
