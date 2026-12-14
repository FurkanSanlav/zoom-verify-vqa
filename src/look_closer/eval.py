"""
Evaluation metrics, cost/Pareto statistics, and heuristic error taxonomy.
Pathfinder B owns plotting (accuracy-vs-cost Pareto curves) and manual HR-Bench audits.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from look_closer.types import BBox


def load_results_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).resolve().open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def classify_error(record: dict[str, Any], coverage_threshold=0.5) -> str:
    """Heuristic failure labels, not proven root causes.

    Correct intermediate answers rejected by a gate are evidence of a possible
    verifier or stopping failure. Budget exhaustion alone is not a failure type.
    Without GT boxes or a clear trace signal, manual audit is required.
    """

    if record.get("correct"):
        return "correct"

    stop_reason = record.get("stop_reason", "")

    if stop_reason == "invalid_response":
        return "invalid_response"

    if record.get("arm") in ("single_pass", "fixed_tiling", "oracle_crop"):
        return "baseline_error"

    steps = record.get("steps") or []
    gt = str(record.get("ground_truth") or "").strip().upper()

    for step in reversed(steps):
        if step.get("action") != "answer":
            continue

        note = str(step.get("verifier_note") or "")
        option = str((step.get("args") or {}).get("option") or "").strip().upper()

        if note == "detector_unavailable":
            return "verifier"

        if not gt or option != gt:
            continue

        if note.startswith("unverified_entities:") or note in (
            "no_detector_confirmation",
            "no_detector_confirmation_yet",
        ):
            return "verifier"

        if note.startswith("confidence ") and " < threshold " in note:
            return "stopping"

    gt_boxes = record.get("gt_bboxes") or []

    if not gt_boxes and record.get("gt_bbox") is not None:
        gt_boxes = [record["gt_bbox"]]

    if not gt_boxes:
        return "needs_manual_audit"

    zoomed_crops = [
        box for region in record.get("visited_regions", [])
        if (box := BBox.from_list(region)).area() < 0.99
    ]

    hit = all(
        any(
            crop.intersection_over_target(BBox.from_list(box)) >= coverage_threshold
            for crop in zoomed_crops
        )
        for box in gt_boxes
    )

    if hit:
        return "perception"

    if not zoomed_crops and stop_reason in (
        "verified_confidence_and_detector",
        "accepted_without_detector_gate",
        "verified_accumulated_evidence",
    ):
        return "stopping"

    return "search"


def summarize_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute overall accuracy, per-dataset breakdown, cost metrics, and error counts."""

    n = len(records)
    if n == 0:
        return {"count": 0, "accuracy": 0.0}

    correct = sum(1 for r in records if r.get("correct"))
    total_calls = sum(int(r.get("vlm_calls", 0)) for r in records)
    total_in = sum(int(r.get("input_tokens", 0)) for r in records)
    total_out = sum(int(r.get("output_tokens", 0)) for r in records)
    total_time = sum(float(r.get("wall_time_s", 0.0)) for r in records)
    total_cost = sum(float(r.get("cost_usd", 0.0)) for r in records)

    by_dataset = defaultdict(list)
    errors = Counter()
    for r in records:
        by_dataset[str(r.get("dataset", "unknown"))].append(r)
        if not r.get("correct"):
            errors[classify_error(r)] += 1

    dataset_acc = {
        ds: round(sum(1 for x in items if x.get("correct")) / len(items), 4)
        for ds, items in sorted(by_dataset.items())
    }

    return {
        "count": n,
        "accuracy": round(correct / n, 4),
        "accuracy_by_dataset": dataset_acc,
        "mean_vlm_calls": round(total_calls / n, 3),
        "mean_input_tokens": round(total_in / n, 1),
        "mean_output_tokens": round(total_out / n, 1),
        "mean_wall_time_s": round(total_time / n, 3),
        "total_cost_usd": round(total_cost, 6),
        "error_breakdown": dict(errors),
    }


def pareto_frontier(summaries):
    """Identify non-dominated runs in terms of accuracy and input token cost."""

    frontier = []

    for run in summaries:
        # A run is dominated if another performs at least as well on both
        # metrics and strictly better on at least one.
        dominated = any(
            other["accuracy"] >= run["accuracy"]
            and other["mean_input_tokens"] <= run["mean_input_tokens"]
            and (
                other["accuracy"] > run["accuracy"]
                or other["mean_input_tokens"] < run["mean_input_tokens"]
            )
            for other in summaries
        )

        if not dominated:
            frontier.append(run)

    return sorted(frontier, key=lambda run: run["mean_input_tokens"])
