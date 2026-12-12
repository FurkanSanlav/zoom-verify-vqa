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


def classify_error(record: dict[str, Any], coverage_threshold = 0.5) -> str:
    """Assign a heuristic error category to an evaluation record.

    Categories:
    - "correct": prediction matches ground truth.
    - "invalid_response": model returned an invalid answer or action.
    - "baseline_error": incorrect prediction from a non-agent baseline.
    - "search": one or more ground truth boxes were insufficiently covered.
    - "stopping": premature stopping or budget exhaustion.
    - "perception": target regions were covered, but the prediction was incorrect.
    - "needs_manual_audit": insufficient evidence for reliable classification,
      including ambiguous verifier rejections or missing ground truth boxes.

    These categories are heuristic indicators, not definitive causes of failure.
    """
    if record.get("correct"):
        return "correct"
    if record.get("stop_reason") == "invalid_response":
        return "invalid_response"
    if record.get("arm") in (
        "single_pass",
        "fixed_tiling",
        "oracle_crop",
    ):
        return "baseline_error"

    steps = record.get("steps") or []
    visited = [BBox.from_list(b) for b in record.get("visited_regions", [])]
    # Exclude the full image when evaluating targeted search.
    zoomed_crops = [b for b in visited if b.area() < 0.99]
    stop_reason = str(record.get("stop_reason", ""))

    budget_ended = stop_reason in (
        "forced_at_budget",
        "budget_exhausted",
    )

    # Verifier/tool failure: detector was queried or gated an answer and returned empty.
    verifier_rejected = any(
        "unverified_entities" in str(s.get("verifier_note", ""))
        or "no_detector_confirmation" in str(s.get("verifier_note", ""))
        or "missing_target_entities" in str(s.get("verifier_note", ""))
        or "detector_unavailable" in str(s.get("verifier_note", ""))
        for s in steps
    )

    gt_boxes = record.get("gt_bboxes") or []

    if not gt_boxes and record.get("gt_bbox") is not None:
        gt_boxes = [record["gt_bbox"]]

    if gt_boxes:
        # Each target must be covered by at least one zoomed crop.
        hit = all(
            any(
                crop.intersection_over_target(BBox.from_list(box)) >= coverage_threshold
                for crop in zoomed_crops
            )
            for box in gt_boxes
        )
        if not hit:
            if not zoomed_crops and not budget_ended:
                return "stopping"
            return "search"
        if verifier_rejected:
            return "needs_manual_audit"
        if budget_ended:
            return "stopping"
        return "perception"

    # Without GT boxes (HR-Bench), flag clear structural failures; audit rest manually.
    if verifier_rejected:
        return "needs_manual_audit"
    if not zoomed_crops or budget_ended:
        return "stopping"
    return "needs_manual_audit"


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
