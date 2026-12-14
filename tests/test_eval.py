"""Unit tests for stratified dev/test splitting, evaluation summaries, and error taxonomy."""

import pytest

from look_closer.data import stratified_dev_test_split
from look_closer.eval import classify_error, summarize_results, pareto_frontier
from look_closer.types import Sample


def test_stratified_split_is_deterministic_and_disjoint():
    """The same seed gives the same dev set, and no sample is in both dev and test."""
    samples = []
    for i in range(40):
        if i < 20:
            dataset = "vstar_bench"
        else:
            dataset = "hr_bench_4k"
        if i % 2 == 0:
            category = "attribute"
        else:
            category = "spatial"
        samples.append(
            Sample(
                sample_id=f"s{i}",
                dataset=dataset,
                split="",
                image_path=f"img_{i}.jpg",
                question="q",
                options={"A": "1", "B": "2"},
                answer="A",
                category=category,
            )
        )
    dev1, test1 = stratified_dev_test_split(samples, dev_size=8, seed=42)
    dev2, test2 = stratified_dev_test_split(samples, dev_size=8, seed=42)

    dev1_ids = [sample.sample_id for sample in dev1]
    dev2_ids = [sample.sample_id for sample in dev2]
    test1_ids = [sample.sample_id for sample in test1]
    assert dev1_ids == dev2_ids
    assert len(dev1) == 8
    assert len(test1) == 32
    assert set(dev1_ids).isdisjoint(test1_ids)


def test_error_taxonomy_classifies_four_modes():
    """Test error classification using four synthetic failure scenarios."""

    # Search: the target box was never visited.
    search_err = {
        "correct": False,
        "gt_bbox": [0.8, 0.8, 0.9, 0.9],
        "visited_regions": [[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.35, 0.35]],
        "stop_reason": "verified_confidence_and_detector",
        "steps": [],
    }
    # Perception: the target was visited, but the model still misread it.
    perception_err = {
        "correct": False,
        "gt_bbox": [0.4, 0.4, 0.5, 0.5],
        "visited_regions": [[0.0, 0.0, 1.0, 1.0], [0.3, 0.3, 0.6, 0.6]],
        "stop_reason": "verified_confidence_and_detector",
        "steps": [],
    }
    # Verifier: the detector could not confirm the answer's entities.
    verifier_err = {
        "correct": False,
        "gt_bbox": [0.4, 0.4, 0.5, 0.5],
        "visited_regions": [[0.0, 0.0, 1.0, 1.0], [0.3, 0.3, 0.6, 0.6]],
        "stop_reason": "budget_exhausted",
        "ground_truth": "B",
        "steps": [
            {
                "action": "answer",
                "args": {"option": "B"},
                "verifier_note": "unverified_entities:red mug",
            }
        ],
    }
    # Stopping: the agent stopped without ever zooming in.
    stopping_err = {
        "correct": False,
        "gt_bbox": [0.4, 0.4, 0.5, 0.5],
        "visited_regions": [[0.0, 0.0, 1.0, 1.0]],
        "stop_reason": "accepted_without_detector_gate",
        "steps": [],
    }
    assert classify_error(search_err) == "search"
    assert classify_error(perception_err) == "perception"
    assert classify_error(verifier_err) == "verifier"
    assert classify_error(stopping_err) == "stopping"


def test_summarize_results():
    """Accuracy, mean calls and the error breakdown are computed over all records."""
    records = [
        {
            "dataset": "vstar_bench",
            "correct": True,
            "vlm_calls": 3,
            "input_tokens": 300,
            "output_tokens": 60,
            "wall_time_s": 1.2,
            "cost_usd": 0.001,
            "visited_regions": [[0.0, 0.0, 1.0, 1.0]],
            "gt_bbox": None,
            "steps": [],
        },
        {
            "dataset": "hr_bench_4k",
            "correct": False,
            "vlm_calls": 5,
            "input_tokens": 500,
            "output_tokens": 100,
            "wall_time_s": 2.0,
            "cost_usd": 0.002,
            "visited_regions": [[0.0, 0.0, 1.0, 1.0]],
            "gt_bbox": None,
            "stop_reason": "forced_at_budget",
            "steps": [],
        },
    ]
    summary = summarize_results(records)
    assert summary["count"] == 2
    assert summary["accuracy"] == pytest.approx(0.5)
    assert summary["mean_vlm_calls"] == 4.0
    assert summary["error_breakdown"]["needs_manual_audit"] == 1


def test_pareto_frontier():
    """Verify that dominated experimental configurations are excluded."""

    # Fixed tiling and K=8 are dominated by cheaper alternatives.
    runs = [
        {"arm": "single_pass", "accuracy": 0.6, "mean_input_tokens": 100},
        {"arm": "fixed_tiling", "accuracy": 0.6, "mean_input_tokens": 200},
        {"arm": "agent_k4", "accuracy": 0.8, "mean_input_tokens": 200},
        {"arm": "agent_k8", "accuracy": 0.8, "mean_input_tokens": 400},
    ]

    assert [r["arm"] for r in pareto_frontier(runs)] == [
        "single_pass", "agent_k4"
    ]


@pytest.mark.parametrize("arm", ["single_pass", "fixed_tiling"])
def test_baseline_error(arm):
    assert classify_error({
        "correct": False,
        "arm": arm,
    }) == "baseline_error"


def test_invalid_response():
    assert classify_error({
        "correct": False,
        "stop_reason": "invalid_response",
    }) == "invalid_response"

@pytest.mark.parametrize("option,note,expected", [
    ("A", "unverified_entities:mug", "perception"),
    ("B", "unverified_entities:mug", "verifier"),
    ("B", "confidence 0.20 < threshold 0.70", "stopping"),
    ("A", "confidence 0.20 < threshold 0.70", "perception"),
    ("A", "detector_unavailable", "verifier"),
    ("B", "no_detector_confirmation_yet", "verifier"),
])
def test_budget_exhausted_classification(option, note, expected):
    record = {
        "correct": False,
        "ground_truth": "B",
        "prediction": "A",
        "gt_bbox": [0.4, 0.4, 0.5, 0.5],
        "visited_regions": [
            [0, 0, 1, 1],
            [0.3, 0.3, 0.6, 0.6],
        ],
        "stop_reason": "budget_exhausted",
        "steps": [
            {
                "action": "answer",
                "args": {"option": option},
                "verifier_note": note,
            }
        ],
    }

    assert classify_error(record) == expected


def test_budget_exhausted_without_gt():
    assert classify_error({
        "correct": False,
        "stop_reason": "budget_exhausted",
    }) == "needs_manual_audit"
