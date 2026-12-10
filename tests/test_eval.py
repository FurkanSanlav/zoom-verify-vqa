"""Unit tests for stratified dev/test splitting, evaluation summaries, and error taxonomy."""

from __future__ import annotations

import unittest

from look_closer.data import stratified_dev_test_split
from look_closer.eval import classify_error, summarize_results, pareto_frontier
from look_closer.types import Sample


class TestEvalAndData(unittest.TestCase):
    def test_stratified_split_is_deterministic_and_disjoint(self) -> None:
        samples = [
            Sample(
                sample_id=f"s{i}",
                dataset="vstar_bench" if i < 20 else "hr_bench_4k",
                split="",
                image_path=f"img_{i}.jpg",
                question="q",
                options={"A": "1", "B": "2"},
                answer="A",
                category="attribute" if i % 2 == 0 else "spatial",
            )
            for i in range(40)
        ]
        dev1, test1 = stratified_dev_test_split(samples, dev_size=8, seed=42)
        dev2, test2 = stratified_dev_test_split(samples, dev_size=8, seed=42)

        self.assertEqual([s.sample_id for s in dev1], [s.sample_id for s in dev2])
        self.assertEqual(len(dev1), 8)
        self.assertEqual(len(test1), 32)
        self.assertTrue(set(s.sample_id for s in dev1).isdisjoint(s.sample_id for s in test1))


    def test_error_taxonomy_classifies_four_modes(self) -> None:
        """Test error classification using four synthetic failure scenarios."""
        
        search_err = {
            "correct": False,
            "gt_bbox": [0.8, 0.8, 0.9, 0.9],
            "visited_regions": [[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.35, 0.35]],
            "stop_reason": "verified_confidence_and_detector",
            "steps": [],
        }
        perception_err = {
            "correct": False,
            "gt_bbox": [0.4, 0.4, 0.5, 0.5],
            "visited_regions": [[0.0, 0.0, 1.0, 1.0], [0.3, 0.3, 0.6, 0.6]],
            "stop_reason": "verified_confidence_and_detector",
            "steps": [],
        }
        verifier_err = {
            "correct": False,
            "gt_bbox": [0.4, 0.4, 0.5, 0.5],
            "visited_regions": [[0.0, 0.0, 1.0, 1.0], [0.3, 0.3, 0.6, 0.6]],
            "stop_reason": "budget_exhausted",
            "steps": [{"verifier_note": "unverified_entities:red mug"}],
        }
        stopping_err = {
            "correct": False,
            "gt_bbox": [0.4, 0.4, 0.5, 0.5],
            "visited_regions": [[0.0, 0.0, 1.0, 1.0]],
            "stop_reason": "accepted_without_detector_gate",
            "steps": [],
        }
        self.assertEqual(classify_error(search_err), "search")
        self.assertEqual(classify_error(perception_err), "perception")
        self.assertEqual(classify_error(verifier_err), "verifier")
        self.assertEqual(classify_error(stopping_err), "stopping")


    def test_summarize_results(self) -> None:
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
        self.assertEqual(summary["count"], 2)
        self.assertAlmostEqual(summary["accuracy"], 0.5)
        self.assertEqual(summary["mean_vlm_calls"], 4.0)
        self.assertEqual(summary["error_breakdown"]["stopping"], 1)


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
    
    
if __name__ == "__main__":
    unittest.main()
