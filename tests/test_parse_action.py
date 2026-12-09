"""Parser robustness and parse-retry behaviour of the agent loop."""

from __future__ import annotations

import json
import unittest

from look_closer.agent import VisualSearchAgent, parse_action
from look_closer.config import ProjectConfig
from look_closer.detector import StubDetector
from look_closer.types import BBox, Sample, VLMResponse

OPTS = {"A", "B", "C", "D"}


class ScriptedVLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def generate(self, prompt: str, image_data_uris: list[str]) -> VLMResponse:
        self.prompts.append(prompt)
        return VLMResponse(text=self._responses.pop(0), input_tokens=10, output_tokens=5)


def _render(sample: Sample, region: BBox):
    return ["data:fake"], None


def _sample() -> Sample:
    return Sample("s1", "vstar_bench", "test", "x.jpg", "q?", {"A": "a", "B": "b"}, "A")


class TestParseAction(unittest.TestCase):
    def test_code_fenced_json(self) -> None:
        a = parse_action('```json\n{"action": "zoom", "cell": "b2"}\n```', OPTS)
        self.assertEqual((a.action, a.cell), ("zoom", "B2"))

    def test_trailing_text_with_braces(self) -> None:
        text = '{"action":"back","reason":"x"} I also considered {other} regions.'
        self.assertEqual(parse_action(text, OPTS).action, "back")

    def test_skips_non_action_objects(self) -> None:
        text = 'State {"region": [0,0,1,1]} -> {"action":"detect","phrase":"cup"}'
        a = parse_action(text, OPTS)
        self.assertEqual((a.action, a.phrase), ("detect", "cup"))

    def test_nested_bbox(self) -> None:
        a = parse_action('{"action":"zoom","bbox":[0.1,0.2,0.5,0.6]}', OPTS)
        self.assertEqual(a.bbox, BBox(0.1, 0.2, 0.5, 0.6))

    def test_no_json_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_action("I think the answer is A.", OPTS)


class TestParseRetry(unittest.TestCase):
    def _agent(self, responses: list[str], budget: int = 2, retries: int = 1):
        cfg = ProjectConfig()
        cfg.agent.step_budget = budget
        cfg.agent.parse_retries = retries
        cfg.agent.use_detector_verifier = False
        vlm = ScriptedVLM(responses)
        return VisualSearchAgent(cfg, vlm, StubDetector({}), render_views=_render), vlm

    def test_invalid_reply_retried_within_same_step(self) -> None:
        answer = json.dumps({"action": "answer", "option": "A", "confidence": 0.9})
        agent, vlm = self._agent(["not json", answer], budget=1)
        res = agent.run(_sample())
        self.assertEqual(res.prediction, "A")
        self.assertEqual(res.vlm_calls, 2)
        self.assertEqual(res.stop_reason, "accepted_without_detector_gate")
        self.assertIn("previous reply was invalid", vlm.prompts[1])

    def test_out_of_grid_cell_is_retried_not_crash(self) -> None:
        answer = json.dumps({"action": "answer", "option": "B", "confidence": 0.9})
        agent, _ = self._agent([json.dumps({"action": "zoom", "cell": "D4"}), answer], budget=1)
        res = agent.run(_sample())
        self.assertEqual(res.prediction, "B")

    def test_exhausted_retries_log_parse_error_and_use_step(self) -> None:
        forced = json.dumps({"action": "answer", "option": "B", "confidence": 0.3})
        agent, _ = self._agent(["bad", "still bad", forced], budget=1)
        res = agent.run(_sample())
        self.assertEqual(res.steps[0]["action"], "parse_error")
        self.assertEqual(res.stop_reason, "forced_at_budget")
        self.assertEqual(res.vlm_calls, 3)


if __name__ == "__main__":
    unittest.main()
