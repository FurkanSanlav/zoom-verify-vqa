"""Answer gating: zoom before answering, no answer right after a rejection, last step always open."""

from __future__ import annotations

import json
import unittest

from look_closer.agent import VisualSearchAgent, build_step_prompt
from look_closer.config import ProjectConfig
from look_closer.detector import StubDetector
from look_closer.types import AgentState, BBox, Detection, Sample, VLMResponse

ANSWER_A = {"action": "answer", "option": "A", "confidence": 0.9, "target_entities": ["van"]}
ZOOM = {"action": "zoom", "cell": "B2"}


class ScriptedVLM:
    def __init__(self, actions: list[dict]) -> None:
        self._actions = list(actions)
        self.prompts: list[str] = []

    def generate(self, prompt: str, image_data_uris: list[str]) -> VLMResponse:
        self.prompts.append(prompt)
        return VLMResponse(text=json.dumps(self._actions.pop(0)))


def _render(sample: Sample, region: BBox):
    return ["data:fake"], object()


def _sample() -> Sample:
    return Sample("s", "vstar_bench", "dev", "x.jpg", "What colour is the van?", {"A": "red", "B": "white"}, "A")


def _cfg(budget: int, require_zoom: bool = True) -> ProjectConfig:
    cfg = ProjectConfig()
    cfg.agent.step_budget = budget
    cfg.agent.require_zoom_before_answer = require_zoom
    return cfg


VAN = StubDetector({"van": [Detection("van", 0.9, BBox(0.1, 0.1, 0.5, 0.5))]})


class TestAnswerGating(unittest.TestCase):
    def test_answer_before_zoom_is_retried_then_zoom_then_answer(self) -> None:
        vlm = ScriptedVLM([ANSWER_A, ZOOM, ANSWER_A])
        res = VisualSearchAgent(_cfg(4), vlm, VAN, render_views=_render).run(_sample())
        self.assertNotIn('"action":"answer"', vlm.prompts[0])
        self.assertIn("not zoomed yet", vlm.prompts[0])
        self.assertIn("answer not allowed", vlm.prompts[1])
        self.assertEqual([s["action"] for s in res.steps], ["zoom", "answer"])
        self.assertEqual(res.stop_reason, "verified_confidence_and_detector")
        self.assertEqual(res.vlm_calls, 3)

    def test_requirement_off_allows_immediate_answer(self) -> None:
        vlm = ScriptedVLM([ANSWER_A])
        res = VisualSearchAgent(_cfg(4, require_zoom=False), vlm, VAN, render_views=_render).run(
            _sample()
        )
        self.assertEqual(res.vlm_calls, 1)
        self.assertEqual(res.prediction, "A")

    def test_k1_last_step_always_allows_answer(self) -> None:
        vlm = ScriptedVLM([ANSWER_A])
        res = VisualSearchAgent(_cfg(1), vlm, VAN, render_views=_render).run(_sample())
        self.assertEqual(res.vlm_calls, 1)
        self.assertEqual(res.stop_reason, "verified_confidence_and_detector")

    def test_no_answer_right_after_rejection(self) -> None:
        low = {**ANSWER_A, "confidence": 0.3}
        vlm = ScriptedVLM([ZOOM, low, ZOOM, ANSWER_A])
        res = VisualSearchAgent(_cfg(5), vlm, VAN, render_views=_render).run(_sample())
        self.assertIn("previous answer was rejected", vlm.prompts[2])
        self.assertIn("rejected", " ".join(vlm.prompts[2].splitlines()[-12:]))
        self.assertEqual([s["action"] for s in res.steps], ["zoom", "answer", "zoom", "answer"])
        self.assertTrue(res.correct)

    def test_prompt_has_no_placeholder_entity(self) -> None:
        prompt = build_step_prompt(AgentState(sample=_sample(), step_budget=1))
        self.assertNotIn("obj1", prompt)
        self.assertIn("target_entities", prompt)


if __name__ == "__main__":
    unittest.main()
