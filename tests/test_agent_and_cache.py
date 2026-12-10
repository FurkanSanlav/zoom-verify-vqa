"""Offline end-to-end tests for the agent loop, accumulated-evidence verifier, and disk cache."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from look_closer.agent import VisualSearchAgent
from look_closer.cache import DiskResponseCache
from look_closer.config import ProjectConfig, load_config
from look_closer.detector import StubDetector
from look_closer.types import BBox, Detection, Sample, VLMResponse


class FakeVLM:
    """Scripted VLM client for deterministic agent-loop tests."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def generate(self, prompt: str, image_data_uris: list[str]) -> VLMResponse:
        self.prompts.append(prompt)
        text = self._responses.pop(0) if self._responses else '{"action":"answer","option":"A","confidence":0.5}'
        return VLMResponse(text=text, input_tokens=100, output_tokens=20, latency_s=0.01)


def _dummy_render(sample: Sample, region: BBox):
    return [f"data:image/jpeg;base64,fake_{region.to_list()}"], {"region": region.to_list()}


class TestAgentAndCache(unittest.TestCase):
    
    def _sample(self) -> Sample:
        return Sample(
            sample_id="vstar_001",
            dataset="vstar_bench",
            split="test",
            image_path="unused.jpg",
            question="Is the red mug to the left of the laptop?",
            options={"A": "Left", "B": "Right"},
            answer="A",
            category="spatial",
            gt_bbox=BBox(0.35, 0.35, 0.55, 0.55),
        )

    def test_multi_object_accumulated_evidence_stops_cleanly(self) -> None:
        cfg = ProjectConfig()
        cfg.agent.step_budget = 6
        cfg.agent.confidence_threshold = 0.8

        fake_vlm = FakeVLM(
            [
                json.dumps({"action": "zoom", "cell": "B2", "reason": "check center for mug"}),
                json.dumps({"action": "detect", "phrase": "red mug", "reason": "confirm mug"}),
                json.dumps({"action": "back", "reason": "check laptop on right"}),
                json.dumps({"action": "zoom", "cell": "B3", "reason": "zoom laptop"}),
                json.dumps(
                    {
                        "action": "answer",
                        "option": "A",
                        "confidence": 0.92,
                        "target_entities": ["red mug", "laptop"],
                        "reason": "mug is left of laptop",
                    }
                ),
            ]
        )
        detector = StubDetector(
            {
                "red mug": [Detection("red mug", 0.88, BBox(0.2, 0.2, 0.4, 0.4))],
                "laptop": [Detection("laptop", 0.91, BBox(0.5, 0.3, 0.8, 0.6))],
            }
        )

        agent = VisualSearchAgent(
            cfg=cfg,
            vlm=fake_vlm,
            detector=detector,
            render_views=_dummy_render,
        )
        res = agent.run(self._sample())

        self.assertTrue(res.correct)
        self.assertEqual(res.prediction, "A")
        self.assertEqual(res.stop_reason, "verified_confidence_and_detector")
        self.assertEqual(res.vlm_calls, 5)
        # Auto-verification should have checked 'laptop' automatically on answer()
        self.assertIn("laptop", detector.calls)
        self.assertIn("Steps remaining", fake_vlm.prompts[0])

    def test_verifier_holds_back_unverified_answer_until_budget_exhausted(self) -> None:
        cfg = ProjectConfig()
        cfg.agent.step_budget = 2
        cfg.agent.confidence_threshold = 0.8
        cfg.agent.require_zoom_before_answer = False

        fake_vlm = FakeVLM(
            [
                json.dumps(
                    {
                        "action": "answer",
                        "option": "B",
                        "confidence": 0.95,
                        "target_entities": ["red mug"],
                        "reason": "guessing early",
                    }
                ),
                json.dumps(
                    {
                        "action": "answer",
                        "option": "B",
                        "confidence": 0.95,
                        "target_entities": ["red mug"],
                        "reason": "still unverified",
                    }
                ),
            ]
        )
        empty_detector = StubDetector({})
        agent = VisualSearchAgent(
            cfg=cfg,
            vlm=fake_vlm,
            detector=empty_detector,
            render_views=_dummy_render,
        )
        res = agent.run(self._sample())
        self.assertFalse(res.correct)
        self.assertEqual(res.stop_reason, "budget_exhausted")
        self.assertEqual(res.vlm_calls, 2)

    def _run_forced(self, forced_reply):
        """Budget of 1 spent on a zoom, so the agent must ask for a forced answer."""
        cfg = ProjectConfig()
        cfg.agent.step_budget = 1
        zoom = json.dumps({"action": "zoom", "cell": "B2", "reason": "look closer"})
        agent = VisualSearchAgent(
            cfg=cfg,
            vlm=FakeVLM([zoom, forced_reply]),
            detector=StubDetector({}),
            render_views=_dummy_render,
        )
        return agent.run(self._sample())

    def test_forced_answer_uses_the_models_answer(self) -> None:
        reply = json.dumps({"action": "answer", "option": "B", "confidence": 0.7})
        res = self._run_forced(reply)
        self.assertEqual(res.stop_reason, "forced_at_budget")
        self.assertEqual(res.prediction, "B")
        self.assertEqual(res.confidence, 0.7)
        self.assertEqual(res.vlm_calls, 2)

    def test_forced_answer_falls_back_when_model_does_not_answer(self) -> None:
        reply = json.dumps({"action": "zoom", "cell": "A1", "reason": "still searching"})
        res = self._run_forced(reply)
        self.assertEqual(res.stop_reason, "forced_at_budget")
        self.assertEqual(res.prediction, "A")
        self.assertIsNone(res.confidence)

    def test_forced_answer_falls_back_on_unreadable_reply(self) -> None:
        res = self._run_forced("I am not sure.")
        self.assertEqual(res.stop_reason, "forced_at_budget")
        self.assertEqual(res.prediction, "A")
        self.assertEqual(res.confidence, 0.0)

    def test_disk_cache_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = DiskResponseCache(tmpdir)
            key = cache.make_key(
                model="Qwen2.5-VL-7B",
                temperature=0.0,
                prompt="hello",
                image_payloads=["img1", "img2"],
            )
            self.assertIsNone(cache.get(key))
            cache.put(
                key,
                VLMResponse(text='{"action":"back"}', input_tokens=42, output_tokens=7, model="m"),
            )
            hit = cache.get(key)
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertTrue(hit.cached)
            self.assertEqual(hit.text, '{"action":"back"}')
            self.assertEqual(hit.input_tokens, 42)
            self.assertEqual(hit.cost_usd, 0.0)

    def test_default_yaml_configs_load(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cfg_default = load_config(root / "configs" / "default.yaml")
        cfg_api = load_config(root / "configs" / "api_fallback.yaml")
        self.assertEqual(cfg_default.image.grid_size, 3)
        self.assertAlmostEqual(cfg_default.image.cell_overlap, 0.15)
        self.assertEqual(cfg_api.vlm.spend_cap_usd, 10.0)


if __name__ == "__main__":
    unittest.main()
