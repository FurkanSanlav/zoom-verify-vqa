"""Offline end-to-end tests for the agent loop, accumulated-evidence verifier, and disk cache."""

import json
from pathlib import Path

import pytest

from look_closer.agent import VisualSearchAgent
from look_closer.cache import DiskResponseCache
from look_closer.config import ProjectConfig, load_config
from look_closer.detector import StubDetector
from look_closer.types import BBox, Detection, Sample, VLMResponse

DEFAULT_REPLY = '{"action":"answer","option":"A","confidence":0.5}'


class FakeVLM:
    """Scripted VLM client for deterministic agent-loop tests."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def generate(self, prompt, image_data_uris):
        self.prompts.append(prompt)
        # When the script runs out, keep answering A.
        if self.replies:
            text = self.replies.pop(0)
        else:
            text = DEFAULT_REPLY
        return VLMResponse(text=text, input_tokens=100, output_tokens=20, latency_s=0.01)


def fake_render(sample, region):
    # Skips real image work: a fake image named after the region, and a fake crop.
    return [f"data:image/jpeg;base64,fake_{region.to_list()}"], {"region": region.to_list()}


def make_sample():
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


def test_multi_object_accumulated_evidence_stops_cleanly():
    """Evidence from earlier steps (the mug) and the auto-check at answer time (the laptop) both count."""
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

    agent = VisualSearchAgent(cfg=cfg, vlm=fake_vlm, detector=detector, render_views=fake_render)
    result = agent.run(make_sample())

    assert result.correct
    assert result.prediction == "A"
    assert result.stop_reason == "verified_confidence_and_detector"
    assert result.vlm_calls == 5
    # Auto-verification should have checked 'laptop' automatically on answer()
    assert "laptop" in detector.calls
    # prompts[0] is the locate question; the normal step prompt with the budget comes next.
    assert "Steps remaining" in fake_vlm.prompts[1]


def test_verifier_holds_back_unverified_answer_until_budget_exhausted():
    """A confident answer the detector cannot confirm is rejected until the budget runs out."""
    cfg = ProjectConfig()
    cfg.agent.step_budget = 2
    cfg.agent.confidence_threshold = 0.8
    cfg.agent.require_zoom_before_answer = False
    cfg.agent.locate_first = False  # this test checks the free choice on step 1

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
    agent = VisualSearchAgent(
        cfg=cfg, vlm=fake_vlm, detector=StubDetector({}), render_views=fake_render
    )
    result = agent.run(make_sample())
    assert not result.correct
    assert result.stop_reason == "budget_exhausted"
    assert result.vlm_calls == 2


def run_forced(forced_reply):
    """Budget of 1 spent on a zoom, so the agent must ask for a forced answer."""
    cfg = ProjectConfig()
    cfg.agent.step_budget = 1
    zoom = json.dumps({"action": "zoom", "cell": "B2", "reason": "look closer"})
    agent = VisualSearchAgent(
        cfg=cfg,
        vlm=FakeVLM([zoom, forced_reply]),
        detector=StubDetector({}),
        render_views=fake_render,
    )
    return agent.run(make_sample())


def test_forced_answer_uses_the_models_answer():
    """A valid forced answer is used as the prediction, with its confidence."""
    reply = json.dumps({"action": "answer", "option": "B", "confidence": 0.7})
    result = run_forced(reply)
    assert result.stop_reason == "forced_at_budget"
    assert result.prediction == "B"
    assert result.confidence == 0.7
    assert result.vlm_calls == 2


def test_forced_answer_falls_back_when_model_does_not_answer():
    """If the forced reply is another action, the first option is used with no confidence."""
    reply = json.dumps({"action": "zoom", "cell": "A1", "reason": "still searching"})
    result = run_forced(reply)
    assert result.stop_reason == "forced_at_budget"
    assert result.prediction == "A"
    assert result.confidence is None


def test_forced_answer_falls_back_on_unreadable_reply():
    """If the forced reply cannot be read, the first option is used with confidence 0."""
    result = run_forced("I am not sure.")
    assert result.stop_reason == "forced_at_budget"
    assert result.prediction == "A"
    assert result.confidence == 0.0


def test_disk_cache_roundtrip(tmp_path):
    """A stored reply comes back marked as cached and with zero cost."""
    cache = DiskResponseCache(tmp_path)
    key = cache.make_key(
        model="Qwen2.5-VL-7B",
        temperature=0.0,
        prompt="hello",
        image_payloads=["img1", "img2"],
    )
    assert cache.get(key) is None
    cache.put(
        key,
        VLMResponse(text='{"action":"back"}', input_tokens=42, output_tokens=7, model="m"),
    )
    hit = cache.get(key)
    assert hit is not None
    assert hit.cached
    assert hit.text == '{"action":"back"}'
    assert hit.input_tokens == 42
    assert hit.cost_usd == 0.0


def test_default_yaml_configs_load():
    """Both shipped config files load and keep their key settings."""
    root = Path(__file__).resolve().parents[1]
    cfg_default = load_config(root / "configs" / "default.yaml")
    cfg_api = load_config(root / "configs" / "api_fallback.yaml")
    assert cfg_default.image.grid_size == 3
    assert cfg_default.image.cell_overlap == pytest.approx(0.15)
    assert cfg_api.vlm.spend_cap_usd == 10.0
