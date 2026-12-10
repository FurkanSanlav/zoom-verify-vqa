"""Parser robustness and parse-retry behaviour of the agent loop."""

import json

import pytest

from look_closer.agent import VisualSearchAgent, parse_action
from look_closer.config import ProjectConfig
from look_closer.detector import StubDetector
from look_closer.types import BBox, Sample, VLMResponse

OPTIONS = {"A", "B", "C", "D"}


class ScriptedVLM:
    """Fake VLM that returns the given replies in order and remembers every prompt."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def generate(self, prompt, image_data_uris):
        self.prompts.append(prompt)
        return VLMResponse(text=self.replies.pop(0), input_tokens=10, output_tokens=5)


def fake_render(sample, region):
    # Skips real image work: one fake image and no crop for the detector.
    return ["data:fake"], None


def make_sample():
    return Sample("s1", "vstar_bench", "test", "x.jpg", "q?", {"A": "a", "B": "b"}, "A")


def make_agent(replies, budget=2, retries=1):
    """Agent without the detector gate, so only parsing and retries are tested."""
    cfg = ProjectConfig()
    cfg.agent.step_budget = budget
    cfg.agent.parse_retries = retries
    cfg.agent.use_detector_verifier = False
    vlm = ScriptedVLM(replies)
    agent = VisualSearchAgent(cfg, vlm, StubDetector({}), render_views=fake_render)
    return agent, vlm


def test_code_fenced_json():
    """JSON inside a ```json block is found, and the cell name is upper-cased."""
    action = parse_action('```json\n{"action": "zoom", "cell": "b2"}\n```', OPTIONS)
    assert action.action == "zoom"
    assert action.cell == "B2"


def test_trailing_text_with_braces():
    """Text with braces after the JSON does not break parsing."""
    text = '{"action":"back","reason":"x"} I also considered {other} regions.'
    assert parse_action(text, OPTIONS).action == "back"


def test_skips_non_action_objects():
    """A JSON object without "action" is skipped; the next one is used."""
    text = 'State {"region": [0,0,1,1]} -> {"action":"detect","phrase":"cup"}'
    action = parse_action(text, OPTIONS)
    assert action.action == "detect"
    assert action.phrase == "cup"


def test_nested_bbox():
    """A zoom box given as a list becomes a BBox."""
    action = parse_action('{"action":"zoom","bbox":[0.1,0.2,0.5,0.6]}', OPTIONS)
    assert action.bbox == BBox(0.1, 0.2, 0.5, 0.6)


def test_no_json_raises():
    """A reply with no JSON at all is an error."""
    with pytest.raises(ValueError):
        parse_action("I think the answer is A.", OPTIONS)


def test_invalid_reply_retried_within_same_step():
    """An unreadable reply is asked again in the same step, with a note in the prompt."""
    answer = json.dumps({"action": "answer", "option": "A", "confidence": 0.9})
    agent, vlm = make_agent(["not json", answer], budget=1)
    result = agent.run(make_sample())
    assert result.prediction == "A"
    assert result.vlm_calls == 2
    assert result.stop_reason == "accepted_without_detector_gate"
    assert "previous reply was invalid" in vlm.prompts[1]


def test_out_of_grid_cell_is_retried_not_crash():
    """Zooming into a cell that does not exist (D4) is retried instead of crashing."""
    answer = json.dumps({"action": "answer", "option": "B", "confidence": 0.9})
    agent, _ = make_agent([json.dumps({"action": "zoom", "cell": "D4"}), answer], budget=1)
    result = agent.run(make_sample())
    assert result.prediction == "B"


def test_exhausted_retries_log_parse_error_and_use_step():
    """When every retry fails, the step is logged as parse_error and uses up the budget."""
    forced = json.dumps({"action": "answer", "option": "B", "confidence": 0.3})
    agent, _ = make_agent(["bad", "still bad", forced], budget=1)
    result = agent.run(make_sample())
    assert result.steps[0]["action"] == "parse_error"
    assert result.stop_reason == "forced_at_budget"
    assert result.vlm_calls == 3


def test_bbox_in_pixels_is_retried():
    """A zoom box in pixels collapses to a point after clamping, so it is asked again."""
    pixel_box = json.dumps({"action": "zoom", "bbox": [120, 40, 300, 200]})
    answer = json.dumps({"action": "answer", "option": "A", "confidence": 0.9})
    agent, vlm = make_agent([pixel_box, answer], budget=1)
    result = agent.run(make_sample())
    assert "is too small" in vlm.prompts[1]
    assert result.prediction == "A"
    assert result.vlm_calls == 2
