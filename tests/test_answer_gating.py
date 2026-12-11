"""Answer gating: zoom before answering, no answer right after a rejection, last step always open."""

import json

from look_closer.agent import VisualSearchAgent, build_step_prompt
from look_closer.config import ProjectConfig
from look_closer.detector import StubDetector
from look_closer.types import AgentState, BBox, Detection, Sample, VLMResponse

ANSWER_A = {"action": "answer", "option": "A", "confidence": 0.9, "target_entities": ["van"]}
ZOOM = {"action": "zoom", "cell": "B2"}

# A detector that always finds the van, so a confident answer can pass the verifier.
VAN_DETECTOR = StubDetector({"van": [Detection("van", 0.9, BBox(0.1, 0.1, 0.5, 0.5))]})


class ScriptedVLM:
    """Fake VLM that returns the given actions in order and remembers every prompt."""

    def __init__(self, actions):
        self.actions = list(actions)
        self.prompts = []

    def generate(self, prompt, image_data_uris):
        self.prompts.append(prompt)
        return VLMResponse(text=json.dumps(self.actions.pop(0)))


def fake_render(sample, region):
    # Skips real image work: one fake image and a placeholder crop for the detector.
    return ["data:fake"], object()


def make_sample():
    return Sample(
        "s", "vstar_bench", "dev", "x.jpg", "What colour is the van?", {"A": "red", "B": "white"}, "A"
    )


def make_config(budget, require_zoom=True):
    cfg = ProjectConfig()
    cfg.agent.step_budget = budget
    cfg.agent.require_zoom_before_answer = require_zoom
    return cfg


def run_agent(cfg, vlm):
    agent = VisualSearchAgent(cfg, vlm, VAN_DETECTOR, render_views=fake_render)
    return agent.run(make_sample())


def test_answer_before_zoom_is_retried_then_zoom_then_answer():
    """An answer before any zoom is refused and asked again; the agent then zooms and answers."""
    vlm = ScriptedVLM([ANSWER_A, ZOOM, ANSWER_A])
    result = run_agent(make_config(4), vlm)
    assert '"action":"answer"' not in vlm.prompts[0]
    assert "not zoomed yet" in vlm.prompts[0]
    assert "answer not allowed" in vlm.prompts[1]
    actions = []
    for step in result.steps:
        actions.append(step["action"])
    assert actions == ["zoom", "answer"]
    assert result.stop_reason == "verified_confidence_and_detector"
    assert result.vlm_calls == 3


def test_requirement_off_allows_immediate_answer():
    """With the zoom requirement turned off, the first answer is accepted."""
    vlm = ScriptedVLM([ANSWER_A])
    result = run_agent(make_config(4, require_zoom=False), vlm)
    assert result.vlm_calls == 1
    assert result.prediction == "A"


def test_k1_last_step_always_allows_answer():
    """With a budget of 1 the only step is the last one, so answering is allowed."""
    vlm = ScriptedVLM([ANSWER_A])
    result = run_agent(make_config(1), vlm)
    assert result.vlm_calls == 1
    assert result.stop_reason == "verified_confidence_and_detector"


def test_no_answer_right_after_rejection():
    """After a rejected answer the next prompt forbids answering until the agent looks again."""
    low_confidence = dict(ANSWER_A)
    low_confidence["confidence"] = 0.3
    vlm = ScriptedVLM([ZOOM, low_confidence, ZOOM, ANSWER_A])
    result = run_agent(make_config(5), vlm)
    assert "previous answer was rejected" in vlm.prompts[2]
    # The rejection note must also be near the end of the prompt, where the action list is.
    last_lines = vlm.prompts[2].splitlines()[-12:]
    assert "rejected" in " ".join(last_lines)
    actions = []
    for step in result.steps:
        actions.append(step["action"])
    assert actions == ["zoom", "answer", "zoom", "answer"]
    assert result.correct


def test_prompt_has_no_placeholder_entity():
    """The example JSON in the prompt does not leak a fake entity name like obj1."""
    prompt = build_step_prompt(AgentState(sample=make_sample(), step_budget=1))
    assert "obj1" not in prompt
    assert "target_entities" in prompt
