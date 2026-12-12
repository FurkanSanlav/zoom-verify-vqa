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
    cfg = make_config(4)
    cfg.agent.locate_first = False  # this test checks the free choice on step 1
    result = run_agent(cfg, vlm)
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
    cfg = make_config(4, require_zoom=False)
    cfg.agent.locate_first = False  # this test checks the free choice on step 1
    result = run_agent(cfg, vlm)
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
    cfg = make_config(5)
    cfg.agent.relook_after_reject = False  # this test checks the block rule itself
    result = run_agent(cfg, vlm)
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


def test_locate_first_then_normal_loop():
    """Step 1 only accepts a zoom; step 2 refuses an answer before zooming; the counter counts the current step."""
    answer_without_letter = {"action": "answer", "reason": "I cannot see it"}
    vlm = ScriptedVLM([ANSWER_A, ANSWER_A, answer_without_letter, ZOOM, ANSWER_A])
    result = run_agent(make_config(4), vlm)

    # Step 1 (locate): both answers are refused and the model is told to zoom, so the step is lost.
    assert "Do not answer the question yet" in vlm.prompts[0]
    assert "zoom in on the target region first" in vlm.prompts[1]
    # Step 2 (normal loop): still no zoom, so the answer is blocked with the right message.
    assert "Steps remaining (including this step): 3 / 4" in vlm.prompts[2]
    assert "answer not allowed" in vlm.prompts[3]
    assert "Invalid option" not in vlm.prompts[3]

    actions = []
    for step in result.steps:
        actions.append(step["action"])
    assert actions == ["parse_error", "zoom", "answer"]
    assert result.stop_reason == "verified_confidence_and_detector"


def test_locate_first_zooms_into_chosen_cell():
    """The cell the model picks on step 1 becomes the first zoomed region."""
    vlm = ScriptedVLM([{"action": "zoom", "cell": "C3"}, ANSWER_A])
    result = run_agent(make_config(4), vlm)
    first_zoom = BBox.from_list(result.visited_regions[1])
    # C3 is the bottom-right cell, so the zoom starts past the middle of the image.
    assert first_zoom.x1 > 0.5
    assert first_zoom.y1 > 0.5
    assert result.vlm_calls == 2


def test_detector_places_first_zoom():
    """With a named target the detector's box decides the first zoom, not the model's cell."""
    vlm = ScriptedVLM([{"action": "zoom", "cell": "C3", "target": "van"}, ANSWER_A])
    result = run_agent(make_config(4), vlm)
    first_zoom = BBox.from_list(result.visited_regions[1])
    # The van is at [0.1, 0.1, 0.5, 0.5], so the zoom stays top-left instead of going to C3.
    assert first_zoom.x1 < 0.5
    assert first_zoom.y1 < 0.5
    assert first_zoom.intersection_over_target(BBox(0.1, 0.1, 0.5, 0.5)) > 0.9
    assert result.steps[0]["args"]["model_cell"] == "C3"


def test_detector_finds_nothing_keeps_model_cell():
    """When the detector finds nothing the first zoom falls back to the model's cell."""
    vlm = ScriptedVLM([{"action": "zoom", "cell": "C3", "target": "cat"}, ANSWER_A])
    result = run_agent(make_config(4), vlm)
    first_zoom = BBox.from_list(result.visited_regions[1])
    assert first_zoom.x1 > 0.5
    assert first_zoom.y1 > 0.5


def test_rejected_answer_moves_view_onto_named_objects():
    """A rejected answer moves the view onto the detector's box, and the next answer is allowed."""
    low = {"action": "answer", "option": "A", "confidence": 0.5, "target_entities": ["van"]}
    vlm = ScriptedVLM([{"action": "zoom", "cell": "C3", "target": "cat"}, low, ANSWER_A])
    result = run_agent(make_config(4), vlm)
    # C3 first (no cat found), then the van's window after the rejection.
    relook = BBox.from_list(result.visited_regions[2])
    assert relook.intersection_over_target(BBox(0.1, 0.1, 0.5, 0.5)) > 0.9
    actions = []
    for step in result.steps:
        actions.append(step["action"])
    assert actions == ["zoom", "answer", "relook", "answer"]
    assert "answer is NOT allowed" not in vlm.prompts[2]
    assert result.vlm_calls == 3


def test_rejected_answer_without_detection_blocks_answer():
    """When the detector finds nothing the old rule stays: the next step must look first."""
    low = {"action": "answer", "option": "A", "confidence": 0.5, "target_entities": ["cat"]}
    vlm = ScriptedVLM([{"action": "zoom", "cell": "C3", "target": "cat"}, low, ZOOM, ANSWER_A])
    result = run_agent(make_config(4), vlm)
    assert "answer is NOT allowed" in vlm.prompts[2]
    assert len(result.visited_regions) == 3
