"""The VLM sees the grid on the current crop; the detector gets the clean crop."""

import base64
import io
import json

import pytest
from PIL import Image

from look_closer.agent import VisualSearchAgent, build_step_prompt
from look_closer.config import ProjectConfig
from look_closer.detector import StubDetector
from look_closer.types import AgentState, BBox, Sample, VLMResponse

RED = (255, 0, 0)
BACKGROUND = (40, 90, 160)


def decode(uri):
    """Turn a data URI sent to the VLM back into a PIL image."""
    encoded = uri.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")


def is_near(pixel, color, tolerance=60):
    for channel, target in zip(pixel, color):
        if abs(channel - target) > tolerance:
            return False
    return True


def is_grid(pixel):
    # JPEG smears the thin yellow line; red and green both high is enough on a blue background.
    return pixel[0] > 150 and pixel[1] > 150


def has_grid_line_at(image, x, y):
    """True if a grid line is within 2 pixels left or right of (x, y)."""
    for nearby_x in range(x - 2, x + 3):
        if is_grid(image.getpixel((nearby_x, y))):
            return True
    return False


class RecordingVLM:
    """Fake VLM that returns the given actions in order and remembers the images it was sent."""

    def __init__(self, actions):
        self.actions = list(actions)
        self.calls = []

    def generate(self, prompt, image_data_uris):
        self.calls.append(image_data_uris)
        return VLMResponse(text=json.dumps(self.actions.pop(0)))


@pytest.fixture
def sample(tmp_path):
    """A plain blue 3000x2000 image, so any yellow or red pixel was drawn by the agent."""
    path = tmp_path / "img.png"
    Image.new("RGB", (3000, 2000), BACKGROUND).save(path)
    return Sample("s", "vstar_bench", "test", str(path), "q?", {"A": "a", "B": "b"}, "A")


@pytest.fixture
def cfg():
    cfg = ProjectConfig()
    cfg.agent.step_budget = 3
    cfg.agent.use_detector_verifier = False
    return cfg


def test_grid_on_crop_box_on_overview_detector_gets_clean_crop(sample, cfg):
    """Image 1 is the overview with a red box, Image 2 the crop with a grid, the detector a clean crop."""
    detector = StubDetector({})
    seen_by_detector = []
    original_detect = detector.detect

    # Wrap detect() so the test can see which image the detector received.
    def spy(image, phrase, score_threshold=0.25):
        seen_by_detector.append(image)
        return original_detect(image, phrase, score_threshold=score_threshold)

    detector.detect = spy
    vlm = RecordingVLM(
        [
            {"action": "zoom", "cell": "C3"},
            {"action": "detect", "phrase": "thing"},
            {"action": "answer", "option": "A", "confidence": 0.9},
        ]
    )
    VisualSearchAgent(cfg, vlm, detector).run(sample)

    overview = decode(vlm.calls[1][0])
    crop = decode(vlm.calls[1][1])

    crop_width, crop_height = crop.size
    assert has_grid_line_at(crop, round(crop_width / 3), crop_height // 2)

    overview_width, overview_height = overview.size
    # Region after zooming C3 is the bottom-right cell (with overlap): its box edge is red,
    # while the overview's own 1/3 lines carry no grid.
    assert is_near(overview.getpixel((overview_width - 2, overview_height - 2)), RED)
    assert not has_grid_line_at(overview, round(overview_width / 3), overview_height // 2)
    assert not is_near(overview.getpixel((overview_width // 6, overview_height // 6)), RED)

    clean = seen_by_detector[0]
    assert clean.getpixel((clean.width // 3, clean.height // 2)) == BACKGROUND


def test_second_zoom_is_relative_to_current_view(sample, cfg):
    """Zooming A1 after C3 picks the top-left of the C3 view, not of the whole image."""
    vlm = RecordingVLM(
        [
            {"action": "zoom", "cell": "C3"},
            {"action": "zoom", "cell": "A1"},
            {"action": "answer", "option": "A", "confidence": 0.9},
        ]
    )
    result = VisualSearchAgent(cfg, vlm, StubDetector({})).run(sample)
    first = BBox.from_list(result.visited_regions[1])
    second = BBox.from_list(result.visited_regions[2])
    assert second.x1 >= first.x1
    assert second.y1 >= first.y1
    assert second.area() < first.area()


def test_prompt_says_cells_refer_to_current_view(sample):
    """The prompt tells the model that cells refer to Image 2 and the red box is the current view."""
    prompt = build_step_prompt(AgentState(sample=sample, step_budget=2))
    assert "refer to Image 2" in prompt
    assert "red box" in prompt
