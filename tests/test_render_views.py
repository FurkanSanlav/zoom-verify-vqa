"""The VLM sees the grid on the current crop; the detector gets the clean crop."""

from __future__ import annotations

import base64
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from look_closer.agent import VisualSearchAgent, build_step_prompt
from look_closer.config import ProjectConfig
from look_closer.detector import StubDetector
from look_closer.types import AgentState, BBox, Sample, VLMResponse

RED = (255, 0, 0)


def _decode(uri: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))).convert("RGB")


def _near(px: tuple[int, int, int], color: tuple[int, int, int], tol: int = 60) -> bool:
    return all(abs(a - b) <= tol for a, b in zip(px, color))


def _is_grid(px: tuple[int, int, int]) -> bool:
    # JPEG smears the thin yellow line; red and green both high is enough on a blue background.
    return px[0] > 150 and px[1] > 150


class RecordingVLM:
    def __init__(self, actions: list[dict]) -> None:
        self._actions = list(actions)
        self.calls: list[list[str]] = []

    def generate(self, prompt: str, image_data_uris: list[str]) -> VLMResponse:
        self.calls.append(image_data_uris)
        return VLMResponse(text=json.dumps(self._actions.pop(0)))


class TestRenderViews(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / "img.png"
        Image.new("RGB", (3000, 2000), (40, 90, 160)).save(path)
        self.sample = Sample("s", "vstar_bench", "test", str(path), "q?", {"A": "a", "B": "b"}, "A")
        cfg = ProjectConfig()
        cfg.agent.step_budget = 3
        cfg.agent.use_detector_verifier = False
        self.cfg = cfg

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_grid_on_crop_box_on_overview_detector_gets_clean_crop(self) -> None:
        detector = StubDetector({})
        seen: list[Image.Image] = []
        orig = detector.detect

        def spy(image, phrase, score_threshold=0.25):
            seen.append(image)
            return orig(image, phrase, score_threshold=score_threshold)

        detector.detect = spy
        vlm = RecordingVLM(
            [
                {"action": "zoom", "cell": "C3"},
                {"action": "detect", "phrase": "thing"},
                {"action": "answer", "option": "A", "confidence": 0.9},
            ]
        )
        VisualSearchAgent(self.cfg, vlm, detector).run(self.sample)

        overview, crop = (_decode(u) for u in vlm.calls[1])
        cw, ch = crop.size
        line_x = round(cw / 3)
        self.assertTrue(any(_is_grid(crop.getpixel((x, ch // 2))) for x in range(line_x - 2, line_x + 3)))
        ow, oh = overview.size
        # Region after zooming C3 is the bottom-right cell (with overlap): its box edge is red,
        # while the overview's own 1/3 lines carry no grid.
        self.assertTrue(_near(overview.getpixel((ow - 2, oh - 2)), RED))
        line_ox = round(ow / 3)
        self.assertFalse(any(_is_grid(overview.getpixel((x, oh // 2))) for x in range(line_ox - 2, line_ox + 3)))
        self.assertFalse(_near(overview.getpixel((ow // 6, oh // 6)), RED))

        clean = seen[0]
        self.assertEqual(clean.getpixel((clean.width // 3, clean.height // 2)), (40, 90, 160))

    def test_second_zoom_is_relative_to_current_view(self) -> None:
        vlm = RecordingVLM(
            [
                {"action": "zoom", "cell": "C3"},
                {"action": "zoom", "cell": "A1"},
                {"action": "answer", "option": "A", "confidence": 0.9},
            ]
        )
        res = VisualSearchAgent(self.cfg, vlm, StubDetector({})).run(self.sample)
        first, second = (BBox.from_list(r) for r in res.visited_regions[1:3])
        self.assertGreaterEqual(second.x1, first.x1)
        self.assertGreaterEqual(second.y1, first.y1)
        self.assertLess(second.area(), first.area())

    def test_prompt_says_cells_refer_to_current_view(self) -> None:
        prompt = build_step_prompt(AgentState(sample=self.sample, step_budget=2))
        self.assertIn("refer to Image 2", prompt)
        self.assertIn("red box", prompt)


if __name__ == "__main__":
    unittest.main()
