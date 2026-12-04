import pytest

from look_closer.detector import GroundingDINODetector, OWLv2Detector, StubDetector
from look_closer.types import BBox, Detection


@pytest.mark.parametrize("detector_cls", [OWLv2Detector, GroundingDINODetector])
def test_empty_query_skips_model_loading(detector_cls, monkeypatch):
    """Verify that empty queries do not trigger model loading."""
    
    detector = detector_cls()

    # Replace model loading with a function that fails the test if called.
    def unexpected_load():
        pytest.fail("Empty queries must not load the model")

    monkeypatch.setattr(detector, "_load", unexpected_load)
    assert detector.detect(None, "   ") == []


def test_stub_filters_by_threshold():
    """Verify confidence-based filtering without running a real model."""
    
    strong = Detection("glove", 0.8, BBox(0.1, 0.2, 0.4, 0.5))
    weak = Detection("glove", 0.2, BBox(0.5, 0.5, 0.8, 0.8))

    detector = StubDetector({"glove": [strong, weak]})

    # Check query normalization, threshold filtering and unknown objects.
    assert detector.detect(None, " Glove ", score_threshold=0.5) == [strong]
    assert detector.detect(None, "unknown") == []
    
    