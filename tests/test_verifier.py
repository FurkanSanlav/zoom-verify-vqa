import pytest

from look_closer.config import AgentConfig
from look_closer.detector import StubDetector
from look_closer.types import AgentState, BBox, Detection, EvidenceCrop, Sample
from look_closer.verifier import EvidenceVerifier


@pytest.fixture
def state():
    """Create a fresh agent state for each test."""
    
    sample = Sample(
        "s1", "synthetic", "dev", "unused.jpg",
        "Question?", {"A": "Yes", "B": "No"}, "A"
    )
    return AgentState(sample=sample, step_budget=4)


@pytest.mark.parametrize("entities", [[], ["glove"]])
@pytest.mark.parametrize("score, expected", [
    (0.1, False),
    (0.25, True),
    (0.9, True)
])
def test_stored_evidence_threshold(state, entities, score, expected):
    """Verify that stored detections satisfy the verifier threshold."""

    state.detected_phrases["glove"] = [
        Detection("glove", score, BBox.full())
    ]

    verifier = EvidenceVerifier(AgentConfig(), detector_threshold=0.25)

    decision = verifier.should_stop(
        state=state,
        confidence=0.9,
        target_entities=entities,
        detector=StubDetector()
    )

    assert decision.should_stop == (expected and bool(entities))


@pytest.mark.parametrize("enabled", [True, False])
def test_missing_detector(state, enabled):
    """Allow verification bypass only when explicitly disabled."""

    verifier = EvidenceVerifier(
        AgentConfig(use_detector_verifier=enabled)
    )

    decision = verifier.should_stop(
        state=state,
        confidence=0.9,
        target_entities=["glove"],
        detector=None
    )

    assert decision.should_stop == (not enabled)


def test_accumulated_evidence(state):
    """Verify entities across multiple evidence crops."""

    state.evidence_crops = [
        EvidenceCrop(1, BBox.full(), crop_image="glove"),
        EvidenceCrop(2, BBox.full(), crop_image="cup"),
    ]

    # Simulate a detector that only finds objects in their respective crops.
    class CropDetector:
        def detect(self, image, phrase, score_threshold=None):
            if image == phrase:
                return [Detection(phrase, 0.9, BBox.full())]
            return []

    verifier = EvidenceVerifier(AgentConfig())

    decision = verifier.should_stop(
        state=state,
        confidence=0.9,
        target_entities=["glove", "cup"],
        detector=CropDetector()
    )

    assert decision.should_stop
    assert set(state.detected_phrases) == {"glove", "cup"}
    assert len(decision.auto_detections) == 2
        