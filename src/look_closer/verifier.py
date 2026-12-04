"""
Accumulated-evidence verification and stopping rule.
Pathfinder B owns verification policy refinements and dev-split threshold tuning.
"""

from __future__ import annotations

from dataclasses import dataclass

from look_closer.config import AgentConfig
from look_closer.detector import BaseDetector
from look_closer.types import AgentState, Detection


@dataclass(frozen=True)
class StopDecision:
    should_stop: bool
    reason: str
    auto_detections: list[Detection]


class EvidenceVerifier:
    """Decides whether an agent's proposed answer satisfies the stopping rule.

    Stopping rule (supports single-object AND multi-object / spatial questions):
    1. If `use_confidence_stop` is enabled, require `confidence >= confidence_threshold`.
    2. If `use_detector_verifier` is enabled, require that referenced `target_entities`
       (or at least one confirmed detection if no explicit list is given) are confirmed
       across the *accumulated* `state.evidence_crops` (not only the latest crop). 
       If the VLM proposed `answer()` before calling `detect()`, automatically run the
       detector on the gathered evidence crops.
    """

    def __init__(self, cfg: AgentConfig, detector_threshold: float = 0.25) -> None:
        self.cfg = cfg
        self.detector_threshold = detector_threshold


    def should_stop(
        self,
        *,
        state: AgentState,
        confidence: float | None,
        target_entities: list[str],
        detector: BaseDetector | None) -> StopDecision:
        
        if self.cfg.use_confidence_stop:
            conf_val = 0.0 if confidence is None else float(confidence)  # Missing confidence treated as zero
            if conf_val < self.cfg.confidence_threshold:
                return StopDecision(
                    should_stop=False,
                    reason=(
                        f"confidence {conf_val:.2f} < threshold "
                        f"{self.cfg.confidence_threshold:.2f}"
                    ),
                    auto_detections=[],
                )
                
        if not self.cfg.use_detector_verifier:
            return StopDecision(
                should_stop=True,
                reason="accepted_without_detector_gate",
                auto_detections=[],
            )

        if detector is None:
            return StopDecision(False, "detector_unavailable", [])

        # Apply the same threshold to stored and newly acquired evidence.
        def confirmed_hit(detections):
            return any(d.score >= self.detector_threshold for d in detections)
        
        entities = [e.strip().lower() for e in target_entities if e.strip()]
        auto_dets = []

        if not entities:
            # No explicit entity list: accept if any prior evidence crop had a confirmed hit.
            has_any = any(
                confirmed_hit(v) for v in state.detected_phrases.values()
            ) or any(
                confirmed_hit(ev.detections) for ev in state.evidence_crops
            )
            
            if has_any:
                return StopDecision(
                    should_stop=True,
                    reason="verified_accumulated_evidence",
                    auto_detections=[],
                )
            return StopDecision(
                should_stop=False,
                reason="no_detector_confirmation_yet",
                auto_detections=[],
            )

        missing = []
        for entity in entities:
            if confirmed_hit(state.detected_phrases.get(entity, [])):
                continue
            
            # Auto-verify across accumulated evidence crops if not already detected.
            confirmed = False
            # Check the most recent evidence crops first.
            for ev in reversed(state.evidence_crops):
                if ev.crop_image is None:
                    continue
                dets = detector.detect(
                    ev.crop_image, entity, score_threshold=self.detector_threshold
                )
                if dets:
                    ev.detections.extend(dets)
                    state.detected_phrases.setdefault(entity, []).extend(dets)
                    auto_dets.extend(dets)
                    confirmed = True
                    break
            if not confirmed:
                missing.append(entity)

        if missing:
            return StopDecision(
                should_stop=False,
                reason=f"unverified_entities:{','.join(missing)}",
                auto_detections=auto_dets,
            )

        return StopDecision(
            should_stop=True,
            reason="verified_confidence_and_detector",
            auto_detections=auto_dets,
        )
