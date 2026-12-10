"""Shared data contracts between Track A (Agent/Infra) and Track B (Tools/Data/Eval)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ActionType = Literal["zoom", "back", "detect", "answer"]


@dataclass(frozen=True)
class BBox:
    """Normalized bounding box [x1, y1, x2, y2] in [0.0, 1.0]."""

    x1: float
    y1: float
    x2: float
    y2: float

    def clamp(self) -> BBox:
        x1 = max(0.0, min(1.0, float(self.x1)))
        y1 = max(0.0, min(1.0, float(self.y1)))
        x2 = max(0.0, min(1.0, float(self.x2)))
        y2 = max(0.0, min(1.0, float(self.y2)))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        return BBox(x1=x1, y1=y1, x2=x2, y2=y2)

    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def iou(self, other: BBox) -> float:
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = self.area() + other.area() - inter
        return inter / union if union > 0.0 else 0.0

    def intersection_over_target(self, target: BBox) -> float:
        """Fraction of `target` area covered by this box (useful for search-hit checks)."""
        t_area = target.area()
        if t_area <= 0.0:
            return 0.0
        ix1 = max(self.x1, target.x1)
        iy1 = max(self.y1, target.y1)
        ix2 = min(self.x2, target.x2)
        iy2 = min(self.y2, target.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        return inter / t_area

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        c = self.clamp()
        px1 = round(c.x1 * width)
        py1 = round(c.y1 * height)
        px2 = max(px1 + 1, round(c.x2 * width))
        py2 = max(py1 + 1, round(c.y2 * height))
        return (px1, py1, min(width, px2), min(height, py2))

    def to_list(self) -> list[float]:
        return [round(self.x1, 4), round(self.y1, 4), round(self.x2, 4), round(self.y2, 4)]

    @classmethod
    def full(cls) -> BBox:
        return cls(0.0, 0.0, 1.0, 1.0)

    @classmethod
    def from_list(cls, vals: list[float] | tuple[float, ...]) -> BBox:
        if len(vals) != 4:
            raise ValueError(f"Expected 4 bbox values, got {len(vals)}")
        return cls(float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])).clamp()


@dataclass(frozen=True)
class Detection:
    """Single open-vocabulary detection returned by BaseDetector."""

    label: str
    score: float
    bbox: BBox  # Normalized relative to the crop passed to detect()

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "score": round(self.score, 4), "bbox": self.bbox.to_list()}


@dataclass
class EvidenceCrop:
    """A visited/pinned crop with any detector confirmations found in it."""

    step: int
    region: BBox  # Global normalized bbox in original image
    note: str = ""
    detections: list[Detection] = field(default_factory=list)
    crop_image: Any = None  # Optional PIL.Image kept in memory during episode


@dataclass(frozen=True)
class Sample:
    """Standard benchmark question item returned by data loaders."""

    sample_id: str
    dataset: str
    split: str
    image_path: str
    question: str
    options: dict[str, str]
    answer: str
    category: str = ""
    gt_bbox: BBox | None = None
    gt_bboxes: list[BBox] = field(default_factory=list)


@dataclass(frozen=True)
class Action:
    """Structured action parsed from the VLM's JSON response."""

    action: ActionType
    cell: str | None = None
    bbox: BBox | None = None
    phrase: str | None = None
    option: str | None = None
    confidence: float | None = None
    reason: str = ""
    target_entities: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class VLMResponse:
    """Normalized response from a VLM call (live or cached)."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    cached: bool = False
    model: str = ""
    cost_usd: float = 0.0
    token_logprobs: list[dict[str, Any]] | None = None


@dataclass
class StepTrace:
    """Single step logged for evaluation, error analysis, and Gradio visualization."""

    step: int
    region: list[float]
    action: str
    args: dict[str, Any]
    reason: str
    detections: list[dict[str, Any]] = field(default_factory=list)
    verifier_note: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    cached: bool = False


@dataclass
class AgentState:
    """Mutable per-question agent state."""

    sample: Sample
    step_budget: int
    step: int = 0
    region_stack: list[BBox] = field(default_factory=lambda: [BBox.full()])
    visited_regions: list[BBox] = field(default_factory=lambda: [BBox.full()])
    evidence_crops: list[EvidenceCrop] = field(default_factory=list)
    memory: list[str] = field(default_factory=list)
    detected_phrases: dict[str, list[Detection]] = field(default_factory=dict)
    traces: list[StepTrace] = field(default_factory=list)

    @property
    def current_region(self) -> BBox:
        return self.region_stack[-1]

    @property
    def steps_remaining(self) -> int:
        return max(0, self.step_budget - self.step)


@dataclass
class RunResult:
    """Final per-question JSONL record."""

    sample_id: str
    dataset: str
    split: str
    category: str
    arm: str
    prediction: str
    ground_truth: str
    correct: bool
    confidence: float | None
    stop_reason: str
    vlm_calls: int
    input_tokens: int
    output_tokens: int
    wall_time_s: float
    cost_usd: float
    visited_regions: list[list[float]]
    gt_bbox: list[float] | None
    steps: list[dict[str, Any]]
    confidence_verbal: float | None = None
    confidence_logprob: float | None = None
    gt_bboxes: list[list[float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "dataset": self.dataset,
            "split": self.split,
            "category": self.category,
            "arm": self.arm,
            "prediction": self.prediction,
            "ground_truth": self.ground_truth,
            "correct": self.correct,
            "confidence": self.confidence,
            "confidence_verbal": self.confidence_verbal,
            "confidence_logprob": self.confidence_logprob,
            "stop_reason": self.stop_reason,
            "vlm_calls": self.vlm_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "wall_time_s": round(self.wall_time_s, 4),
            "cost_usd": round(self.cost_usd, 6),
            "visited_regions": self.visited_regions,
            "gt_bbox": self.gt_bbox,
            "gt_bboxes": self.gt_bboxes,
            "steps": self.steps,
        }
