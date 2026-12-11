"""Shared data contracts between Track A (Agent/Infra) and Track B (Tools/Data/Eval)."""

from dataclasses import dataclass, field


def _clip(value):
    """Keep a coordinate inside [0, 1]."""
    return max(0.0, min(1.0, float(value)))


@dataclass(frozen=True)
class BBox:
    """Normalized bounding box [x1, y1, x2, y2] in [0.0, 1.0]."""

    x1: float
    y1: float
    x2: float
    y2: float

    def clamp(self):
        """Return a copy inside the image, with x1 <= x2 and y1 <= y2."""
        x1 = _clip(self.x1)
        y1 = _clip(self.y1)
        x2 = _clip(self.x2)
        y2 = _clip(self.y2)
        # Swap corners that were given in the wrong order.
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        return BBox(x1, y1, x2, y2)

    def area(self):
        width = max(0.0, self.x2 - self.x1)
        height = max(0.0, self.y2 - self.y1)
        return width * height

    def iou(self, other):
        """Intersection over union: 1.0 for identical boxes, 0.0 when they do not touch."""
        overlap = BBox(
            max(self.x1, other.x1),
            max(self.y1, other.y1),
            min(self.x2, other.x2),
            min(self.y2, other.y2),
        )
        overlap_area = overlap.area()
        # Area covered by either box; the overlap would be counted twice otherwise.
        union_area = self.area() + other.area() - overlap_area
        if union_area <= 0.0:
            return 0.0
        return overlap_area / union_area

    def intersection_over_target(self, target):
        """Fraction of `target` area covered by this box (useful for search-hit checks)."""
        target_area = target.area()
        if target_area <= 0.0:
            return 0.0
        overlap = BBox(
            max(self.x1, target.x1),
            max(self.y1, target.y1),
            min(self.x2, target.x2),
            min(self.y2, target.y2),
        )
        return overlap.area() / target_area

    def to_pixels(self, width, height):
        """Integer pixel corners for cropping, at least 1 pixel wide and tall."""
        box = self.clamp()
        left = round(box.x1 * width)
        top = round(box.y1 * height)
        right = max(left + 1, round(box.x2 * width))
        bottom = max(top + 1, round(box.y2 * height))
        return (left, top, min(width, right), min(height, bottom))

    def to_list(self):
        """Rounded [x1, y1, x2, y2] for JSON output."""
        return [round(self.x1, 4), round(self.y1, 4), round(self.x2, 4), round(self.y2, 4)]

    # The two methods below make a new box without needing an existing one:
    # BBox.full() and BBox.from_list([...]).
    @staticmethod
    def full():
        """The whole image."""
        return BBox(0.0, 0.0, 1.0, 1.0)

    @staticmethod
    def from_list(values):
        """Build a clamped box from [x1, y1, x2, y2], e.g. read from JSON."""
        if len(values) != 4:
            raise ValueError(f"Expected 4 bbox values, got {len(values)}")
        box = BBox(float(values[0]), float(values[1]), float(values[2]), float(values[3]))
        return box.clamp()


@dataclass(frozen=True)
class Detection:
    """Single open-vocabulary detection returned by BaseDetector."""

    label: str
    score: float
    bbox: BBox  # Normalized relative to the crop passed to detect()

    def to_dict(self):
        return {"label": self.label, "score": round(self.score, 4), "bbox": self.bbox.to_list()}


@dataclass
class EvidenceCrop:
    """A visited/pinned crop with any detector confirmations found in it."""

    step: int
    region: BBox  # Global normalized bbox in original image
    note: str = ""
    detections: list[Detection] = field(default_factory=list)
    crop_image: object = None  # Optional PIL.Image kept in memory during episode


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

    action: str  # "zoom", "back", "detect" or "answer"
    cell: str | None = None
    bbox: BBox | None = None
    phrase: str | None = None
    option: str | None = None
    confidence: float | None = None
    reason: str = ""
    target_entities: list[str] = field(default_factory=list)
    target: str = ""  # zoom only: the object the model is looking for (used by the detector on step 1)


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
    token_logprobs: list | None = None


@dataclass
class StepTrace:
    """Single step logged for evaluation, error analysis, and Gradio visualization."""

    step: int
    region: list[float]
    action: str
    args: dict
    reason: str
    detections: list = field(default_factory=list)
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
    # Every new state gets its own list, starting at the full image.
    region_stack: list[BBox] = field(default_factory=lambda: [BBox.full()])
    visited_regions: list[BBox] = field(default_factory=lambda: [BBox.full()])
    evidence_crops: list[EvidenceCrop] = field(default_factory=list)
    memory: list[str] = field(default_factory=list)
    detected_phrases: dict[str, list[Detection]] = field(default_factory=dict)
    traces: list[StepTrace] = field(default_factory=list)

    # @property lets these be read like fields: state.current_region, state.steps_remaining.
    @property
    def current_region(self):
        """The view the agent is looking at now (top of the zoom stack)."""
        return self.region_stack[-1]

    @property
    def steps_remaining(self):
        """Steps left, counting the current one (on step 1 of 4 this is 4)."""
        return max(0, self.step_budget - self.step + 1)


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
    steps: list
    confidence_verbal: float | None = None
    confidence_logprob: float | None = None
    gt_bboxes: list[list[float]] = field(default_factory=list)

    def to_dict(self):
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
