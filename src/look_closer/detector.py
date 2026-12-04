"""Open-vocabulary detector wrappers (OWLv2 / Grounding DINO) and offline StubDetector.

Track B owns model selection, threshold calibration, and GPU optimization here.
"""

from __future__ import annotations

from typing import Any, Protocol

from look_closer.config import DetectorConfig
from look_closer.types import BBox, Detection


class BaseDetector(Protocol):
    def detect(
        self,
        image: Any,
        phrase: str,
        score_threshold: float | None = None,
    ) -> list[Detection]: ...


class StubDetector:
    """Deterministic in-memory detector for offline unit tests and dry runs."""

    def __init__(self, responses: dict[str, list[Detection]] | None = None) -> None:
        self.responses = responses or {}
        self.calls: list[str] = []


    def detect(
        self,
        image: Any,
        phrase: str,
        score_threshold: float | None = None,
    ) -> list[Detection]:
        key = phrase.strip().lower()
        self.calls.append(key)
        threshold = 0.0 if score_threshold is None else score_threshold
        raw = self.responses.get(key, [])
        return [d for d in raw if d.score >= threshold]


class OWLv2Detector:
    """Hugging Face OWLv2 zero-shot object detector (fits easily on a 6 GB local GPU)."""

    def __init__(
        self,
        model_id: str = "google/owlv2-base-patch16-ensemble",
        device: str = "auto",
        score_threshold: float = 0.25,
    ) -> None:
        self.model_id = model_id
        self.device_pref = device
        self.score_threshold = score_threshold
        self._processor = None
        self._model = None
        self._device = None

    def _load(self) -> None:
        # Reuse the loaded model across detection calls.
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoProcessor, Owlv2ForObjectDetection
        except ImportError as exc:
            raise ImportError(
                "torch and transformers are required for OWLv2Detector. Install via: "
                "uv sync --all-extras"
            ) from exc

        if self.device_pref == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self.device_pref

        self._processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=False)
        self._model = Owlv2ForObjectDetection.from_pretrained(
            self.model_id, trust_remote_code=False
        ).to(self._device)
        self._model.eval()

    def detect(
        self,
        image: Any,
        phrase: str,
        score_threshold: float | None = None,
    ) -> list[Detection]:
        # Skip model loading when no target is provided.
        query = phrase.strip()
        
        if not query:
            return []

        self._load()
        import torch

        thresh = self.score_threshold if score_threshold is None else score_threshold
        inputs = self._processor(text=[[query]], images=image, return_tensors="pt").to(
            self._device
        )
        
        # Disable gradient tracking during inference.
        with torch.no_grad():
            outputs = self._model(**inputs)

        target_sizes = torch.tensor([(image.height, image.width)], device=self._device)
        results = self._processor.post_process_grounded_object_detection(
            outputs=outputs,
            target_sizes=target_sizes,
            threshold=thresh,
        )[0]

        detections = []
        
        w, h = float(image.width), float(image.height)
        for box, score in zip(results["boxes"].tolist(), results["scores"].tolist()):
            # Convert pixel coordinates into normalized [0, 1] coordinates.
            norm_box = BBox(box[0] / w, box[1] / h, box[2] / w, box[3] / h).clamp()
            detections.append(Detection(label=query, score=float(score), bbox=norm_box))
            
        detections.sort(key=lambda d: d.score, reverse=True)
        return detections


class GroundingDINODetector:
    """Hugging Face Grounding DINO wrapper (alternative to OWLv2)."""

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-tiny",
        device: str = "auto",
        score_threshold: float = 0.25,
    ) -> None:
        self.model_id = model_id
        self.device_pref = device
        self.score_threshold = score_threshold
        self._processor = None
        self._model = None
        self._device = None

    def _load(self) -> None:
        # Reuse the loaded model across detection calls.
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "torch and transformers are required for GroundingDINODetector. Install via: "
                "uv sync --all-extras"
            ) from exc

        if self.device_pref == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self.device_pref

        self._processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=False)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.model_id, trust_remote_code=False
        ).to(self._device)
        self._model.eval()

    def detect(
        self,
        image: Any,
        phrase: str,
        score_threshold: float | None = None,
    ) -> list[Detection]:
        # Skip model loading when no target is provided.
        query = phrase.strip().lower()
        if not query:
            return []
        
        self._load()
        import torch

        thresh = self.score_threshold if score_threshold is None else score_threshold
        
        # Grounding DINO expects text queries ending with a period.
        if not query.endswith("."):
            query = f"{query}."

        inputs = self._processor(images=image, text=query, return_tensors="pt").to(self._device)
        with torch.no_grad():
            outputs = self._model(**inputs)

        results = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=thresh,
            text_threshold=thresh,
            target_sizes=[(image.height, image.width)],  # H, W order
        )[0]

        detections = []
        w, h = float(image.width), float(image.height)
        for box, score in zip(results["boxes"].tolist(), results["scores"].tolist()):
            norm_box = BBox(box[0] / w, box[1] / h, box[2] / w, box[3] / h).clamp()
            detections.append(
                Detection(label=phrase.strip(), score=float(score), bbox=norm_box)
            )
        detections.sort(key=lambda d: d.score, reverse=True)
        return detections


def build_detector(cfg: DetectorConfig) -> BaseDetector:
    """Instantiate the configured open-vocabulary detector backend."""
    
    backend = cfg.backend.lower()
    if backend == "stub": 
        return StubDetector()
    if backend == "owlv2":
        return OWLv2Detector(
            model_id=cfg.model_id,
            device=cfg.device,
            score_threshold=cfg.score_threshold,
        )
    if backend == "grounding_dino":
        return GroundingDINODetector(
            model_id=cfg.model_id,
            device=cfg.device,
            score_threshold=cfg.score_threshold,
        )
    raise ValueError(f"Unknown detector backend: '{cfg.backend}'")

