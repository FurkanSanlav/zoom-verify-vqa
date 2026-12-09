"""YAML configuration loading with safe parsing and env-based secret resolution."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


@dataclass
class VLMConfig:
    base_url: str = "http://127.0.0.1:8000/v1"
    api_key_env: str = "VLM_API_KEY"
    model: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    temperature: float = 0.0
    max_tokens: int = 256
    timeout_s: float = 120.0
    max_retries: int = 2
    cost_per_1m_input_tokens: float = 0.0
    cost_per_1m_output_tokens: float = 0.0
    spend_cap_usd: float = 10.0
    logprobs: int = 0

    def resolve_api_key(self) -> str:
        """Read API key from environment (never hardcoded in YAML or source)."""
        val = os.getenv(self.api_key_env, "")
        if val:
            return val
        if self.base_url.startswith("http://127.0.0.1") or self.base_url.startswith(
            "http://localhost"
        ):
            return "EMPTY"
        raise RuntimeError(
            f"Missing required environment variable '{self.api_key_env}' for VLM endpoint "
            f"'{self.base_url}'. Set it in .env or your shell."
        )


@dataclass
class ImageConfig:
    overview_max_side: int = 512
    crop_max_side: int = 1024
    grid_size: int = 3
    cell_overlap: float = 0.15
    jpeg_quality: int = 90


@dataclass
class DetectorConfig:
    backend: str = "owlv2"
    model_id: str = "google/owlv2-base-patch16-ensemble"
    device: str = "auto"
    score_threshold: float = 0.25


@dataclass
class AgentConfig:
    step_budget: int = 4
    confidence_threshold: float = 0.80
    use_detector_verifier: bool = True
    use_confidence_stop: bool = True
    max_pinned_crops: int = 3
    parse_retries: int = 1
    require_zoom_before_answer: bool = True
    confidence_source: str = "verbal"


@dataclass
class DataConfig:
    datasets: list[str] = field(
        default_factory=lambda: ["vstar_bench", "hr_bench_4k", "hr_bench_8k"]
    )
    dev_split_size: int = 80
    data_dir: str = "data"


@dataclass
class PathsConfig:
    cache_dir: str = "cache/vlm_responses"
    output_dir: str = "outputs"


@dataclass
class ProjectConfig:
    seed: int = 42
    vlm: VLMConfig = field(default_factory=VLMConfig)
    image: ImageConfig = field(default_factory=ImageConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)


def _merge_dataclass(cls: type, raw: dict[str, Any] | None):
    if not raw:
        return cls()
    valid = {f: raw[f] for f in cls.__dataclass_fields__ if f in raw}
    return cls(**valid)


def load_config(path: str | Path) -> ProjectConfig:
    """Load a ProjectConfig safely from YAML (uses yaml.safe_load)."""
    load_dotenv(override=False)
    cfg_path = Path(path).resolve()
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"Expected YAML mapping in {cfg_path}")
    return ProjectConfig(
        seed=int(raw.get("seed", 42)),
        vlm=_merge_dataclass(VLMConfig, raw.get("vlm")),
        image=_merge_dataclass(ImageConfig, raw.get("image")),
        detector=_merge_dataclass(DetectorConfig, raw.get("detector")),
        agent=_merge_dataclass(AgentConfig, raw.get("agent")),
        data=_merge_dataclass(DataConfig, raw.get("data")),
        paths=_merge_dataclass(PathsConfig, raw.get("paths")),
    )
