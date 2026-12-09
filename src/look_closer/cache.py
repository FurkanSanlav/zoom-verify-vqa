"""Deterministic SHA-256 disk cache for VLM responses."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from look_closer.types import VLMResponse


class DiskResponseCache:
    """Stores VLM responses as JSON files keyed by a SHA-256 content hash."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def make_key(
        *,
        model: str,
        temperature: float,
        prompt: str,
        image_payloads: list[str],
        logprobs: int = 0,
    ) -> str:
        hasher = hashlib.sha256()
        payload = {
            "model": model,
            "temperature": temperature,
            "prompt": prompt,
            "images_sha256": [
                hashlib.sha256(img.encode("utf-8")).hexdigest() for img in image_payloads
            ],
        }
        if logprobs:
            payload["logprobs"] = logprobs
        hasher.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
        return hasher.hexdigest()

    def _path_for_key(self, key: str) -> Path:
        if not key or not all(c in "0123456789abcdef" for c in key):
            raise ValueError("Cache key must be a lowercase hexadecimal digest")
        target = (self.cache_dir / f"{key}.json").resolve()
        if target.parent != self.cache_dir:
            raise ValueError("Resolved cache path escapes cache_dir")
        return target

    def get(self, key: str) -> VLMResponse | None:
        path = self._path_for_key(key)
        if not path.is_file():
            return None
        with path.open("r", encoding="utf-8") as fh:
            data: dict[str, Any] = json.load(fh)
        return VLMResponse(
            text=str(data["text"]),
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            latency_s=0.0,
            cached=True,
            model=str(data.get("model", "")),
            cost_usd=0.0,
            token_logprobs=data.get("token_logprobs"),
        )

    def put(self, key: str, response: VLMResponse) -> None:
        path = self._path_for_key(key)
        tmp_path = path.with_suffix(".tmp")
        record = {
            "text": response.text,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "model": response.model,
        }
        if response.token_logprobs is not None:
            record["token_logprobs"] = response.token_logprobs
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(record, fh, ensure_ascii=False, indent=2)
        tmp_path.replace(path)
