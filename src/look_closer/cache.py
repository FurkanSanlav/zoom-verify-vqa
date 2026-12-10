"""Deterministic SHA-256 disk cache for VLM responses."""

import hashlib
import json
from pathlib import Path

from look_closer.types import VLMResponse


class DiskResponseCache:
    """Stores VLM responses as JSON files keyed by a SHA-256 content hash."""

    def __init__(self, cache_dir):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def make_key(self, model, temperature, prompt, image_payloads, logprobs=0):
        """Hash everything that changes the model's answer into one cache key."""
        # Hash each image on its own, so the key input stays small even for big images.
        image_hashes = []
        for image in image_payloads:
            image_hashes.append(hashlib.sha256(image.encode("utf-8")).hexdigest())

        payload = {
            "model": model,
            "temperature": temperature,
            "prompt": prompt,
            "images_sha256": image_hashes,
        }
        # Only added when used, so keys made before log-probs existed stay the same.
        if logprobs:
            payload["logprobs"] = logprobs

        # sort_keys gives the same JSON text (and so the same hash) every time.
        text = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get(self, key):
        """Return the saved response for `key`, or None if we have not seen it yet."""
        path = self.cache_dir / f"{key}.json"
        if not path.is_file():
            return None

        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        # A cached answer costs nothing and takes no time.
        return VLMResponse(
            text=data["text"],
            input_tokens=data.get("input_tokens", 0),
            output_tokens=data.get("output_tokens", 0),
            latency_s=0.0,
            cached=True,
            model=data.get("model", ""),
            cost_usd=0.0,
            token_logprobs=data.get("token_logprobs"),
        )

    def put(self, key, response):
        """Save a response under `key`."""
        path = self.cache_dir / f"{key}.json"
        record = {
            "text": response.text,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "model": response.model,
        }
        if response.token_logprobs is not None:
            record["token_logprobs"] = response.token_logprobs

        # Write to a temporary file first and then rename it, so a run killed
        # mid-write never leaves a half-written JSON file behind.
        tmp_path = path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
        tmp_path.replace(path)
