"""OpenAI-compatible VLM client supporting Kaggle vLLM and hosted APIs with spend cap."""

from __future__ import annotations

import time
from typing import Protocol

from look_closer.cache import DiskResponseCache
from look_closer.config import VLMConfig
from look_closer.types import VLMResponse


def _token_logprobs(choice) -> list[dict] | None:
    content = getattr(getattr(choice, "logprobs", None), "content", None)
    if not content:
        return None
    out = []
    for item in content:
        top = {alt.token: alt.logprob for alt in (item.top_logprobs or [])}
        top.setdefault(item.token, item.logprob)
        out.append({"token": item.token, "top": top})
    return out


class SpendCapExceededError(RuntimeError):
    """Raised when cumulative API spend reaches the configured hard cap."""


class BaseVLMClient(Protocol):
    def generate(self, prompt: str, image_data_uris: list[str]) -> VLMResponse: ...


class OpenAICompatibleVLMClient:
    """Thin wrapper over OpenAI chat completions (works with vLLM and hosted APIs)."""

    def __init__(
        self,
        cfg: VLMConfig,
        cache: DiskResponseCache | None = None,
    ) -> None:
        self.cfg = cfg
        self.cache = cache
        self.total_spend_usd = 0.0
        self._client = None

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "The 'openai' package is required. Install dependencies via: "
                "uv sync --all-extras"
            ) from exc
        api_key = self.cfg.resolve_api_key()
        self._client = OpenAI(
            base_url=self.cfg.base_url,
            api_key=api_key,
            timeout=self.cfg.timeout_s,
            max_retries=self.cfg.max_retries,
        )
        return self._client

    def _estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            (input_tokens / 1_000_000.0) * self.cfg.cost_per_1m_input_tokens
            + (output_tokens / 1_000_000.0) * self.cfg.cost_per_1m_output_tokens
        )

    def generate(self, prompt: str, image_data_uris: list[str]) -> VLMResponse:
        cache_key = None
        if self.cache is not None:
            cache_key = self.cache.make_key(
                model=self.cfg.model,
                temperature=self.cfg.temperature,
                prompt=prompt,
                image_payloads=image_data_uris,
                logprobs=self.cfg.logprobs,
            )
            hit = self.cache.get(cache_key)
            if hit is not None:
                return hit

        if self.cfg.spend_cap_usd > 0 and self.total_spend_usd >= self.cfg.spend_cap_usd:
            raise SpendCapExceededError(
                f"Hard spend cap reached (${self.total_spend_usd:.4f} >= "
                f"${self.cfg.spend_cap_usd:.2f}). Aborting further API calls."
            )

        client = self._ensure_client()
        content: list[dict] = [{"type": "text", "text": prompt}]
        for uri in image_data_uris:
            content.append({"type": "image_url", "image_url": {"url": uri}})

        extra = {"logprobs": True, "top_logprobs": self.cfg.logprobs} if self.cfg.logprobs else {}
        t0 = time.perf_counter()
        completion = client.chat.completions.create(
            model=self.cfg.model,
            temperature=self.cfg.temperature,
            max_tokens=self.cfg.max_tokens,
            messages=[{"role": "user", "content": content}],
            **extra,
        )
        elapsed = time.perf_counter() - t0

        text = (completion.choices[0].message.content or "").strip()
        usage = getattr(completion, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        cost = self._estimate_cost(in_tok, out_tok)
        self.total_spend_usd += cost

        resp = VLMResponse(
            text=text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_s=elapsed,
            cached=False,
            model=self.cfg.model,
            cost_usd=cost,
            token_logprobs=_token_logprobs(completion.choices[0]),
        )
        if self.cache is not None and cache_key is not None:
            self.cache.put(cache_key, resp)
        return resp
