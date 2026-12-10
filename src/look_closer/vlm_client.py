"""OpenAI-compatible VLM client supporting Kaggle vLLM and hosted APIs with spend cap."""

import time

from openai import OpenAI

from look_closer.types import VLMResponse


def _token_logprobs(choice):
    """Turn the server's per-token log-probabilities into plain dicts we can save as JSON."""
    # The server only sends these when we asked for them (cfg.logprobs > 0).
    if choice.logprobs is None or not choice.logprobs.content:
        return None

    tokens = []
    for item in choice.logprobs.content:
        top = {}
        for alternative in item.top_logprobs or []:
            top[alternative.token] = alternative.logprob
        # Make sure the chosen token itself is always in the list.
        if item.token not in top:
            top[item.token] = item.logprob
        tokens.append({"token": item.token, "top": top})
    return tokens


class SpendCapExceededError(RuntimeError):
    """Raised when cumulative API spend reaches the configured hard cap."""


class OpenAICompatibleVLMClient:
    """Thin wrapper over OpenAI chat completions (works with vLLM and hosted APIs)."""

    def __init__(self, cfg, cache=None):
        self.cfg = cfg
        self.cache = cache
        self.total_spend_usd = 0.0
        # Created on the first real call, so cache-only runs need no API key or server.
        self._client = None

    def _get_client(self):
        if self._client is None:
            self._client = OpenAI(
                base_url=self.cfg.base_url,
                api_key=self.cfg.resolve_api_key(),
                timeout=self.cfg.timeout_s,
                max_retries=self.cfg.max_retries,
            )
        return self._client

    def _estimate_cost(self, input_tokens, output_tokens):
        input_cost = input_tokens / 1_000_000 * self.cfg.cost_per_1m_input_tokens
        output_cost = output_tokens / 1_000_000 * self.cfg.cost_per_1m_output_tokens
        return input_cost + output_cost

    def generate(self, prompt, image_data_uris):
        """Return the model's reply, from the cache if we have asked this before."""
        cache_key = None
        if self.cache is not None:
            cache_key = self.cache.make_key(
                model=self.cfg.model,
                temperature=self.cfg.temperature,
                prompt=prompt,
                image_payloads=image_data_uris,
                logprobs=self.cfg.logprobs,
            )
            saved = self.cache.get(cache_key)
            if saved is not None:
                return saved

        if self.cfg.spend_cap_usd > 0 and self.total_spend_usd >= self.cfg.spend_cap_usd:
            raise SpendCapExceededError(
                f"Hard spend cap reached (${self.total_spend_usd:.4f} >= "
                f"${self.cfg.spend_cap_usd:.2f}). Aborting further API calls."
            )

        # One user message: the prompt text followed by the images.
        content = [{"type": "text", "text": prompt}]
        for uri in image_data_uris:
            content.append({"type": "image_url", "image_url": {"url": uri}})

        request = {
            "model": self.cfg.model,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "messages": [{"role": "user", "content": content}],
        }
        # Ask for token log-probabilities only when the config wants them.
        if self.cfg.logprobs > 0:
            request["logprobs"] = True
            request["top_logprobs"] = self.cfg.logprobs

        start_time = time.perf_counter()
        completion = self._get_client().chat.completions.create(**request)
        elapsed = time.perf_counter() - start_time

        choice = completion.choices[0]
        text = (choice.message.content or "").strip()

        # Some servers leave out the token counts; then we count 0.
        input_tokens = 0
        output_tokens = 0
        if completion.usage is not None:
            input_tokens = completion.usage.prompt_tokens or 0
            output_tokens = completion.usage.completion_tokens or 0

        cost = self._estimate_cost(input_tokens, output_tokens)
        self.total_spend_usd += cost

        response = VLMResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_s=elapsed,
            cached=False,
            model=self.cfg.model,
            cost_usd=cost,
            token_logprobs=_token_logprobs(choice),
        )
        if cache_key is not None:
            self.cache.put(cache_key, response)
        return response
