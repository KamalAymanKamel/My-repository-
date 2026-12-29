from __future__ import annotations

import time
from typing import Any

from .types import LLMResponse, ModelSpec


class OpenAIProvider:
    def __init__(self, api_key: str | None = None, timeout: float = 120.0, client: Any = None):
        if client is not None:
            self.client = client
        else:
            from openai import OpenAI
            self.client = OpenAI(api_key=api_key, timeout=timeout)

    def generate(
        self, spec: ModelSpec, prompt: str, system: str | None,
        max_tokens: int, temperature: float | None,
    ) -> LLMResponse:
        start = time.perf_counter()
        if spec.api == "chat":
            messages = ([{"role": "system", "content": system}] if system else []) + [
                {"role": "user", "content": prompt}
            ]
            kwargs: dict[str, Any] = {"model": spec.model, "messages": messages, "max_tokens": max_tokens}
            if temperature is not None:
                kwargs["temperature"] = temperature
            resp = self.client.chat.completions.create(**kwargs)
            text = resp.choices[0].message.content or ""
            in_tok = getattr(resp.usage, "prompt_tokens", 0) or 0
            out_tok = getattr(resp.usage, "completion_tokens", 0) or 0
        else:
            kwargs = {"model": spec.model, "input": prompt, "max_output_tokens": max_tokens}
            if system:
                kwargs["instructions"] = system
            if temperature is not None:
                kwargs["temperature"] = temperature
            resp = self.client.responses.create(**kwargs)
            text = resp.output_text or ""
            in_tok = getattr(resp.usage, "input_tokens", 0) or 0
            out_tok = getattr(resp.usage, "output_tokens", 0) or 0
        latency = (time.perf_counter() - start) * 1000
        return LLMResponse(
            text=text, model=spec.model, provider="openai", model_alias=spec.name,
            input_tokens=in_tok, output_tokens=out_tok,
            cost_usd=spec.estimated_cost(in_tok, out_tok), latency_ms=round(latency, 2),
        )


class AnthropicProvider:
    def __init__(self, api_key: str | None = None, timeout: float = 120.0, client: Any = None):
        if client is not None:
            self.client = client
        else:
            from anthropic import Anthropic
            self.client = Anthropic(api_key=api_key, timeout=timeout)

    def generate(
        self, spec: ModelSpec, prompt: str, system: str | None,
        max_tokens: int, temperature: float | None,
    ) -> LLMResponse:
        start = time.perf_counter()
        kwargs: dict[str, Any] = {
            "model": spec.model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system
        if temperature is not None:
            kwargs["temperature"] = temperature
        resp = self.client.messages.create(**kwargs)
        text = "".join(
            block.text for block in resp.content if getattr(block, "type", None) == "text"
        )
        in_tok = getattr(resp.usage, "input_tokens", 0) or 0
        out_tok = getattr(resp.usage, "output_tokens", 0) or 0
        latency = (time.perf_counter() - start) * 1000
        return LLMResponse(
            text=text, model=spec.model, provider="anthropic", model_alias=spec.name,
            input_tokens=in_tok, output_tokens=out_tok,
            cost_usd=spec.estimated_cost(in_tok, out_tok), latency_ms=round(latency, 2),
        )
