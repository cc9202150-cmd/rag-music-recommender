"""Thin LLM client over any OpenAI-compatible endpoint (OpenRouter by default).

Design choice: failures raise `LLMError` instead of silently returning defaults. In the
original notebook a wrong model id made every call fail quietly, and three "benchmark"
runs ended up scoring the fallback path instead of the model.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol


class LLMError(RuntimeError):
    """Raised when the LLM call fails or returns unparseable output."""


def extract_json(text: str | None) -> dict[str, Any] | None:
    """Best-effort extraction of a JSON object from an LLM reply."""
    if not text:
        return None
    text = re.sub(r"```(?:json)?", "", text).strip()
    candidates = [text]
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        candidates.append(match.group())
    for cand in candidates:
        for variant in (cand, re.sub(r",(\s*[}\]])", r"\1", cand)):  # tolerate trailing commas
            try:
                obj = json.loads(variant)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    return None


@dataclass
class Usage:
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0


@dataclass
class TokenTracker:
    """Token and latency accounting, grouped by category (e.g. 'recommend', 'judge')."""

    by_category: dict[str, Usage] = field(default_factory=dict)

    def add(self, category: str, input_tokens: int, output_tokens: int, latency_s: float) -> None:
        u = self.by_category.setdefault(category, Usage())
        u.requests += 1
        u.input_tokens += input_tokens
        u.output_tokens += output_tokens
        u.latency_s += latency_s

    def summary(self) -> dict[str, dict[str, float]]:
        return {
            cat: {
                "requests": u.requests,
                "input_tokens": u.input_tokens,
                "output_tokens": u.output_tokens,
                "avg_latency_s": round(u.latency_s / max(u.requests, 1), 2),
            }
            for cat, u in self.by_category.items()
        }


class ChatModel(Protocol):
    model: str

    def complete(self, prompt: str, *, max_tokens: int = 800, category: str = "recommend") -> str: ...


class OpenRouterChat:
    """Chat completion via an OpenAI-compatible API."""

    def __init__(self, model: str, api_key: str | None, base_url: str, tracker: TokenTracker | None = None):
        if not api_key:
            raise LLMError("OPENROUTER_API_KEY is not set. Copy .env.example to .env and fill it in.")
        from openai import OpenAI

        self.model = model
        self.tracker = tracker or TokenTracker()
        self._client = OpenAI(base_url=base_url, api_key=api_key)

    def complete(self, prompt: str, *, max_tokens: int = 800, category: str = "recommend") -> str:
        start = time.perf_counter()
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
                extra_headers={"X-Title": "music-rag"},
            )
        except Exception as exc:  # network, auth, unknown model id, rate limit...
            raise LLMError(f"{self.model}: {exc}") from exc
        latency = time.perf_counter() - start
        usage = getattr(resp, "usage", None)
        self.tracker.add(
            category,
            getattr(usage, "prompt_tokens", 0) or 0,
            getattr(usage, "completion_tokens", 0) or 0,
            latency,
        )
        content = resp.choices[0].message.content if resp.choices else None
        if not content:
            raise LLMError(f"{self.model}: empty response")
        return content


def complete_json(llm: ChatModel, prompt: str, *, max_tokens: int = 800, category: str = "recommend") -> dict:
    """complete() + JSON parsing for any ChatModel implementation."""
    text = llm.complete(prompt, max_tokens=max_tokens, category=category)
    parsed = extract_json(text)
    if parsed is None:
        raise LLMError(f"{getattr(llm, 'model', '?')}: could not parse JSON from reply: {text[:200]!r}")
    return parsed
