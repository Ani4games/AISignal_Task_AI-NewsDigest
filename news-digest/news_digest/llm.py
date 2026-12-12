"""Small, swappable LLM client.

Groq, Gemini and OpenAI all accept the OpenAI "chat completions" request shape,
so one class covers the three: only the base URL, key and model differ.
We call it with httpx (already a dependency) instead of three vendor SDKs.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional, Protocol

import httpx


class LLMError(Exception):
    """One request failed; the pipeline can skip this story and continue."""


class LLMConfigError(Exception):
    """Wrong key / model / URL. Every call would fail, so stop the run."""


@dataclass
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMClient(Protocol):
    """Anything with this method works, including the fake used in tests."""

    def complete(self, messages: list[dict], schema: dict) -> LLMResponse: ...


# provider -> (base URL, key variable, default model)
PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-20b"),
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "GEMINI_API_KEY",
        "gemini-3.5-flash",
    ),
    # No default model for OpenAI: set LLM_MODEL to one your account can use.
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY", ""),
}


class OpenAICompatibleClient:
    def __init__(
        self, base_url: str, api_key: str, model: str, *,
        client: Optional[httpx.Client] = None, max_retries: int = 4, sleep=time.sleep,
    ):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.client = client or httpx.Client(timeout=60)
        self.max_retries = max_retries
        self.sleep = sleep  # injectable so tests do not actually wait

    def complete(self, messages: list[dict], schema: dict) -> LLMResponse:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,  # extraction should be repeatable, not creative
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "extraction", "strict": True, "schema": schema},
            },
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.post(self.url, json=body, headers=headers)
            except httpx.HTTPError as exc:
                error, wait = f"network error: {exc}", 2**attempt
            else:
                if resp.status_code == 200:
                    return self._parse(resp)
                error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                if resp.status_code in (401, 403, 404):
                    raise LLMConfigError(error)
                # 429 = rate limit (common on free tiers), 5xx = temporary.
                if resp.status_code != 429 and resp.status_code < 500:
                    raise LLMError(error)
                wait = _retry_after(resp) or 2 ** (attempt + 1)
            if attempt < self.max_retries:
                self.sleep(min(wait, 60))
        raise LLMError(error)

    @staticmethod
    def _parse(resp: httpx.Response) -> LLMResponse:
        try:
            data = resp.json()
            text = data["choices"][0]["message"]["content"] or ""
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected response shape: {exc}") from exc
        usage = data.get("usage") or {}
        return LLMResponse(text, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))


def _retry_after(resp: httpx.Response) -> Optional[float]:
    try:
        return float(resp.headers["retry-after"])
    except (KeyError, ValueError):
        return None


def client_from_env() -> OpenAICompatibleClient:
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    if provider not in PROVIDERS:
        raise LLMConfigError(f"LLM_PROVIDER must be one of {sorted(PROVIDERS)}")
    base_url, key_var, default_model = PROVIDERS[provider]
    key = os.getenv(key_var)
    model = os.getenv("LLM_MODEL") or default_model
    if not key:
        raise LLMConfigError(f"{key_var} is not set (put it in .env)")
    if not model:
        raise LLMConfigError("set LLM_MODEL in .env")
    return OpenAICompatibleClient(base_url, key, model)
