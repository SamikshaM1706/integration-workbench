"""Single-function swappable LLM client reading credentials from environment variables."""

from __future__ import annotations

import os
from typing import Any

import httpx

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


class LLMError(RuntimeError):
    """Raised when the LLM configuration is missing or the API call fails."""


def resolve_model(model: str | None = None) -> str:
    """Resolve the active model name without requiring an API key."""
    if model:
        return model
    if env_model := os.getenv("LLM_MODEL"):
        return env_model
    if not os.getenv("LLM_API_KEY") and not os.getenv("OPENAI_API_KEY") and os.getenv("GEMINI_API_KEY"):
        return DEFAULT_GEMINI_MODEL
    return DEFAULT_OPENAI_MODEL


def _resolve_llm_config(model: str | None) -> tuple[str, str, str]:
    """Resolve (api_key, base_url, model_name) from environment variables."""
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")
    env_model = os.getenv("LLM_MODEL")

    if api_key:
        resolved_base = (base_url or DEFAULT_OPENAI_BASE_URL).rstrip("/")
        resolved_model = model or env_model or DEFAULT_OPENAI_MODEL
        return api_key, resolved_base, resolved_model

    if openai_key := os.getenv("OPENAI_API_KEY"):
        resolved_base = (base_url or DEFAULT_OPENAI_BASE_URL).rstrip("/")
        resolved_model = model or env_model or DEFAULT_OPENAI_MODEL
        return openai_key, resolved_base, resolved_model

    if gemini_key := os.getenv("GEMINI_API_KEY"):
        resolved_base = (base_url or DEFAULT_GEMINI_BASE_URL).rstrip("/")
        resolved_model = model or env_model or DEFAULT_GEMINI_MODEL
        return gemini_key, resolved_base, resolved_model

    raise LLMError(
        "Missing LLM API key. Set LLM_API_KEY (or OPENAI_API_KEY / GEMINI_API_KEY) "
        "in your environment."
    )


def call_llm(
    system_prompt: str,
    user_prompt: str,
    *,
    model: str | None = None,
) -> str:
    """Send prompts to an LLM in a single swappable function and return text output.

    Swap providers or models via `model`, `LLM_MODEL`, `LLM_BASE_URL`, and `LLM_API_KEY`
    (or replace this function body with any provider SDK).
    """
    api_key, base_url, resolved_model = _resolve_llm_config(model)
    endpoint = f"{base_url}/chat/completions"

    payload: dict[str, Any] = {
        "model": resolved_model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        response = httpx.post(
            endpoint,
            json=payload,
            headers=headers,
            timeout=httpx.Timeout(connect=10.0, read=120.0, write=10.0, pool=10.0),
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise LLMError(f"LLM request to '{endpoint}' failed: {exc}") from exc

    try:
        data = response.json()
        content = data["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"Unexpected LLM response structure: {exc}") from exc

    if not isinstance(content, str) or not content.strip():
        raise LLMError("LLM returned empty content.")
    return content
