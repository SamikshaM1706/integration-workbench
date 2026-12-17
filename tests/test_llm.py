"""Tests for the single-function swappable LLM client."""

from __future__ import annotations

import json

import httpx
import pytest

from integration_builder import llm


def test_call_llm_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("LLM_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(llm.LLMError, match="Missing LLM API key"):
        llm.call_llm("sys", "user")


def test_call_llm_posts_to_configured_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-secret-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.local/v1/")
    monkeypatch.setenv("LLM_MODEL", "custom-model")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    captured: dict[str, object] = {}

    def fake_post(url: str, *, json: dict, headers: dict, timeout: object) -> httpx.Response:
        captured["url"] = url
        captured["payload"] = json
        captured["headers"] = headers
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"ok": true}'}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)

    result = llm.call_llm("system instructions", "user prompt", model="override-model")
    assert result == '{"ok": true}'
    assert captured["url"] == "https://llm.local/v1/chat/completions"
    assert captured["headers"] == {
        "Authorization": "Bearer test-secret-key",
        "Content-Type": "application/json",
    }
    assert captured["payload"]["model"] == "override-model"


def test_call_llm_gemini_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")

    captured: dict[str, object] = {}

    def fake_post(url: str, *, json: dict, headers: dict, timeout: object) -> httpx.Response:
        captured["url"] = url
        captured["model"] = json["model"]
        return httpx.Response(
            200,
            content=json_bytes({"choices": [{"message": {"content": "hello"}}]}),
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)

    assert llm.call_llm("sys", "usr") == "hello"
    assert captured["url"] == f"{llm.DEFAULT_GEMINI_BASE_URL}/chat/completions"
    assert captured["model"] == llm.DEFAULT_GEMINI_MODEL


def json_bytes(obj: object) -> bytes:
    return json.dumps(obj).encode("utf-8")
