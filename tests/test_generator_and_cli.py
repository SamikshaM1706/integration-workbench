"""Tests for generator validation, CLI flow, and generated integration contract."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import pytest

from integration_builder import cli
from integration_builder.fetcher import FetchedDocs
from integration_builder.generator import GenerationError, generate_integration

SAMPLE_CLIENT_PY = '''"""Generated Calendly HTTP client."""

from __future__ import annotations

import json
import logging
import os
import random
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import requests


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        extra_fields = getattr(record, "structured_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        return json.dumps(payload, default=str)


def get_logger(name: str = "calendly_integration") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(_JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    stripped = value.strip()
    try:
        return max(0.0, float(stripped))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(stripped)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError):
        return None


class CalendlyClient:
    def __init__(
        self,
        *,
        base_url: str = "https://api.calendly.com",
        timeout: tuple[float, float] = (5.0, 30.0),
        max_retries: int = 4,
        backoff_base: float = 0.5,
    ) -> None:
        token = os.getenv("CALENDLY_API_TOKEN", "").strip()
        if not token:
            raise RuntimeError("CALENDLY_API_TOKEN environment variable is required.")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.logger = get_logger()
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
            }
        )

    def __enter__(self) -> "CalendlyClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        self.session.close()

    def request(self, method: str, path_or_url: str, **kwargs: Any) -> dict[str, Any]:
        url = (
            path_or_url
            if path_or_url.startswith(("http://", "https://"))
            else f"{self.base_url}/{path_or_url.lstrip('/')}"
        )
        kwargs.setdefault("timeout", self.timeout)

        for attempt in range(self.max_retries + 1):
            started = time.monotonic()
            try:
                resp = self.session.request(method, url, **kwargs)
            except requests.RequestException as exc:
                if attempt >= self.max_retries:
                    raise
                delay = self.backoff_base * (2**attempt) + random.uniform(0.0, 0.2)
                self.logger.warning(
                    "http_request_error",
                    extra={
                        "structured_fields": {
                            "method": method,
                            "url": url,
                            "attempt": attempt + 1,
                            "wait_seconds": round(delay, 3),
                            "error": str(exc),
                        }
                    },
                )
                time.sleep(delay)
                continue

            elapsed_ms = round((time.monotonic() - started) * 1000, 2)
            if resp.status_code in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                delay = (
                    retry_after
                    if retry_after is not None
                    else self.backoff_base * (2**attempt) + random.uniform(0.0, 0.2)
                )
                self.logger.warning(
                    "http_retry",
                    extra={
                        "structured_fields": {
                            "method": method,
                            "url": url,
                            "status_code": resp.status_code,
                            "attempt": attempt + 1,
                            "wait_seconds": round(delay, 3),
                            "duration_ms": elapsed_ms,
                        }
                    },
                )
                time.sleep(delay)
                continue

            self.logger.info(
                "http_response",
                extra={
                    "structured_fields": {
                        "method": method,
                        "url": url,
                        "status_code": resp.status_code,
                        "attempt": attempt + 1,
                        "duration_ms": elapsed_ms,
                    }
                },
            )
            resp.raise_for_status()
            return resp.json()

        raise RuntimeError("Exhausted retries")
'''

SAMPLE_SYNC_PY = '''"""Generated Calendly sync helpers."""

from __future__ import annotations

from typing import Any


def _paginate(
    client: Any,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    max_pages: int = 50,
) -> list[dict[str, Any]]:
    if max_pages < 1:
        raise ValueError("max_pages must be >= 1")

    items: list[dict[str, Any]] = []
    query = dict(params or {})
    page = 0

    while page < max_pages:
        page += 1
        data = client.request("GET", path, params=query)
        batch = data.get("collection", [])
        if isinstance(batch, list):
            items.extend(batch)

        pagination = data.get("pagination") or {}
        next_token = pagination.get("next_page_token")
        client.logger.info(
            "sync_page_fetched",
            extra={
                "structured_fields": {
                    "path": path,
                    "page": page,
                    "items_in_page": len(batch),
                    "has_next": bool(next_token),
                }
            },
        )
        if not next_token:
            return items
        query["page_token"] = next_token

    client.logger.warning(
        "sync_page_cap_reached",
        extra={"structured_fields": {"path": path, "max_pages": max_pages}},
    )
    return items


def fetch_users(client: Any, *, organization_uri: str | None = None, max_pages: int = 50) -> list[dict[str, Any]]:
    org = organization_uri
    if not org:
        me = client.request("GET", "/users/me")
        org = me["resource"]["current_organization"]
    return _paginate(client, "/organization_memberships", params={"organization": org}, max_pages=max_pages)


def fetch_usage(client: Any, *, organization_uri: str | None = None, max_pages: int = 50) -> list[dict[str, Any]]:
    org = organization_uri
    if not org:
        me = client.request("GET", "/users/me")
        org = me["resource"]["current_organization"]
    return _paginate(client, "/scheduled_events", params={"organization": org}, max_pages=max_pages)
'''


def _valid_llm_payload() -> str:
    return json.dumps(
        {
            "app_name": "calendly",
            "auth_env_var": "CALENDLY_API_TOKEN",
            "base_url": "https://api.calendly.com",
            "files": {
                "__init__.py": '"""Calendly integration."""\n',
                "client.py": SAMPLE_CLIENT_PY,
                "sync.py": SAMPLE_SYNC_PY,
                "requirements.txt": "requests>=2.31.0\n",
                "README.md": "# Calendly Integration\n\nSet `CALENDLY_API_TOKEN`.\n",
            },
        }
    )


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_generate_integration_writes_and_validates_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = FetchedDocs(
        source_url="https://developer.calendly.com/api-docs/4b402d5ab3edd-calendly-developer",
        content="Calendly API docs with auth, users, scheduled_events, page_token, 429 Retry-After.",
    )
    result = generate_integration(
        docs,
        app_name="calendly",
        goals=["auth", "list users", "usage data"],
        out_dir=tmp_path,
        llm_fn=lambda sys_p, usr_p, model=None: f"```json\n{_valid_llm_payload()}\n```",
    )

    out_app = tmp_path / "calendly"
    assert result.output_dir == out_app
    for fname in ("__init__.py", "client.py", "sync.py", "requirements.txt", "README.md"):
        assert (out_app / fname).is_file()

    # Runtime verification of generated client.py and sync.py
    monkeypatch.delenv("CALENDLY_API_TOKEN", raising=False)
    client_mod = _load_module("gen_calendly_client", out_app / "client.py")
    sync_mod = _load_module("gen_calendly_sync", out_app / "sync.py")

    with pytest.raises(RuntimeError, match="CALENDLY_API_TOKEN"):
        client_mod.CalendlyClient()

    monkeypatch.setenv("CALENDLY_API_TOKEN", "secret-token-value")
    sleep_calls: list[float] = []
    monkeypatch.setattr(client_mod.time, "sleep", sleep_calls.append)

    resp_429 = MagicMock(status_code=429, headers={"Retry-After": "3"})
    resp_me = MagicMock(
        status_code=200,
        headers={},
        json=lambda: {"resource": {"current_organization": "https://api.calendly.com/organizations/ORG1"}},
    )
    resp_page1 = MagicMock(
        status_code=200,
        headers={},
        json=lambda: {"collection": [{"id": 1}], "pagination": {"next_page_token": "tok2"}},
    )
    resp_page2 = MagicMock(
        status_code=200,
        headers={},
        json=lambda: {"collection": [{"id": 2}], "pagination": {"next_page_token": "tok3"}},
    )

    with client_mod.CalendlyClient() as client:
        client.session.request = MagicMock(side_effect=[resp_429, resp_me, resp_page1, resp_page2])
        users = sync_mod.fetch_users(client, max_pages=2)

    assert sleep_calls == [3.0]
    assert users == [{"id": 1}, {"id": 2}]


def test_generate_integration_rejects_broken_syntax(tmp_path: Path) -> None:
    bad_payload = json.dumps(
        {
            "app_name": "calendly",
            "files": {
                "client.py": "def broken(:\n    pass\n",
                "sync.py": SAMPLE_SYNC_PY,
                "README.md": "# Readme\n",
            },
        }
    )
    docs = FetchedDocs(source_url="https://example.com", content="docs")

    with pytest.raises(GenerationError, match="invalid Python syntax"):
        generate_integration(
            docs,
            app_name="calendly",
            goals=["auth", "list users", "usage data"],
            out_dir=tmp_path,
            llm_fn=lambda *a, **kw: bad_payload,
        )


def test_cli_end_to_end_and_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_docs = FetchedDocs(
        source_url="https://developer.calendly.com/api-docs/4b402d5ab3edd-calendly-developer",
        content="Calendly API docs",
        fetched_urls=["https://developer.calendly.com/api-docs/4b402d5ab3edd-calendly-developer"],
    )
    monkeypatch.setattr(cli, "fetch_docs", lambda url, goals, max_chars: fake_docs)

    called_llm = False

    def fake_generate(docs, *, app_name, goals, out_dir, model):
        nonlocal called_llm
        called_llm = True
        return generate_integration(
            docs,
            app_name=app_name,
            goals=goals,
            out_dir=out_dir,
            model=model,
            llm_fn=lambda *a, **kw: _valid_llm_payload(),
        )

    monkeypatch.setattr(cli, "generate_integration", fake_generate)

    from integration_builder.reviewer import ReviewReport

    monkeypatch.setattr(
        cli,
        "review_directory",
        lambda *a, **kw: ReviewReport(
            model="gpt-4o",
            approved=True,
            summary="No issues found.",
            findings=[],
        ),
    )

    dry_code = cli.main(
        [
            "--url",
            "https://developer.calendly.com/api-docs/4b402d5ab3edd-calendly-developer",
            "--goals",
            "auth",
            "list users",
            "usage data",
            "--dry-run",
        ]
    )
    assert dry_code == 0
    assert called_llm is False
    assert "calendly" in capsys.readouterr().out

    run_code = cli.main(
        [
            "--url",
            "https://developer.calendly.com/api-docs/4b402d5ab3edd-calendly-developer",
            "--goals",
            "auth",
            "list users",
            "usage data",
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert run_code == 0
    assert called_llm is True
    assert (tmp_path / "calendly" / "client.py").is_file()
    assert (tmp_path / "calendly" / "sync.py").is_file()
