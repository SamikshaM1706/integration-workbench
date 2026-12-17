"""Generated calendly read-only HTTP client."""

from __future__ import annotations

import json
import logging
import os
import random
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import requests

_EMAIL_RE = re.compile(r"([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")


def mask_email(value: str) -> str:
    """Mask email address local part for safe logging."""
    match = _EMAIL_RE.fullmatch(value.strip())
    if not match:
        return "***"
    local, domain = match.group(1), match.group(2)
    return f"{local[:1]}***@{domain}"


def mask_pii(text: str) -> str:
    """Redact any raw email addresses inside log strings."""
    return _EMAIL_RE.sub(lambda m: mask_email(m.group(0)), text)


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": mask_pii(record.getMessage()),
        }
        extra_fields = getattr(record, "structured_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        return mask_pii(json.dumps(payload, default=str))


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


class IntegrationClient:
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

    def __enter__(self) -> "IntegrationClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        self.session.close()

    def request(self, method: str, path_or_url: str, **kwargs: Any) -> dict[str, Any]:
        if method.strip().upper() != "GET":
            raise ValueError("Only read-only GET requests are permitted.")
        url = (
            path_or_url
            if path_or_url.startswith(("http://", "https://"))
            else f"{self.base_url}/{path_or_url.lstrip('/')}"
        )
        kwargs.setdefault("timeout", self.timeout)

        for attempt in range(self.max_retries + 1):
            started = time.monotonic()
            try:
                resp = self.session.request("GET", url, **kwargs)
            except requests.RequestException as exc:
                if attempt >= self.max_retries:
                    raise
                delay = self.backoff_base * (2**attempt) + random.uniform(0.0, 0.2)
                self.logger.warning(
                    "http_request_error",
                    extra={
                        "structured_fields": {
                            "method": "GET",
                            "url": url,
                            "attempt": attempt + 1,
                            "wait_seconds": round(delay, 3),
                            "error": mask_pii(str(exc)),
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
                            "method": "GET",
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
                        "method": "GET",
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
