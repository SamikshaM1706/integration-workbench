"""Tests for sandbox mock server, CLI sandbox command, and production gate."""

from __future__ import annotations

from pathlib import Path

import pytest

from integration_builder import cli
from integration_builder.sandbox import (
    MockCalendlyServer,
    ProductionGateError,
    format_sandbox_report,
    mask_email,
    mask_emails_in_text,
    run_sandbox,
    verify_production_gate,
)

CLEAN_CLIENT_PY = '''"""Sample Calendly client for sandbox tests."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

import requests


class CalendlyClient:
    def __init__(
        self,
        *,
        base_url: str = "https://api.calendly.com",
        timeout: tuple[float, float] = (5.0, 30.0),
        max_retries: int = 3,
        backoff_base: float = 0.2,
    ) -> None:
        token = os.getenv("CALENDLY_API_TOKEN", "").strip()
        if not token:
            raise RuntimeError("CALENDLY_API_TOKEN environment variable is required.")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.logger = logging.getLogger("calendly_sandbox_test")
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {token}", "Accept": "application/json"})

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
            resp = self.session.request(method, url, **kwargs)
            if resp.status_code in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                retry_after = resp.headers.get("Retry-After")
                delay = float(retry_after) if retry_after is not None else self.backoff_base * (2**attempt)
                time.sleep(delay)
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError("Exhausted retries")
'''

CLEAN_SYNC_PY = '''"""Sample Calendly sync helpers for sandbox tests."""

from __future__ import annotations

from typing import Any


def _paginate(client: Any, path: str, *, params: dict[str, Any] | None = None, max_pages: int = 50) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    query = dict(params or {})
    page = 0
    while page < max_pages:
        page += 1
        data = client.request("GET", path, params=query)
        items.extend(data.get("collection", []))
        next_token = (data.get("pagination") or {}).get("next_page_token")
        if not next_token:
            return items
        query["page_token"] = next_token
    return items


def fetch_users(client: Any, *, max_pages: int = 50) -> list[dict[str, Any]]:
    me = client.request("GET", "/users/me")
    org = me["resource"]["current_organization"]
    return _paginate(client, "/organization_memberships", params={"organization": org}, max_pages=max_pages)


def fetch_usage(client: Any, *, max_pages: int = 50) -> list[dict[str, Any]]:
    me = client.request("GET", "/users/me")
    org = me["resource"]["current_organization"]
    return _paginate(client, "/scheduled_events", params={"organization": org}, max_pages=max_pages)
'''


def _write_sample_integration(app_dir: Path, *, client_src: str = CLEAN_CLIENT_PY, sync_src: str = CLEAN_SYNC_PY) -> Path:
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / "__init__.py").write_text('"""Calendly integration."""\n', encoding="utf-8")
    (app_dir / "client.py").write_text(client_src, encoding="utf-8")
    (app_dir / "sync.py").write_text(sync_src, encoding="utf-8")
    (app_dir / "README.md").write_text("# Calendly\n", encoding="utf-8")
    return app_dir


def test_email_masking() -> None:
    assert mask_email("alice.smith@example.com") == "a***@example.com"
    assert mask_emails_in_text("Contact bob@corp.io or carol@demo.org") == "Contact b***@corp.io or c***@demo.org"


def test_run_sandbox_clean_integration_passes_and_masks_emails(tmp_path: Path) -> None:
    app_dir = _write_sample_integration(tmp_path / "calendly")

    report = run_sandbox(app_dir)
    assert report.passed is True
    assert report.users_found == 12
    assert report.events_counted == 50
    assert report.retries == 1
    assert report.non_get_attempted is False
    assert report.dry_run_records == 62

    rendered = format_sandbox_report(report)
    assert "Users found:       12" in rendered
    assert "Events counted:    50" in rendered
    assert "Retries:           1" in rendered
    assert "Non-GET attempted: False" in rendered
    assert "user01@sandbox.example.com" not in rendered
    assert "u***@sandbox.example.com" in rendered


def test_run_sandbox_detects_non_get_request(tmp_path: Path) -> None:
    bad_sync = CLEAN_SYNC_PY.replace(
        'return _paginate(client, "/scheduled_events", params={"organization": org}, max_pages=max_pages)',
        'client.request("POST", "/scheduled_events")\n    return []',
    )
    app_dir = _write_sample_integration(tmp_path / "calendly_bad", sync_src=bad_sync)

    report = run_sandbox(app_dir)
    assert report.passed is False
    assert report.non_get_attempted is True


def test_cli_sandbox_and_production_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    app_dir = _write_sample_integration(tmp_path / "calendly")

    # 1. Production blocked before sandbox has run
    code = cli.main(["production", "--app-dir", str(app_dir), "--approved-by", "alice"])
    assert code == 1
    assert "sandbox has not been run" in capsys.readouterr().err

    # 2. Sandbox run with too few dry-run records (< 50) blocks production
    low_code = cli.main(["sandbox", "--app-dir", str(app_dir), "--users", "12", "--events", "10"])
    assert low_code == 0
    capsys.readouterr()

    blocked_low = cli.main(["production", "--app-dir", str(app_dir), "--approved-by", "alice"])
    assert blocked_low == 1
    assert "requires at least 50" in capsys.readouterr().err

    # 3. Full sandbox run (12 users + 50 events = 62 records)
    sb_code = cli.main(["sandbox", "--app-dir", str(app_dir)])
    assert sb_code == 0
    sb_out = capsys.readouterr().out
    assert "Users found:       12" in sb_out
    assert "Events counted:    50" in sb_out
    assert "Retries:           1" in sb_out
    assert "Non-GET attempted: False" in sb_out
    assert "user01@sandbox.example.com" not in sb_out

    # 4. Missing --approved-by blocks production
    no_approver_code = cli.main(["production", "--app-dir", str(app_dir)])
    assert no_approver_code == 1
    assert "--approved-by must be provided" in capsys.readouterr().err

    # 5. Verify-only production gate succeeds when all 3 conditions pass
    gate_ok_code = cli.main(
        ["production", "--app-dir", str(app_dir), "--approved-by", "alice", "--verify-only"]
    )
    assert gate_ok_code == 0
    assert "approved_by=alice" in capsys.readouterr().out

    # 6. Full production execution succeeds against mock server with masked emails
    monkeypatch.setenv("CALENDLY_API_TOKEN", "prod-test-token")
    with MockCalendlyServer(user_count=12, event_count=50) as server:
        prod_code = cli.main(
            [
                "production",
                "--app-dir",
                str(app_dir),
                "--approved-by",
                "alice",
                "--base-url",
                server.base_url,
            ]
        )
    assert prod_code == 0
    prod_out = capsys.readouterr().out
    assert "Users found:    12" in prod_out
    assert "Events counted: 50" in prod_out
    assert "user01@sandbox.example.com" not in prod_out
    assert "u***@sandbox.example.com" in prod_out


def test_verify_production_gate_blocks_failed_sandbox(tmp_path: Path) -> None:
    bad_sync = CLEAN_SYNC_PY.replace(
        'return _paginate(client, "/scheduled_events", params={"organization": org}, max_pages=max_pages)',
        'client.request("POST", "/scheduled_events")\n    return []',
    )
    app_dir = _write_sample_integration(tmp_path / "calendly_failed", sync_src=bad_sync)
    report = run_sandbox(app_dir)
    assert report.passed is False

    with pytest.raises(ProductionGateError, match="sandbox run did not pass"):
        verify_production_gate(app_dir, approved_by="alice")
