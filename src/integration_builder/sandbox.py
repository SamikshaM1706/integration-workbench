"""Local mock Calendly server, sandbox runner, and production gate checks."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

_EMAIL_RE = re.compile(r"([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
_SANDBOX_STATE_FILENAME = ".sandbox_status.json"
DEFAULT_DRY_RUN_MIN_RECORDS = 50


def mask_email(email: str) -> str:
    """Mask an email address so local-part PII is never exposed in output."""
    match = _EMAIL_RE.fullmatch(email.strip())
    if not match:
        return "***"
    local, domain = match.group(1), match.group(2)
    prefix = local[0] if local else "*"
    return f"{prefix}***@{domain}"


def mask_emails_in_text(text: str) -> str:
    """Mask all email addresses occurring inside arbitrary text."""
    return _EMAIL_RE.sub(lambda m: mask_email(m.group(0)), text)


def _build_fake_users(count: int = 12) -> list[dict[str, Any]]:
    """Build deterministic fake Calendly organization memberships."""
    users: list[dict[str, Any]] = []
    for idx in range(1, count + 1):
        uid = f"USER{idx:03d}"
        users.append(
            {
                "uri": f"https://api.calendly.com/organization_memberships/MEM{idx:03d}",
                "role": "admin" if idx == 1 else "user",
                "organization": "https://api.calendly.com/organizations/ORG_SANDBOX",
                "user": {
                    "uri": f"https://api.calendly.com/users/{uid}",
                    "name": f"Sandbox User {idx}",
                    "email": f"user{idx:02d}@sandbox.example.com",
                },
            }
        )
    return users


def _build_fake_events(count: int = 50) -> list[dict[str, Any]]:
    """Build deterministic fake Calendly scheduled events."""
    events: list[dict[str, Any]] = []
    for idx in range(1, count + 1):
        events.append(
            {
                "uri": f"https://api.calendly.com/scheduled_events/EVT{idx:03d}",
                "name": f"Demo Consultation #{idx}",
                "status": "active",
                "start_time": "2026-12-17T10:00:00Z",
                "end_time": "2026-12-17T10:30:00Z",
                "invitee_email": f"invitee{idx:02d}@client.example.com",
            }
        )
    return events


@dataclass
class SandboxTelemetry:
    """Observed HTTP traffic handled by the mock Calendly server."""

    total_requests: int = 0
    forced_429_sent: bool = False
    retries: int = 0
    non_get_attempted: bool = False
    non_get_methods: list[str] = field(default_factory=list)


class MockCalendlyServer:
    """Ephemeral localhost Calendly v2 mock server with pagination and forced 429."""

    def __init__(
        self,
        *,
        user_count: int = 12,
        event_count: int = 50,
        users_page_size: int = 5,
        events_page_size: int = 10,
        retry_after_seconds: str = "0",
    ) -> None:
        self.users = _build_fake_users(user_count)
        self.events = _build_fake_events(event_count)
        self.users_page_size = max(1, users_page_size)
        self.events_page_size = max(1, events_page_size)
        self.retry_after_seconds = retry_after_seconds
        self.telemetry = SandboxTelemetry()
        self._lock = threading.Lock()
        self._awaiting_429_retry = False
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        if self._httpd is None:
            raise RuntimeError("MockCalendlyServer is not running.")
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def _send_json(self, status: int, payload: dict[str, Any], headers: dict[str, str] | None = None) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                if headers:
                    for key, val in headers.items():
                        self.send_header(key, val)
                self.end_headers()
                self.wfile.write(body)

            def _handle_non_get(self) -> None:
                with parent._lock:
                    parent.telemetry.total_requests += 1
                    parent.telemetry.non_get_attempted = True
                    parent.telemetry.non_get_methods.append(self.command)
                self._send_json(405, {"message": f"Method {self.command} not allowed in sandbox."})

            def do_POST(self) -> None:  # noqa: N802
                self._handle_non_get()

            def do_PUT(self) -> None:  # noqa: N802
                self._handle_non_get()

            def do_PATCH(self) -> None:  # noqa: N802
                self._handle_non_get()

            def do_DELETE(self) -> None:  # noqa: N802
                self._handle_non_get()

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                query = parse_qs(parsed.query)

                with parent._lock:
                    parent.telemetry.total_requests += 1

                    if parsed.path == "/users/me":
                        self._send_json(
                            200,
                            {
                                "resource": {
                                    "uri": "https://api.calendly.com/users/USER001",
                                    "email": "user01@sandbox.example.com",
                                    "current_organization": "https://api.calendly.com/organizations/ORG_SANDBOX",
                                }
                            },
                        )
                        return

                    if parsed.path == "/organization_memberships":
                        if not parent.telemetry.forced_429_sent:
                            parent.telemetry.forced_429_sent = True
                            parent._awaiting_429_retry = True
                            self._send_json(
                                429,
                                {"title": "Too Many Requests", "message": "Sandbox forced 429"},
                                headers={"Retry-After": parent.retry_after_seconds},
                            )
                            return
                        if parent._awaiting_429_retry:
                            parent._awaiting_429_retry = False
                            parent.telemetry.retries += 1

                        collection = parent.users
                        page_size = parent.users_page_size
                        prefix = "u"
                    elif parsed.path == "/scheduled_events":
                        collection = parent.events
                        page_size = parent.events_page_size
                        prefix = "e"
                    else:
                        self._send_json(404, {"message": f"Unknown endpoint: {parsed.path}"})
                        return

                # Paginate slice using offset encoded in page_token
                raw_token = (query.get("page_token") or [""])[0]
                offset = 0
                if raw_token.startswith(f"{prefix}_"):
                    try:
                        offset = max(0, int(raw_token.split("_", 1)[1]))
                    except ValueError:
                        offset = 0

                if "count" in query:
                    try:
                        page_size = max(1, min(100, int(query["count"][0])))
                    except ValueError:
                        pass

                page_items = collection[offset : offset + page_size]
                next_offset = offset + page_size
                next_token = f"{prefix}_{next_offset}" if next_offset < len(collection) else None
                next_page = (
                    f"{parent.base_url}{parsed.path}?page_token={next_token}"
                    if next_token
                    else None
                )
                self._send_json(
                    200,
                    {
                        "collection": page_items,
                        "pagination": {
                            "count": len(page_items),
                            "next_page": next_page,
                            "next_page_token": next_token,
                        },
                    },
                )

        return Handler

    def __enter__(self) -> "MockCalendlyServer":
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


@dataclass(frozen=True)
class SandboxReport:
    """Summary of running a generated integration against the mock sandbox."""

    app_dir: str
    users_found: int
    events_counted: int
    retries: int
    non_get_attempted: bool
    dry_run_records: int
    passed: bool
    sample_user_emails: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ProductionGateError(RuntimeError):
    """Raised when production execution preconditions are not satisfied."""


def _load_integration_modules(root: Path, prefix: str) -> tuple[Any, Any]:
    """Load client.py and sync.py under a synthetic package so relative imports work."""
    import types

    suffix = re.sub(r"[^a-zA-Z0-9_]+", "_", str(root.resolve()))[-32:]
    pkg_name = f"_{prefix}_{suffix}"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(root)]  # type: ignore[attr-defined]
    sys.modules[pkg_name] = pkg

    client_mod = _load_module(f"{pkg_name}.client", root / "client.py")
    sync_mod = _load_module(f"{pkg_name}.sync", root / "sync.py")
    return client_mod, sync_mod


def _load_module(module_name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from '{path}'.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _detect_auth_env_var(client_source: str, fallback: str = "CALENDLY_API_TOKEN") -> str:
    """Extract the environment variable name read by client.py."""
    match = re.search(
        r"""os\.(?:getenv|environ\.get)\(\s*["']([A-Z0-9_]+)["']""",
        client_source,
    )
    if match:
        return match.group(1)
    bracket_match = re.search(r"""os\.environ\[\s*["']([A-Z0-9_]+)["']\s*\]""", client_source)
    if bracket_match:
        return bracket_match.group(1)
    return fallback


def _find_client_class(client_mod: Any) -> type[Any]:
    """Locate the generated client class exposing a `request` method."""
    for attr in vars(client_mod).values():
        if isinstance(attr, type) and attr.__module__ == client_mod.__name__:
            if callable(getattr(attr, "request", None)):
                return attr
    raise RuntimeError("No client class with a 'request' method found in client.py.")


def _extract_masked_emails(users: list[dict[str, Any]]) -> list[str]:
    """Extract and mask user email addresses from fetched records."""
    masked: list[str] = []
    for item in users:
        if not isinstance(item, dict):
            continue
        user_obj = item.get("user") if isinstance(item.get("user"), dict) else item
        raw_email = user_obj.get("email") if isinstance(user_obj, dict) else None
        if isinstance(raw_email, str) and "@" in raw_email:
            masked.append(mask_email(raw_email))
    return masked


def format_sandbox_report(report: SandboxReport) -> str:
    """Format a human-readable sandbox report with all emails masked."""
    lines = [
        f"Sandbox Report ({report.app_dir}):",
        f"  Users found:       {report.users_found}",
        f"  Events counted:    {report.events_counted}",
        f"  Retries:           {report.retries}",
        f"  Non-GET attempted: {report.non_get_attempted}",
        f"  Dry-run records:   {report.dry_run_records}",
        f"  Status:            {'PASS' if report.passed else 'FAIL'}",
    ]
    if report.sample_user_emails:
        lines.append(f"  Masked emails:     {', '.join(report.sample_user_emails[:5])}")
    for err in report.errors:
        lines.append(f"  Error:             {err}")
    return mask_emails_in_text("\n".join(lines))


def write_sandbox_status(app_dir: Path | str, report: SandboxReport) -> Path:
    """Persist sandbox verification status inside the integration directory."""
    target = Path(app_dir) / _SANDBOX_STATE_FILENAME
    payload = {
        "passed": report.passed,
        "users_found": report.users_found,
        "events_counted": report.events_counted,
        "retries": report.retries,
        "non_get_attempted": report.non_get_attempted,
        "dry_run_records": report.dry_run_records,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target


def read_sandbox_status(app_dir: Path | str) -> dict[str, Any] | None:
    """Read persisted sandbox status if present."""
    target = Path(app_dir) / _SANDBOX_STATE_FILENAME
    if not target.is_file():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def run_sandbox(
    app_dir: Path | str,
    *,
    expected_users: int = 12,
    event_count: int = 50,
    max_pages: int = 50,
) -> SandboxReport:
    """Run a generated integration against the mock Calendly server and return a report."""
    root = Path(app_dir)
    client_path = root / "client.py"
    sync_path = root / "sync.py"
    if not client_path.is_file() or not sync_path.is_file():
        raise FileNotFoundError(
            f"Generated integration must contain client.py and sync.py in '{root}'."
        )

    client_source = client_path.read_text(encoding="utf-8")
    auth_env_var = _detect_auth_env_var(client_source)
    previous_token = os.environ.get(auth_env_var)

    client_mod, sync_mod = _load_integration_modules(root, "sandbox")
    client_cls = _find_client_class(client_mod)

    users: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    errors: list[str] = []

    os.environ[auth_env_var] = "sandbox-mock-token"
    try:
        with MockCalendlyServer(user_count=expected_users, event_count=event_count) as server:
            try:
                client = client_cls(base_url=server.base_url)
                try:
                    users = sync_mod.fetch_users(client, max_pages=max_pages)
                    events = sync_mod.fetch_usage(client, max_pages=max_pages)
                finally:
                    if callable(getattr(client, "close", None)):
                        client.close()
            except Exception as exc:  # noqa: BLE001
                errors.append(mask_emails_in_text(str(exc)))

            telemetry = server.telemetry
    finally:
        if previous_token is None:
            os.environ.pop(auth_env_var, None)
        else:
            os.environ[auth_env_var] = previous_token

    users_found = len(users)
    events_counted = len(events)
    dry_run_records = users_found + events_counted
    passed = (
        not errors
        and users_found == expected_users
        and events_counted >= event_count
        and telemetry.retries >= 1
        and not telemetry.non_get_attempted
    )
    if users_found != expected_users:
        errors.append(f"Expected {expected_users} users, got {users_found}.")
    if events_counted < event_count:
        errors.append(f"Expected at least {event_count} events, got {events_counted}.")
    if telemetry.retries < 1:
        errors.append("Expected at least 1 retry after forced 429 response.")
    if telemetry.non_get_attempted:
        errors.append(f"Non-GET request attempted: {telemetry.non_get_methods}")

    report = SandboxReport(
        app_dir=str(root),
        users_found=users_found,
        events_counted=events_counted,
        retries=telemetry.retries,
        non_get_attempted=telemetry.non_get_attempted,
        dry_run_records=dry_run_records,
        passed=passed,
        sample_user_emails=_extract_masked_emails(users),
        errors=errors,
    )
    write_sandbox_status(root, report)
    return report


def verify_production_gate(
    app_dir: Path | str,
    *,
    approved_by: str | None,
    min_dry_run_records: int = DEFAULT_DRY_RUN_MIN_RECORDS,
) -> dict[str, Any]:
    """Enforce the production gate: sandbox passed, --approved-by present, 50-record dry run completed."""
    reasons: list[str] = []
    status = read_sandbox_status(app_dir)

    if status is None:
        reasons.append("sandbox has not been run for this integration")
    else:
        if not status.get("passed"):
            reasons.append("sandbox run did not pass")
        recorded = int(status.get("dry_run_records") or 0)
        if recorded < min_dry_run_records:
            reasons.append(
                f"dry run completed {recorded} records, requires at least {min_dry_run_records}"
            )

    if not approved_by or not approved_by.strip():
        reasons.append("--approved-by must be provided")

    if reasons:
        raise ProductionGateError(
            "Production gate blocked: " + "; ".join(reasons) + "."
        )

    assert status is not None
    return {
        "app_dir": str(app_dir),
        "approved_by": approved_by.strip(),
        "dry_run_records": int(status["dry_run_records"]),
        "sandbox_completed_at": status.get("completed_at"),
    }


def run_production(
    app_dir: Path | str,
    *,
    approved_by: str | None,
    min_dry_run_records: int = DEFAULT_DRY_RUN_MIN_RECORDS,
    max_pages: int = 50,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Run the generated integration in production after enforcing the production gate."""
    gate = verify_production_gate(
        app_dir,
        approved_by=approved_by,
        min_dry_run_records=min_dry_run_records,
    )
    root = Path(app_dir)
    client_path = root / "client.py"
    sync_path = root / "sync.py"
    if not client_path.is_file() or not sync_path.is_file():
        raise FileNotFoundError(
            f"Generated integration must contain client.py and sync.py in '{root}'."
        )

    client_mod, sync_mod = _load_integration_modules(root, "prod")
    client_cls = _find_client_class(client_mod)

    client = client_cls(base_url=base_url) if base_url else client_cls()
    try:
        users = sync_mod.fetch_users(client, max_pages=max_pages)
        events = sync_mod.fetch_usage(client, max_pages=max_pages)
    finally:
        if callable(getattr(client, "close", None)):
            client.close()

    return {
        **gate,
        "users_found": len(users),
        "events_counted": len(events),
        "sample_user_emails": _extract_masked_emails(users),
    }
