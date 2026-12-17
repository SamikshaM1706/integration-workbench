"""4-step Streamlit UI for integration-builder with persistent Guardrails panel."""

from __future__ import annotations

import io
import json
import logging
import os
from pathlib import Path
from typing import Any, MutableMapping

import streamlit as st

from integration_builder.fetcher import DocFetchError, FetchedDocs, fetch_docs, infer_app_name
from integration_builder.generator import GenerationError, generate_integration
from integration_builder.llm import LLMError
from integration_builder.reviewer import ReviewError, ReviewReport, review_directory
from integration_builder.sandbox import (
    ProductionGateError,
    SandboxReport,
    format_sandbox_report,
    mask_emails_in_text,
    run_production,
    run_sandbox,
    verify_production_gate,
)
from integration_builder.scanner import ScanError, ScanReport, scan_directory

DEFAULT_DOCS_URL = "https://developer.calendly.com/api-docs/4b402d5ab3edd-calendly-developer"
STEPS: tuple[str, ...] = ("Source", "Generate", "Sandbox", "Production")

GUARDRAIL_LABELS: dict[str, str] = {
    "read_only_calls": "Read-only calls",
    "no_secrets_in_code": "No secrets in code",
    "allowed_hosts_only": "Allowed hosts only",
    "safe_retries": "Safe retries",
    "sandbox_passed": "Sandbox passed",
    "human_approval": "Human approval",
}


def has_llm_api_key() -> bool:
    """Return True if any supported LLM API key environment variable is configured."""
    return any(
        bool(os.getenv(var, "").strip())
        for var in ("LLM_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY")
    )


def default_guardrails() -> dict[str, str]:
    """Return initial pending state for all six guardrails."""
    return {key: "pending" for key in GUARDRAIL_LABELS}


def init_session_state(state: MutableMapping[str, Any]) -> None:
    """Initialize required st.session_state keys if not already present."""
    state.setdefault("active_step", "Source")
    state.setdefault("unlocked_steps", ["Source"])
    state.setdefault("guardrails", default_guardrails())
    state.setdefault("docs_url", DEFAULT_DOCS_URL)
    state.setdefault("auth_method", "Bearer Token")
    state.setdefault("goal_users", True)
    state.setdefault("goal_usage", True)
    state.setdefault("docs", None)
    state.setdefault("generation_result", None)
    state.setdefault("generated_files", {})
    state.setdefault("scan_report", None)
    state.setdefault("review_report", None)
    state.setdefault("sandbox_report", None)
    state.setdefault("sandbox_log", "")
    state.setdefault("production_dry_run_report", None)
    state.setdefault("production_result", None)
    state.setdefault("used_mock_llm", False)
    state.setdefault("second_admin_approved", False)
    state.setdefault("approver_name", "second-admin")


def unlock_step(state: MutableMapping[str, Any], step: str) -> None:
    """Unlock a step while preserving sequential step order."""
    unlocked = list(state.get("unlocked_steps", ["Source"]))
    if step not in unlocked:
        unlocked.append(step)
    state["unlocked_steps"] = [s for s in STEPS if s in unlocked]


def guardrails_from_scan(
    scan_report: ScanReport, current: dict[str, str] | None = None
) -> dict[str, str]:
    """Map static scanner rule outcomes onto the persistent guardrails dictionary."""
    updated = dict(current or default_guardrails())
    by_rule = scan_report.to_dict()

    if "only_get_requests" in by_rule:
        updated["read_only_calls"] = "pass" if by_rule["only_get_requests"] else "fail"
    if "no_hardcoded_secrets" in by_rule:
        updated["no_secrets_in_code"] = "pass" if by_rule["no_hardcoded_secrets"] else "fail"
    if "only_vendor_api_host" in by_rule:
        updated["allowed_hosts_only"] = "pass" if by_rule["only_vendor_api_host"] else "fail"

    if "backoff_present" in by_rule and "max_pages_present" in by_rule:
        safe = by_rule["backoff_present"] and by_rule["max_pages_present"]
        updated["safe_retries"] = "pass" if safe else "fail"
    elif "valid_python_syntax" in by_rule and not by_rule["valid_python_syntax"]:
        for key in ("read_only_calls", "no_secrets_in_code", "allowed_hosts_only", "safe_retries"):
            updated[key] = "fail"

    return updated


def all_guardrails_passed(guardrails: dict[str, str]) -> bool:
    """Return True only when every tracked guardrail is in 'pass' state."""
    return all(guardrails.get(key) == "pass" for key in GUARDRAIL_LABELS)


def mock_generator_llm(system_prompt: str, user_prompt: str, *, model: str | None = None) -> str:
    """Deterministic mock LLM output used when no LLM API key is configured."""
    _ = (system_prompt, model)
    url_match = None
    for line in user_prompt.splitlines():
        if line.startswith("Primary documentation URL:"):
            url_match = line.split(":", 1)[1].strip()
            break
    app_name = infer_app_name(url_match or DEFAULT_DOCS_URL)
    env_var = f"{app_name.upper()}_API_TOKEN"
    base_url = "https://api.calendly.com" if app_name == "calendly" else f"https://api.{app_name}.com"

    client_py = f'''"""Generated {app_name} read-only HTTP client."""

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

_EMAIL_RE = re.compile(r"([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\\.[A-Za-z]{{2,}})")


def mask_email(value: str) -> str:
    """Mask email address local part for safe logging."""
    match = _EMAIL_RE.fullmatch(value.strip())
    if not match:
        return "***"
    local, domain = match.group(1), match.group(2)
    return f"{{local[:1]}}***@{{domain}}"


def mask_pii(text: str) -> str:
    """Redact any raw email addresses inside log strings."""
    return _EMAIL_RE.sub(lambda m: mask_email(m.group(0)), text)


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {{
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": mask_pii(record.getMessage()),
        }}
        extra_fields = getattr(record, "structured_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        return mask_pii(json.dumps(payload, default=str))


def get_logger(name: str = "{app_name}_integration") -> logging.Logger:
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
        base_url: str = "{base_url}",
        timeout: tuple[float, float] = (5.0, 30.0),
        max_retries: int = 4,
        backoff_base: float = 0.5,
    ) -> None:
        token = os.getenv("{env_var}", "").strip()
        if not token:
            raise RuntimeError("{env_var} environment variable is required.")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.logger = get_logger()
        self.session = requests.Session()
        self.session.headers.update(
            {{
                "Authorization": f"Bearer {{token}}",
                "Accept": "application/json",
            }}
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
            else f"{{self.base_url}}/{{path_or_url.lstrip('/')}}"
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
                    extra={{
                        "structured_fields": {{
                            "method": "GET",
                            "url": url,
                            "attempt": attempt + 1,
                            "wait_seconds": round(delay, 3),
                            "error": mask_pii(str(exc)),
                        }}
                    }},
                )
                time.sleep(delay)
                continue

            elapsed_ms = round((time.monotonic() - started) * 1000, 2)
            if resp.status_code in {{429, 500, 502, 503, 504}} and attempt < self.max_retries:
                retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                delay = (
                    retry_after
                    if retry_after is not None
                    else self.backoff_base * (2**attempt) + random.uniform(0.0, 0.2)
                )
                self.logger.warning(
                    "http_retry",
                    extra={{
                        "structured_fields": {{
                            "method": "GET",
                            "url": url,
                            "status_code": resp.status_code,
                            "attempt": attempt + 1,
                            "wait_seconds": round(delay, 3),
                            "duration_ms": elapsed_ms,
                        }}
                    }},
                )
                time.sleep(delay)
                continue

            self.logger.info(
                "http_response",
                extra={{
                    "structured_fields": {{
                        "method": "GET",
                        "url": url,
                        "status_code": resp.status_code,
                        "attempt": attempt + 1,
                        "duration_ms": elapsed_ms,
                    }}
                }},
            )
            resp.raise_for_status()
            return resp.json()

        raise RuntimeError("Exhausted retries")
'''

    sync_py = '''"""Generated read-only sync helpers with pagination cap."""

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


def fetch_users(
    client: Any, *, organization_uri: str | None = None, max_pages: int = 50
) -> list[dict[str, Any]]:
    org = organization_uri
    if not org:
        me = client.request("GET", "/users/me")
        org = me["resource"]["current_organization"]
    return _paginate(
        client,
        "/organization_memberships",
        params={"organization": org},
        max_pages=max_pages,
    )


def fetch_usage(
    client: Any, *, organization_uri: str | None = None, max_pages: int = 50
) -> list[dict[str, Any]]:
    org = organization_uri
    if not org:
        me = client.request("GET", "/users/me")
        org = me["resource"]["current_organization"]
    return _paginate(
        client,
        "/scheduled_events",
        params={"organization": org},
        max_pages=max_pages,
    )
'''

    readme = (
        f"# {app_name.capitalize()} Integration\n\n"
        f"Set `{env_var}` in your environment before running.\n"
    )
    return json.dumps(
        {
            "app_name": app_name,
            "auth_env_var": env_var,
            "base_url": base_url,
            "files": {
                "__init__.py": f'"""Generated {app_name} integration."""\n',
                "client.py": client_py,
                "sync.py": sync_py,
                "requirements.txt": "requests>=2.31.0\n",
                "README.md": readme,
            },
        }
    )


def mock_reviewer_llm(system_prompt: str, user_prompt: str, *, model: str | None = None) -> str:
    """Deterministic mock reviewer LLM response when no API key is configured."""
    _ = (system_prompt, user_prompt, model)
    return json.dumps(
        {
            "approved": True,
            "summary": "Mock review completed: endpoints, pagination, auth header, and safety checks look consistent.",
            "findings": [],
        }
    )


def _execute_generation_pipeline(
    url: str,
    auth_method: str,
    include_users: bool,
    include_usage: bool,
    *,
    out_dir: Path | str = Path("out"),
) -> tuple[
    FetchedDocs,
    Any,
    dict[str, str],
    ScanReport,
    ReviewReport,
    bool,
]:
    """Run fetch_docs -> generate_integration -> scan_directory -> review_directory."""
    goals = [f"auth ({auth_method})"]
    if include_users:
        goals.append("list users")
    if include_usage:
        goals.append("usage data")

    app_name = infer_app_name(url)
    docs = fetch_docs(url, goals)

    use_mock = not has_llm_api_key()
    gen_llm = mock_generator_llm if use_mock else None
    rev_llm = mock_reviewer_llm if use_mock else None

    result = generate_integration(
        docs,
        app_name=app_name,
        goals=goals,
        out_dir=out_dir,
        llm_fn=gen_llm,
    )
    files = {
        path.name: path.read_text(encoding="utf-8")
        for path in result.written_files
        if path.is_file()
    }
    scan_report = scan_directory(
        result.output_dir,
        base_url=result.base_url or None,
        docs_url=url,
    )
    review_report = review_directory(
        result.output_dir,
        docs,
        goals=goals,
        llm_fn=rev_llm,
    )
    return docs, result, files, scan_report, review_report, use_mock


def _run_sandbox_with_logs(app_dir: Path | str) -> tuple[SandboxReport, str]:
    """Run sandbox and capture all logger output with emails masked."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setLevel(logging.INFO)
    root_logger = logging.getLogger()
    previous_level = root_logger.level
    root_logger.addHandler(handler)

    try:
        report = run_sandbox(app_dir)
    finally:
        root_logger.removeHandler(handler)
        root_logger.setLevel(previous_level)

    raw_logs = stream.getvalue().strip()
    summary_text = format_sandbox_report(report)
    combined = f"{raw_logs}\n\n{summary_text}".strip() if raw_logs else summary_text
    return report, mask_emails_in_text(combined)


def _render_guardrails_panel(guardrails: dict[str, str]) -> None:
    """Render the persistent right-hand Guardrails panel."""
    st.markdown("### Guardrails")
    st.caption("Live policy checks required before production promotion.")

    badge_styles = {
        "pending": ("#475569", "#F1F5F9", "PENDING"),
        "pass": ("#166534", "#DCFCE7", "PASS"),
        "fail": ("#991B1B", "#FEE2E2", "FAIL"),
    }

    for key, label in GUARDRAIL_LABELS.items():
        status = guardrails.get(key, "pending")
        fg, bg, text = badge_styles.get(status, badge_styles["pending"])
        st.markdown(
            (
                '<div style="display:flex;justify-content:space-between;align-items:center;'
                'padding:10px 12px;margin-bottom:8px;border:1px solid #E2E8F0;border-radius:8px;">'
                f'<span style="font-weight:500;font-size:0.92rem;">{label}</span>'
                f'<span style="background:{bg};color:{fg};padding:2px 10px;border-radius:999px;'
                f'font-size:0.75rem;font-weight:700;">{text}</span>'
                "</div>"
            ),
            unsafe_allow_html=True,
        )


def _render_step_nav() -> None:
    """Render sequential 4-step navigation bar at the top."""
    active = st.session_state["active_step"]
    unlocked = st.session_state["unlocked_steps"]
    cols = st.columns(len(STEPS))
    for idx, step in enumerate(STEPS, start=1):
        is_unlocked = step in unlocked
        is_active = step == active
        label = f"{idx}. {step}"
        if cols[idx - 1].button(
            label,
            key=f"nav_{step}",
            use_container_width=True,
            disabled=not is_unlocked,
            type="primary" if is_active else "secondary",
        ):
            st.session_state["active_step"] = step
            st.rerun()


def _render_source_step() -> None:
    st.subheader("Step 1: Source")
    url = st.text_input("API Documentation URL", key="docs_url")
    auth_method = st.selectbox(
        "Auth Method",
        options=["Bearer Token", "API Key Header", "OAuth 2.0"],
        key="auth_method",
    )
    col1, col2 = st.columns(2)
    include_users = col1.checkbox("Users (`fetch_users`)", key="goal_users")
    include_usage = col2.checkbox("Usage data (`fetch_usage`)", key="goal_usage")

    if not has_llm_api_key():
        st.info("No LLM API key detected in env; generation & review will use the built-in mock LLM.")

    if st.button("Generate integration", type="primary"):
        if not url.strip():
            st.error("Please enter an API documentation URL.")
            return
        if not include_users and not include_usage:
            st.error("Select at least one goal (Users or Usage data).")
            return

        with st.spinner("Fetching docs, generating code, scanning, and reviewing..."):
            try:
                docs, result, files, scan_report, review_report, used_mock = _execute_generation_pipeline(
                    url.strip(),
                    auth_method,
                    include_users,
                    include_usage,
                )
            except ScanError as exc:
                st.session_state["scan_report"] = exc.report
                st.session_state["guardrails"] = guardrails_from_scan(
                    exc.report, st.session_state["guardrails"]
                )
                st.error(f"Static scanner blocked generation: {exc}")
                return
            except (DocFetchError, GenerationError, LLMError, ReviewError, FileNotFoundError) as exc:
                st.error(f"Generation failed: {exc}")
                return

        st.session_state["docs"] = docs
        st.session_state["generation_result"] = result
        st.session_state["generated_files"] = files
        st.session_state["scan_report"] = scan_report
        st.session_state["review_report"] = review_report
        st.session_state["used_mock_llm"] = used_mock
        st.session_state["sandbox_report"] = None
        st.session_state["sandbox_log"] = ""
        st.session_state["production_dry_run_report"] = None
        st.session_state["production_result"] = None

        guardrails = guardrails_from_scan(scan_report, default_guardrails())
        st.session_state["guardrails"] = guardrails
        unlock_step(st.session_state, "Generate")
        st.session_state["active_step"] = "Generate"
        st.rerun()


def _render_generate_step() -> None:
    st.subheader("Step 2: Generate")
    files: dict[str, str] = st.session_state.get("generated_files") or {}
    scan_report: ScanReport | None = st.session_state.get("scan_report")
    review_report: ReviewReport | None = st.session_state.get("review_report")

    if st.session_state.get("used_mock_llm"):
        st.caption("Generated using mock LLM (no API key set).")

    tab_client, tab_sync, tab_scan, tab_review = st.tabs(
        ["client.py", "sync.py", "Scanner", "Reviewer"]
    )
    with tab_client:
        st.code(files.get("client.py", "# Not generated"), language="python")
    with tab_sync:
        st.code(files.get("sync.py", "# Not generated"), language="python")
    with tab_scan:
        if scan_report is None:
            st.info("Run generation to view scanner results.")
        else:
            for item in scan_report.results:
                icon = "PASS" if item.passed else "FAIL"
                st.write(f"**[{icon}] `{item.rule}`** — {item.details}")
    with tab_review:
        if review_report is None:
            st.info("Run generation to view reviewer findings.")
        else:
            st.write(f"Reviewer model: `{review_report.model}` | Approved: `{review_report.approved}`")
            st.json(review_report.to_dict())

    can_continue = bool(scan_report and scan_report.passed)
    if st.button("Continue to Sandbox", type="primary", disabled=not can_continue):
        unlock_step(st.session_state, "Sandbox")
        st.session_state["active_step"] = "Sandbox"
        st.rerun()


def _render_sandbox_step() -> None:
    st.subheader("Step 3: Sandbox")
    result = st.session_state.get("generation_result")
    if result is None:
        st.warning("Generate an integration first.")
        return

    if st.button("Run sandbox", type="primary"):
        with st.spinner("Running generated integration against mock Calendly server..."):
            try:
                report, masked_log = _run_sandbox_with_logs(result.output_dir)
            except Exception as exc:  # noqa: BLE001
                st.error(mask_emails_in_text(f"Sandbox execution error: {exc}"))
                return

        st.session_state["sandbox_report"] = report
        st.session_state["sandbox_log"] = masked_log
        st.session_state["guardrails"]["sandbox_passed"] = "pass" if report.passed else "fail"
        if report.passed:
            unlock_step(st.session_state, "Production")

    report: SandboxReport | None = st.session_state.get("sandbox_report")
    if report is not None:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Users found", report.users_found)
        m2.metric("Events counted", report.events_counted)
        m3.metric("Retries", report.retries)
        m4.metric("Write calls attempted", "Yes" if report.non_get_attempted else "No (0)")

        if report.sample_user_emails:
            st.caption(f"Sample masked emails: {', '.join(report.sample_user_emails[:5])}")

        st.text_area(
            "Sandbox Log (emails masked)",
            value=st.session_state.get("sandbox_log", ""),
            height=220,
            disabled=True,
        )

        if report.passed and st.button("Continue to Production", type="primary"):
            unlock_step(st.session_state, "Production")
            st.session_state["active_step"] = "Production"
            st.rerun()


def _render_production_step() -> None:
    st.subheader("Step 4: Production")
    result = st.session_state.get("generation_result")
    if result is None:
        st.warning("Generate and validate an integration first.")
        return

    approved_checked = st.checkbox(
        "Second-admin approval confirmed",
        key="second_admin_approved",
    )
    approver = st.text_input("Approver handle / name", key="approver_name")
    st.session_state["guardrails"]["human_approval"] = (
        "pass" if (approved_checked and approver.strip()) else "pending"
    )

    ready = all_guardrails_passed(st.session_state["guardrails"])
    if st.button("Promote to production", type="primary", disabled=not ready):
        st.session_state["production_dry_run_report"] = None
        with st.spinner("Running 50-record dry run before production promotion..."):
            try:
                dry_report = run_sandbox(result.output_dir, expected_users=12, event_count=50)
                st.session_state["production_dry_run_report"] = dry_report
                if not dry_report.passed:
                    st.error("50-record dry run failed; production promotion aborted.")
                    return
                verify_production_gate(
                    result.output_dir,
                    approved_by=approver.strip(),
                    min_dry_run_records=50,
                )
                prod_summary = run_production(
                    result.output_dir,
                    approved_by=approver.strip(),
                    min_dry_run_records=50,
                )
                st.session_state["production_result"] = prod_summary
            except (ProductionGateError, Exception) as exc:  # noqa: BLE001
                completed_dry = st.session_state.get("production_dry_run_report")
                st.error(
                    mask_emails_in_text(
                        f"50-record dry run passed ({completed_dry.dry_run_records} records), "
                        f"but live production run could not execute: {exc}"
                    )
                    if completed_dry is not None
                    else mask_emails_in_text(f"Production promotion blocked: {exc}")
                )
                return

    dry_run_report: SandboxReport | None = st.session_state.get("production_dry_run_report")
    if dry_run_report is not None:
        st.success(
            f"50-record dry run completed ({dry_run_report.dry_run_records} records; "
            f"users={dry_run_report.users_found}, events={dry_run_report.events_counted})."
        )

    prod_result = st.session_state.get("production_result")
    if prod_result is not None:
        st.json(json.loads(mask_emails_in_text(json.dumps(prod_result))))


def render_app() -> None:
    """Render the complete 4-step Integration Builder Streamlit application."""
    st.set_page_config(page_title="Integration Builder", layout="wide")
    init_session_state(st.session_state)

    st.title("Integration Builder")
    _render_step_nav()
    st.divider()

    main_col, guardrails_col = st.columns([2.4, 1.0], gap="large")
    with main_col:
        active = st.session_state["active_step"]
        if active == "Source":
            _render_source_step()
        elif active == "Generate":
            _render_generate_step()
        elif active == "Sandbox":
            _render_sandbox_step()
        elif active == "Production":
            _render_production_step()

    with guardrails_col:
        _render_guardrails_panel(st.session_state["guardrails"])


if __name__ == "__main__":
    render_app()
