"""Tests for the 4-step Streamlit UI, session state helpers, and mock LLM mode."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

streamlit = pytest.importorskip("streamlit")

from integration_builder import ui  # noqa: E402
from integration_builder.fetcher import FetchedDocs  # noqa: E402
from integration_builder.reviewer import parse_review_response  # noqa: E402
from integration_builder.sandbox import run_sandbox  # noqa: E402
from integration_builder.scanner import RuleResult, ScanReport, scan_sources  # noqa: E402


def test_init_session_state_and_sequential_unlock() -> None:
    state: dict[str, object] = {}
    ui.init_session_state(state)

    assert state["active_step"] == "Source"
    assert state["unlocked_steps"] == ["Source"]
    assert state["docs_url"] == ui.DEFAULT_DOCS_URL
    assert state["guardrails"] == {key: "pending" for key in ui.GUARDRAIL_LABELS}
    assert ui.all_guardrails_passed(state["guardrails"]) is False  # type: ignore[arg-type]

    ui.unlock_step(state, "Sandbox")
    ui.unlock_step(state, "Generate")
    assert state["unlocked_steps"] == ["Source", "Generate", "Sandbox"]


def test_guardrails_from_scan_maps_pass_and_fail() -> None:
    passing_scan = ScanReport(
        results=[
            RuleResult("only_get_requests", True, "ok"),
            RuleResult("no_hardcoded_secrets", True, "ok"),
            RuleResult("only_vendor_api_host", True, "ok"),
            RuleResult("max_pages_present", True, "ok"),
            RuleResult("backoff_present", True, "ok"),
            RuleResult("no_raw_email_logging", True, "ok"),
        ]
    )
    g_pass = ui.guardrails_from_scan(passing_scan)
    assert g_pass["read_only_calls"] == "pass"
    assert g_pass["no_secrets_in_code"] == "pass"
    assert g_pass["allowed_hosts_only"] == "pass"
    assert g_pass["safe_retries"] == "pass"
    assert g_pass["sandbox_passed"] == "pending"
    assert g_pass["human_approval"] == "pending"
    assert ui.all_guardrails_passed(g_pass) is False

    g_pass["sandbox_passed"] = "pass"
    g_pass["human_approval"] = "pass"
    assert ui.all_guardrails_passed(g_pass) is True

    failing_scan = ScanReport(
        results=[
            RuleResult("only_get_requests", False, "POST found"),
            RuleResult("no_hardcoded_secrets", True, "ok"),
            RuleResult("only_vendor_api_host", True, "ok"),
            RuleResult("max_pages_present", False, "missing"),
            RuleResult("backoff_present", True, "ok"),
        ]
    )
    g_fail = ui.guardrails_from_scan(failing_scan)
    assert g_fail["read_only_calls"] == "fail"
    assert g_fail["safe_retries"] == "fail"


def test_mock_llms_pass_scanner_and_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("LLM_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    assert ui.has_llm_api_key() is False

    fake_docs = FetchedDocs(
        source_url=ui.DEFAULT_DOCS_URL,
        content="Calendly API docs with /organization_memberships and /scheduled_events.",
    )
    monkeypatch.setattr(ui, "fetch_docs", lambda url, goals: fake_docs)

    docs, result, files, scan_report, review_report, used_mock = ui._execute_generation_pipeline(
        ui.DEFAULT_DOCS_URL,
        "Bearer Token",
        True,
        True,
        out_dir=tmp_path,
    )
    assert docs == fake_docs
    assert used_mock is True
    assert scan_report.passed is True
    assert review_report.approved is True
    assert "client.py" in files and "sync.py" in files

    # Generated mock files must also pass static scanner directly and run in sandbox
    direct_scan = scan_sources(files, base_url="https://api.calendly.com")
    assert direct_scan.passed is True

    sandbox_report = run_sandbox(result.output_dir)
    assert sandbox_report.passed is True
    assert sandbox_report.users_found == 12
    assert sandbox_report.events_counted == 50
    assert sandbox_report.retries == 1
    assert sandbox_report.non_get_attempted is False

    parsed_review = parse_review_response(
        ui.mock_reviewer_llm("sys", "usr"), model="gpt-4o"
    )
    assert parsed_review.approved is True


def test_streamlit_app_initial_render() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(ui.__file__).resolve()), default_timeout=15)
    at.run()

    assert not at.exception
    assert at.session_state["active_step"] == "Source"
    assert at.session_state["docs_url"] == ui.DEFAULT_DOCS_URL

    # Top step buttons: Source unlocked, remaining steps disabled
    nav_buttons = {btn.key: btn for btn in at.button if btn.key and btn.key.startswith("nav_")}
    assert nav_buttons["nav_Source"].disabled is False
    assert nav_buttons["nav_Generate"].disabled is True
    assert nav_buttons["nav_Sandbox"].disabled is True
    assert nav_buttons["nav_Production"].disabled is True

    # Guardrails panel rendered
    markdown_text = "\n".join(m.value for m in at.markdown)
    for label in ui.GUARDRAIL_LABELS.values():
        assert label in markdown_text
