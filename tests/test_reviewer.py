"""Tests for the second-pass LLM reviewer and post-scanner CLI wiring."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from integration_builder import cli
from integration_builder.fetcher import FetchedDocs
from integration_builder.reviewer import (
    ReviewError,
    resolve_reviewer_model,
    review_integration,
)
from integration_builder.scanner import RuleResult, ScanReport


def test_resolve_reviewer_model_differs_from_generator(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("LLM_MODEL", "REVIEWER_LLM_MODEL", "LLM_REVIEWER_MODEL", "LLM_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    assert resolve_reviewer_model(generator_model="gpt-4o-mini") != "gpt-4o-mini"
    assert resolve_reviewer_model(generator_model="gpt-4o") != "gpt-4o"
    assert resolve_reviewer_model(generator_model="gemini-2.5-flash") != "gemini-2.5-flash"

    with pytest.raises(ReviewError, match="must differ"):
        resolve_reviewer_model(generator_model="gpt-4o-mini", reviewer_model="gpt-4o-mini")


def test_review_integration_receives_docs_and_code_and_returns_json_findings() -> None:
    docs = FetchedDocs(
        source_url="https://developer.calendly.com/api-docs/4b402d5ab3edd-calendly-developer",
        content="Calendly API docs: Bearer token, GET /organization_memberships with page_token.",
    )
    files = {
        "client.py": "# auth header uses X-API-Key instead of Bearer\n",
        "sync.py": "def fetch_users(client, max_pages=50):\n    return client.request('GET', '/wrong_users')\n",
    }

    captured: dict[str, object] = {}

    def fake_llm(sys_prompt: str, user_prompt: str, *, model: str | None = None) -> str:
        captured["model"] = model
        captured["user_prompt"] = user_prompt
        return (
            "```json\n"
            + json.dumps(
                {
                    "approved": False,
                    "summary": "Found endpoint, pagination, auth, and risk issues.",
                    "findings": [
                        {
                            "category": "wrong_endpoint",
                            "severity": "high",
                            "file": "sync.py",
                            "message": "Uses /wrong_users instead of /organization_memberships.",
                        },
                        {
                            "category": "missing pagination",
                            "severity": "high",
                            "file": "sync.py",
                            "message": "fetch_users does not paginate page_token.",
                        },
                        {
                            "category": "wrong_auth_header",
                            "severity": "high",
                            "file": "client.py",
                            "message": "Uses X-API-Key instead of Authorization: Bearer.",
                        },
                        {
                            "category": "risky_behavior",
                            "severity": "medium",
                            "file": "client.py",
                            "message": "No timeout configured.",
                        },
                    ],
                }
            )
            + "\n```"
        )

    report = review_integration(
        docs,
        files,
        goals=["auth", "list users", "usage data"],
        generator_model="gpt-4o-mini",
        llm_fn=fake_llm,
    )

    assert captured["model"] != "gpt-4o-mini"
    assert "Calendly API docs" in str(captured["user_prompt"])
    assert "/wrong_users" in str(captured["user_prompt"])
    assert report.approved is False
    assert [f.category for f in report.findings] == [
        "wrong_endpoint",
        "missing_pagination",
        "wrong_auth_header",
        "risky_behavior",
    ]
    parsed_json = json.loads(report.to_json())
    assert parsed_json["approved"] is False
    assert len(parsed_json["findings"]) == 4


def test_review_integration_rejects_invalid_json() -> None:
    docs = FetchedDocs(source_url="https://example.com", content="docs")
    with pytest.raises(ReviewError, match="valid JSON"):
        review_integration(
            docs,
            {"client.py": ""},
            goals=["auth"],
            llm_fn=lambda *a, **kw: "not json",
        )


def test_cli_runs_reviewer_after_scanner_with_different_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from integration_builder.generator import GeneratedIntegration
    from integration_builder import reviewer

    monkeypatch.delenv("REVIEWER_LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_REVIEWER_MODEL", raising=False)

    fake_docs = FetchedDocs(
        source_url="https://developer.calendly.com/api-docs/4b402d5ab3edd-calendly-developer",
        content="Calendly API docs",
    )
    monkeypatch.setattr(cli, "fetch_docs", lambda url, goals, max_chars: fake_docs)

    out_app = tmp_path / "calendly"
    out_app.mkdir(parents=True)
    (out_app / "client.py").write_text("# client\n", encoding="utf-8")
    (out_app / "sync.py").write_text("# sync\n", encoding="utf-8")

    monkeypatch.setattr(
        cli,
        "generate_integration",
        lambda *a, **kw: GeneratedIntegration(
            app_name="calendly",
            output_dir=out_app,
            written_files=[out_app / "client.py", out_app / "sync.py"],
            auth_env_var="CALENDLY_API_TOKEN",
            base_url="https://api.calendly.com",
        ),
    )

    events: list[str] = []
    scan_passes = True

    def fake_scan(*a, **kw) -> ScanReport:
        events.append("scanner")
        return ScanReport(
            results=[RuleResult(rule="only_get_requests", passed=scan_passes, details="checked")]
        )

    monkeypatch.setattr(cli, "scan_directory", fake_scan)

    reviewer_models: list[str | None] = []

    def fake_reviewer_llm(sys_p: str, usr_p: str, *, model: str | None = None) -> str:
        events.append("reviewer")
        reviewer_models.append(model)
        return json.dumps(
            {
                "approved": False,
                "summary": "Wrong endpoint detected.",
                "findings": [
                    {
                        "category": "wrong_endpoint",
                        "severity": "high",
                        "file": "sync.py",
                        "message": "Endpoint does not match docs.",
                    }
                ],
            }
        )

    monkeypatch.setattr(reviewer, "call_llm", fake_reviewer_llm)

    # 1. When scanner fails, reviewer must NOT run
    scan_passes = False
    code_scan_fail = cli.main(
        [
            "--url",
            "https://developer.calendly.com/api-docs/4b402d5ab3edd-calendly-developer",
            "--goals",
            "auth",
            "list users",
            "--model",
            "gpt-4o-mini",
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert code_scan_fail == 1
    assert events == ["scanner"]
    capsys.readouterr()

    # 2. When scanner passes, reviewer runs next with a different model and blocks if unapproved
    events.clear()
    scan_passes = True
    code_review_fail = cli.main(
        [
            "--url",
            "https://developer.calendly.com/api-docs/4b402d5ab3edd-calendly-developer",
            "--goals",
            "auth",
            "list users",
            "--model",
            "gpt-4o-mini",
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert code_review_fail == 1
    assert events == ["scanner", "reviewer"]
    assert reviewer_models == ["gpt-4o"]
    assert '"category": "wrong_endpoint"' in capsys.readouterr().err
