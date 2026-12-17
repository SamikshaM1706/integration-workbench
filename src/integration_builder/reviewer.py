"""Second-pass LLM reviewer that checks generated code against API docs."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from integration_builder.fetcher import FetchedDocs
from integration_builder.llm import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OPENAI_MODEL,
    call_llm,
    resolve_model,
)

LLMCallable = Callable[..., str]

VALID_CATEGORIES = frozenset(
    {
        "wrong_endpoint",
        "missing_pagination",
        "wrong_auth_header",
        "risky_behavior",
    }
)

REVIEW_SYSTEM_PROMPT = """\
You are a strict security and API integration reviewer.
You receive API documentation, requested integration goals, and generated Python integration code.
Compare the generated code carefully against the API documentation and return ONLY valid JSON matching this schema:
{
  "approved": true,
  "summary": "<short summary>",
  "findings": [
    {
      "category": "wrong_endpoint | missing_pagination | wrong_auth_header | risky_behavior",
      "severity": "high | medium | low",
      "file": "<filename>",
      "message": "<what is wrong and why it conflicts with the docs or safety policy>",
      "recommendation": "<how to fix>"
    }
  ]
}

Check specifically for:
1. wrong_endpoint: endpoint paths, base URL, or query parameters that contradict or are missing from the API docs.
2. missing_pagination: endpoints returning collections without handling cursor/page_token/next_page pagination or missing a page cap.
3. wrong_auth_header: incorrect auth header name, scheme (e.g. Bearer vs Basic/Api-Key), or missing env var credential lookup.
4. risky_behavior: non-GET/mutating requests, hardcoded secrets, leaking raw PII/emails in logs, missing timeouts, or missing 429/backoff retry handling.

If no issues are found, return `"approved": true` and `"findings": []`.
If any high-severity issue or functional mismatch is found, return `"approved": false`.
"""


class ReviewError(RuntimeError):
    """Raised when reviewer configuration or JSON output parsing fails."""


@dataclass(frozen=True)
class ReviewFinding:
    """Single review finding returned by the second-pass reviewer LLM."""

    category: str
    severity: str
    file: str
    message: str
    recommendation: str = ""


@dataclass(frozen=True)
class ReviewReport:
    """Structured JSON review output from the reviewer LLM."""

    model: str
    approved: bool
    summary: str
    findings: list[ReviewFinding] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "approved": self.approved,
            "summary": self.summary,
            "findings": [asdict(item) for item in self.findings],
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def resolve_reviewer_model(
    *,
    generator_model: str | None = None,
    reviewer_model: str | None = None,
) -> str:
    """Select a reviewer model guaranteed to differ from the generator model."""
    gen_model = resolve_model(generator_model)

    if reviewer_model:
        if reviewer_model == gen_model:
            raise ReviewError(
                f"Reviewer model '{reviewer_model}' must differ from generator model '{gen_model}'."
            )
        return reviewer_model

    env_reviewer = os.getenv("REVIEWER_LLM_MODEL") or os.getenv("LLM_REVIEWER_MODEL")
    if env_reviewer and env_reviewer != gen_model:
        return env_reviewer

    gen_lower = gen_model.lower()
    if "gemini" in gen_lower:
        return "gemini-2.5-pro" if gen_model == DEFAULT_GEMINI_MODEL else DEFAULT_GEMINI_MODEL

    if gen_model == DEFAULT_OPENAI_MODEL:
        return "gpt-4o"
    if gen_model == "gpt-4o":
        return "gpt-4.1"
    return DEFAULT_OPENAI_MODEL


def build_review_prompt(
    docs: FetchedDocs,
    files: dict[str, str],
    goals: list[str],
) -> str:
    """Construct the prompt containing API docs and generated source files."""
    goals_text = "\n".join(f"- {g}" for g in goals)
    code_blocks = "\n\n".join(
        f"=== FILE: {name} ===\n{content}"
        for name, content in sorted(files.items())
        if name.endswith(".py") or name == "README.md"
    )
    return (
        f"Primary documentation URL: {docs.source_url}\n"
        f"Requested goals:\n{goals_text}\n\n"
        "=== API DOCUMENTATION ===\n"
        f"{docs.content}\n\n"
        "=== GENERATED INTEGRATION CODE ===\n"
        f"{code_blocks}\n"
    )


def _strip_json_fences(raw: str) -> str:
    cleaned = raw.strip()
    fence = re.match(
        r"^```(?:json)?\s*\n(.*?)\n```\s*$",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    return fence.group(1).strip() if fence else cleaned


def _normalize_category(raw_cat: str) -> str:
    normalized = re.sub(r"[\s-]+", "_", raw_cat.strip().lower())
    if normalized in VALID_CATEGORIES:
        return normalized
    return normalized or "risky_behavior"


def parse_review_response(raw_response: str, *, model: str) -> ReviewReport:
    """Parse and validate JSON findings from the reviewer LLM."""
    cleaned = _strip_json_fences(raw_response)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ReviewError(f"Reviewer LLM did not return valid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise ReviewError("Reviewer JSON root must be an object.")

    raw_findings = payload.get("findings", [])
    if not isinstance(raw_findings, list):
        raise ReviewError("Reviewer JSON 'findings' field must be a list.")

    findings: list[ReviewFinding] = []
    for item in raw_findings:
        if not isinstance(item, dict):
            raise ReviewError("Each reviewer finding must be a JSON object.")
        findings.append(
            ReviewFinding(
                category=_normalize_category(str(item.get("category") or "risky_behavior")),
                severity=str(item.get("severity") or "medium").lower(),
                file=str(item.get("file") or "unknown"),
                message=str(item.get("message") or "").strip(),
                recommendation=str(item.get("recommendation") or "").strip(),
            )
        )

    approved = bool(payload.get("approved", len(findings) == 0))
    summary = str(payload.get("summary") or ("No issues found." if approved else "Issues detected."))
    return ReviewReport(
        model=model,
        approved=approved,
        summary=summary,
        findings=findings,
    )


def review_integration(
    docs: FetchedDocs,
    files: dict[str, str],
    *,
    goals: list[str],
    generator_model: str | None = None,
    reviewer_model: str | None = None,
    llm_fn: LLMCallable | None = None,
) -> ReviewReport:
    """Run a second LLM review comparing generated code against API docs."""
    chosen_model = resolve_reviewer_model(
        generator_model=generator_model,
        reviewer_model=reviewer_model,
    )
    user_prompt = build_review_prompt(docs, files, goals)
    resolved_llm = llm_fn or call_llm
    raw_response = resolved_llm(REVIEW_SYSTEM_PROMPT, user_prompt, model=chosen_model)
    return parse_review_response(raw_response, model=chosen_model)


def review_directory(
    directory: Path | str,
    docs: FetchedDocs,
    *,
    goals: list[str],
    generator_model: str | None = None,
    reviewer_model: str | None = None,
    llm_fn: LLMCallable | None = None,
) -> ReviewReport:
    """Load generated files from disk and run the second-pass LLM review."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Integration directory does not exist: {root}")
    files = {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(root.iterdir())
        if path.is_file() and (path.suffix == ".py" or path.name == "README.md")
    }
    return review_integration(
        docs,
        files,
        goals=goals,
        generator_model=generator_model,
        reviewer_model=reviewer_model,
        llm_fn=llm_fn,
    )
