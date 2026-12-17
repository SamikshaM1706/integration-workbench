"""Prompt construction, LLM output validation, and integration file writer."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from integration_builder.fetcher import FetchedDocs
from integration_builder.llm import call_llm
from integration_builder.scanner import ScanError, ScanReport, scan_sources

LLMCallable = Callable[..., str]

SYSTEM_PROMPT = """\
You are a senior Python backend engineer generating production-grade API integration packages.
Given API documentation and user goals, return ONLY a valid JSON object (no surrounding prose) with this exact schema:
{
  "app_name": "<lowercase_slug>",
  "auth_env_var": "<UPPERCASE_ENV_VAR_NAME>",
  "base_url": "<https://api.example.com>",
  "files": {
    "__init__.py": "<python source>",
    "client.py": "<python source>",
    "sync.py": "<python source>",
    "requirements.txt": "<pip requirements>",
    "README.md": "<markdown documentation>"
  }
}

Strict engineering & security requirements for the generated files:
1. client.py:
   - Uses a reusable `requests.Session` (support context manager `__enter__`/`__exit__` and `close()`).
   - Reads authentication credentials from the documented environment variable (`os.getenv` / `os.environ`); raises a clear `RuntimeError` if missing or empty. Never hardcode secrets or tokens.
   - Read-only GET requests only: never issue POST, PUT, PATCH, or DELETE calls.
   - Only send requests to the vendor's documented API host (`base_url`); never reference external/third-party URLs in code.
   - Enforces an explicit request `timeout` (e.g. `timeout=(5.0, 30.0)` or configurable `timeout: float | tuple[float, float] = (5.0, 30.0)`) on every HTTP call.
   - Implements retries with exponential backoff (with jitter) for HTTP 429, 500, 502, 503, 504 and transient `requests.RequestException`.
   - On HTTP 429 (and 503 when present), parses and honors the `Retry-After` response header (supporting both numeric seconds and HTTP-date format via `email.utils.parsedate_to_datetime`) before sleeping and retrying.
   - Uses Python `logging` with a structured JSON `logging.Formatter` emitting single-line JSON logs (timestamp, level, logger, event, method, url, status_code, attempt, wait_seconds, duration_ms). Never log secrets, Authorization headers, or raw email addresses (mask PII via a `mask_email`/`mask_pii` helper before logging).
2. sync.py:
   - Implements `fetch_users(client, *, max_pages: int = 50, ...)` and `fetch_usage(client, *, max_pages: int = 50, ...)` matching the documented API endpoints and query/auth requirements using GET requests only.
   - Implements pagination matching the API (cursor/page_token/next_page URL/offset) with a hard `max_pages` cap (`max_pages >= 1`), logging each page (without raw emails/PII) and logging a structured warning/event if the page cap stops pagination early.
3. README.md:
   - Documents installation (`pip install -r requirements.txt`), required environment variable(s), usage examples for `fetch_users` and `fetch_usage`, retry/backoff/429 behavior, timeout and `max_pages` options, and any API assumptions.
4. requirements.txt:
   - Includes `requests>=2.31.0` (and only standard/minimal packages actually imported).
5. Code quality:
   - All `.py` files must be valid Python 3.10+, clean, well-typed, and self-contained within the generated directory.
"""


class GenerationError(RuntimeError):
    """Raised when LLM output cannot be parsed or fails contract validation."""


@dataclass
class GeneratedIntegration:
    """Validated integration output written to disk."""

    app_name: str
    output_dir: Path
    written_files: list[Path]
    auth_env_var: str
    base_url: str
    scan_report: ScanReport | None = None


def build_user_prompt(docs: FetchedDocs, app_name: str, goals: list[str]) -> str:
    """Construct the user prompt containing goals and extracted API docs."""
    goals_bullet = "\n".join(f"- {g}" for g in goals)
    specs_note = (
        f"Discovered spec/index URLs: {', '.join(docs.discovered_specs)}\n"
        if docs.discovered_specs
        else ""
    )
    return (
        f"Target app name: {app_name}\n"
        f"Primary documentation URL: {docs.source_url}\n"
        f"{specs_note}"
        f"Requested integration goals:\n{goals_bullet}\n\n"
        "Generate the complete integration package JSON strictly following the schema and "
        "requirements in the system prompt, grounded in the API documentation below.\n\n"
        "=== API DOCUMENTATION ===\n"
        f"{docs.content}\n"
    )


def _strip_json_fences(raw: str) -> str:
    """Remove optional markdown code fences wrapping a JSON payload."""
    cleaned = raw.strip()
    fence_match = re.match(
        r"^```(?:json)?\s*\n(.*?)\n```\s*$",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def _validate_python_syntax(filename: str, source: str) -> ast.Module:
    """Parse Python source with AST and raise GenerationError on syntax errors."""
    try:
        return ast.parse(source, filename=filename)
    except SyntaxError as exc:
        raise GenerationError(
            f"Generated file '{filename}' has invalid Python syntax at line {exc.lineno}: {exc.msg}"
        ) from exc


def _validate_contract(files: dict[str, str], goals: list[str]) -> None:
    """Verify required files, symbols, and resilience invariants exist."""
    for required in ("client.py", "sync.py", "README.md"):
        if required not in files or not isinstance(files[required], str) or not files[required].strip():
            raise GenerationError(f"Generated output is missing required file '{required}'.")

    _validate_python_syntax("client.py", files["client.py"])
    sync_ast = _validate_python_syntax("sync.py", files["sync.py"])
    if "__init__.py" in files and files["__init__.py"].strip():
        _validate_python_syntax("__init__.py", files["__init__.py"])

    client_src = files["client.py"]
    client_lower = client_src.lower()
    checks = [
        ("Session" in client_src, "client.py must use requests.Session"),
        (
            "environ" in client_src or "getenv" in client_src,
            "client.py must read auth credentials from an environment variable",
        ),
        ("timeout" in client_lower, "client.py must configure request timeouts"),
        ("429" in client_src, "client.py must handle HTTP 429 responses"),
        ("retry-after" in client_lower, "client.py must honor the Retry-After header"),
        ("logging" in client_src and "json" in client_lower, "client.py must configure JSON structured logging"),
    ]
    for ok, message in checks:
        if not ok:
            raise GenerationError(f"Contract validation failed: {message}.")

    defined_functions = {
        node.name
        for node in ast.walk(sync_ast)
        if isinstance(node, ast.FunctionDef)
    }
    goals_text = " ".join(goals).lower()
    if "user" in goals_text and "fetch_users" not in defined_functions:
        raise GenerationError("Contract validation failed: sync.py must define 'fetch_users'.")
    if "usage" in goals_text and "fetch_usage" not in defined_functions:
        raise GenerationError("Contract validation failed: sync.py must define 'fetch_usage'.")

    if "max_pages" not in files["sync.py"]:
        raise GenerationError("Contract validation failed: sync.py must enforce a 'max_pages' page cap.")


def parse_generation_response(raw_response: str, default_app_name: str) -> dict[str, object]:
    """Parse raw LLM JSON output into a normalized dictionary."""
    cleaned = _strip_json_fences(raw_response)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise GenerationError(f"LLM did not return valid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise GenerationError("LLM JSON root must be an object.")

    files = payload.get("files")
    if not isinstance(files, dict):
        raise GenerationError("LLM JSON must include a 'files' object.")

    normalized_files: dict[str, str] = {
        str(k): str(v) for k, v in files.items() if isinstance(v, str)
    }
    normalized_files.setdefault(
        "requirements.txt",
        "requests>=2.31.0\n",
    )
    normalized_files.setdefault(
        "__init__.py",
        '"""Generated API integration package."""\n',
    )

    app_slug = re.sub(
        r"[^a-z0-9_]+",
        "_",
        str(payload.get("app_name") or default_app_name).lower(),
    ).strip("_") or default_app_name

    return {
        "app_name": app_slug,
        "auth_env_var": str(payload.get("auth_env_var") or f"{app_slug.upper()}_API_TOKEN"),
        "base_url": str(payload.get("base_url") or ""),
        "files": normalized_files,
    }


def generate_integration(
    docs: FetchedDocs,
    *,
    app_name: str,
    goals: list[str],
    out_dir: Path | str = Path("out"),
    model: str | None = None,
    llm_fn: LLMCallable | None = None,
) -> GeneratedIntegration:
    """Call the LLM with extracted docs, validate generated files, and write to ./out/<app>/."""
    user_prompt = build_user_prompt(docs, app_name=app_name, goals=goals)
    resolved_llm = llm_fn or call_llm
    raw_response = resolved_llm(SYSTEM_PROMPT, user_prompt, model=model)
    parsed = parse_generation_response(raw_response, default_app_name=app_name)

    files: dict[str, str] = parsed["files"]  # type: ignore[assignment]
    _validate_contract(files, goals=goals)

    base_url = str(parsed["base_url"])
    scan_report = scan_sources(
        files,
        base_url=base_url or None,
        docs_url=docs.source_url,
    )
    if not scan_report.passed:
        raise ScanError(scan_report)

    target_dir = Path(out_dir) / app_name
    target_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for filename, content in files.items():
        # Prevent directory traversal from unexpected LLM file keys.
        safe_name = Path(filename).name
        if not safe_name or safe_name != filename:
            continue
        dest = target_dir / safe_name
        dest.write_text(content.rstrip() + "\n", encoding="utf-8")
        written.append(dest)

    return GeneratedIntegration(
        app_name=app_name,
        output_dir=target_dir,
        written_files=written,
        auth_env_var=str(parsed["auth_env_var"]),
        base_url=base_url,
        scan_report=scan_report,
    )
