"""Command-line interface for integration-builder."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from integration_builder.fetcher import DocFetchError, fetch_docs, infer_app_name
from integration_builder.generator import GenerationError, generate_integration
from integration_builder.llm import LLMError
from integration_builder.reviewer import ReviewError, review_directory
from integration_builder.sandbox import (
    DEFAULT_DRY_RUN_MIN_RECORDS,
    ProductionGateError,
    format_sandbox_report,
    mask_emails_in_text,
    run_production,
    run_sandbox,
    verify_production_gate,
)
from integration_builder.scanner import ScanError, ScanReport, scan_directory


def _normalize_goals(raw_goals: Sequence[str]) -> list[str]:
    """Support both space-separated arguments and comma-separated items."""
    goals: list[str] = []
    for item in raw_goals:
        for part in item.split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in goals:
                goals.append(cleaned)
    return goals


def _sanitize_app_slug(raw_app: str) -> str:
    """Normalize an explicit --app value to a safe directory slug."""
    slug = re.sub(r"[^a-z0-9_]+", "_", raw_app.strip().lower()).strip("_")
    return slug or "api_app"


def _resolve_app_dir(app_dir: str | None, app: str, out_dir: str) -> Path:
    """Resolve target integration directory from --app-dir or --out-dir/--app."""
    if app_dir:
        return Path(app_dir)
    return Path(out_dir) / _sanitize_app_slug(app)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for integration-builder generation."""
    parser = argparse.ArgumentParser(
        prog="integration-builder",
        description=(
            "Fetch API documentation, send it to a swappable LLM, and generate "
            "a resilient Python integration package under ./out/<app>/.\n"
            "Subcommands: 'sandbox' (mock server check) and 'production' (gated run)."
        ),
    )
    parser.add_argument(
        "--url",
        required=True,
        help="API documentation URL to fetch.",
    )
    parser.add_argument(
        "--goals",
        nargs="+",
        required=True,
        help='Integration goals, e.g. --goals auth "list users" "usage data".',
    )
    parser.add_argument(
        "--app",
        default=None,
        help="Target app folder name under --out-dir (inferred from --url if omitted).",
    )
    parser.add_argument(
        "--out-dir",
        default="out",
        help="Base output directory (default: ./out).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="LLM model override passed to call_llm (defaults to LLM_MODEL env var).",
    )
    parser.add_argument(
        "--reviewer-model",
        default=None,
        help="Second-pass reviewer LLM model (must differ from generator model).",
    )
    parser.add_argument(
        "--max-doc-chars",
        type=int,
        default=60_000,
        help="Maximum extracted documentation characters sent to the LLM (default: 60000).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch and extract documentation only; skip LLM generation and file writes.",
    )
    return parser


def build_sandbox_parser() -> argparse.ArgumentParser:
    """Create parser for the `integration-builder sandbox` command."""
    parser = argparse.ArgumentParser(
        prog="integration-builder sandbox",
        description="Run a generated integration against the mock Calendly sandbox server.",
    )
    parser.add_argument(
        "--app-dir",
        default=None,
        help="Path to the generated integration directory (overrides --app/--out-dir).",
    )
    parser.add_argument(
        "--app",
        default="calendly",
        help="App folder name under --out-dir (default: calendly).",
    )
    parser.add_argument(
        "--out-dir",
        default="out",
        help="Base output directory (default: ./out).",
    )
    parser.add_argument(
        "--users",
        type=int,
        default=12,
        help="Number of fake users served by the sandbox (default: 12).",
    )
    parser.add_argument(
        "--events",
        type=int,
        default=50,
        help="Number of fake events served by the sandbox (default: 50).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=50,
        help="Maximum pages per sync call (default: 50).",
    )
    return parser


def build_production_parser() -> argparse.ArgumentParser:
    """Create parser for the gated `integration-builder production` command."""
    parser = argparse.ArgumentParser(
        prog="integration-builder production",
        description="Run a generated integration in production after passing the production gate.",
    )
    parser.add_argument(
        "--app-dir",
        default=None,
        help="Path to the generated integration directory (overrides --app/--out-dir).",
    )
    parser.add_argument(
        "--app",
        default="calendly",
        help="App folder name under --out-dir (default: calendly).",
    )
    parser.add_argument(
        "--out-dir",
        default="out",
        help="Base output directory (default: ./out).",
    )
    parser.add_argument(
        "--approved-by",
        default=None,
        help="Approver name/handle required by the production gate.",
    )
    parser.add_argument(
        "--min-dry-run-records",
        type=int,
        default=DEFAULT_DRY_RUN_MIN_RECORDS,
        help=f"Minimum dry-run records required (default: {DEFAULT_DRY_RUN_MIN_RECORDS}).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=50,
        help="Maximum pages per sync call (default: 50).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Optional override for the vendor API base URL.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify production gate and static scan only without executing live API calls.",
    )
    return parser


def _print_scan_report(report: ScanReport, *, stream: object) -> None:
    """Print per-rule pass/fail scan results."""
    for item in report.results:
        status = "PASS" if item.passed else "FAIL"
        print(f"  [{status}] {item.rule}: {item.details}", file=stream)  # type: ignore[arg-type]


def _run_sandbox_command(argv: Sequence[str]) -> int:
    parser = build_sandbox_parser()
    args = parser.parse_args(argv)
    target_dir = _resolve_app_dir(args.app_dir, args.app, args.out_dir)

    try:
        report = run_sandbox(
            target_dir,
            expected_users=args.users,
            event_count=args.events,
            max_pages=args.max_pages,
        )
    except (FileNotFoundError, RuntimeError) as exc:
        print(mask_emails_in_text(f"Sandbox error: {exc}"), file=sys.stderr)
        return 1

    output = format_sandbox_report(report)
    if not report.passed:
        print(output, file=sys.stderr)
        return 1

    print(output)
    return 0


def _run_production_command(argv: Sequence[str]) -> int:
    parser = build_production_parser()
    args = parser.parse_args(argv)
    target_dir = _resolve_app_dir(args.app_dir, args.app, args.out_dir)

    try:
        gate = verify_production_gate(
            target_dir,
            approved_by=args.approved_by,
            min_dry_run_records=args.min_dry_run_records,
        )
    except ProductionGateError as exc:
        print(mask_emails_in_text(str(exc)), file=sys.stderr)
        return 1

    try:
        scan_report = scan_directory(target_dir, base_url=args.base_url)
    except FileNotFoundError as exc:
        print(f"Production error: {exc}", file=sys.stderr)
        return 1

    if not scan_report.passed:
        print("Static security scan failed; refusing production run:", file=sys.stderr)
        _print_scan_report(scan_report, stream=sys.stderr)
        return 1

    if args.verify_only:
        print(
            f"Production gate passed for '{target_dir}' "
            f"(approved_by={gate['approved_by']}, dry_run_records={gate['dry_run_records']})."
        )
        return 0

    try:
        summary = run_production(
            target_dir,
            approved_by=args.approved_by,
            min_dry_run_records=args.min_dry_run_records,
            max_pages=args.max_pages,
            base_url=args.base_url,
        )
    except Exception as exc:  # noqa: BLE001
        print(mask_emails_in_text(f"Production execution failed: {exc}"), file=sys.stderr)
        return 1

    lines = [
        f"Production run completed for '{target_dir}':",
        f"  Approved by:    {summary['approved_by']}",
        f"  Users found:    {summary['users_found']}",
        f"  Events counted: {summary['events_counted']}",
    ]
    if summary.get("sample_user_emails"):
        lines.append(f"  Masked emails:  {', '.join(summary['sample_user_emails'][:5])}")
    print(mask_emails_in_text("\n".join(lines)))
    return 0


def _run_ui_command(argv: Sequence[str]) -> int:
    ui_path = Path(__file__).resolve().parent / "ui.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(ui_path), *argv]
    return subprocess.call(cmd)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv:
        head = raw_argv[0]
        if head == "sandbox":
            return _run_sandbox_command(raw_argv[1:])
        if head == "production":
            return _run_production_command(raw_argv[1:])
        if head == "ui":
            return _run_ui_command(raw_argv[1:])
        if head == "generate":
            raw_argv = raw_argv[1:]

    parser = build_parser()
    args = parser.parse_args(raw_argv)

    goals = _normalize_goals(args.goals)
    if not goals:
        parser.error("At least one non-empty goal is required via --goals.")

    app_name = _sanitize_app_slug(args.app) if args.app else infer_app_name(args.url)

    try:
        docs = fetch_docs(args.url, goals, max_chars=args.max_doc_chars)
    except DocFetchError as exc:
        print(f"Error fetching documentation: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(f"Fetched {len(docs.content)} chars from {len(docs.fetched_urls)} URL(s) for '{app_name}'.")
        for fetched in docs.fetched_urls:
            print(f"  - {fetched}")
        return 0

    try:
        result = generate_integration(
            docs,
            app_name=app_name,
            goals=goals,
            out_dir=Path(args.out_dir),
            model=args.model,
        )
    except ScanError as exc:
        print("Static security scan failed; refusing to finish:", file=sys.stderr)
        _print_scan_report(exc.report, stream=sys.stderr)
        return 1
    except (LLMError, GenerationError) as exc:
        print(f"Error generating integration: {exc}", file=sys.stderr)
        return 1

    report = scan_directory(
        result.output_dir,
        base_url=result.base_url or None,
        docs_url=args.url,
    )
    if not report.passed:
        print("Static security scan failed; refusing to finish:", file=sys.stderr)
        _print_scan_report(report, stream=sys.stderr)
        return 1

    try:
        review = review_directory(
            result.output_dir,
            docs,
            goals=goals,
            generator_model=args.model,
            reviewer_model=args.reviewer_model,
        )
    except (LLMError, ReviewError, FileNotFoundError) as exc:
        print(f"Error running LLM reviewer: {exc}", file=sys.stderr)
        return 1

    if not review.approved:
        print("LLM reviewer flagged issues; refusing to finish:", file=sys.stderr)
        print(review.to_json(), file=sys.stderr)
        return 1

    print(f"Generated integration for '{result.app_name}' in {result.output_dir}:")
    for file_path in sorted(result.written_files):
        print(f"  - {file_path}")
    print("Static scan results:")
    _print_scan_report(report, stream=sys.stdout)
    print("LLM review findings (JSON):")
    print(review.to_json())
    print(f"Auth env var: {result.auth_env_var}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
