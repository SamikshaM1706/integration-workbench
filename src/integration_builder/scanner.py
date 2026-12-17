"""Static security and policy scanner for generated API integrations."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

_MUTATING_HTTP_METHODS = {"post", "put", "patch", "delete"}
_URL_RE = re.compile(r"https?://[^\s'\"<>)\]}]+", re.IGNORECASE)
_EMAIL_LITERAL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_SECRET_PREFIX_RE = re.compile(
    r"(?:sk_live_|sk_test_|pk_live_|ghp_|gho_|github_pat_|xoxb-|xoxp-|AIza[0-9A-Za-z_-]{20,}|AKIA[0-9A-Z]{16})"
)
_SECRET_NAME_RE = re.compile(
    r"^(?:api_key|api_secret|access_token|auth_token|client_secret|password|secret_key|bearer_token|private_key|token|secret)$",
    re.IGNORECASE,
)
_PLACEHOLDER_VALUES = {"", "none", "null", "changeme", "placeholder"}
_EMAIL_FIELD_RE = re.compile(r"(?:^|_)(?:e?mail|email_address|user_email|invitee_email)(?:$|_)", re.IGNORECASE)
_LOGGING_CALL_NAMES = {"debug", "info", "warning", "warn", "error", "critical", "exception", "log", "print"}
_MASK_FUNC_HINTS = ("mask", "redact", "anonymize", "hash", "obfuscate")


@dataclass(frozen=True)
class RuleResult:
    """Pass/fail result for a single static scan rule."""

    rule: str
    passed: bool
    details: str


@dataclass(frozen=True)
class ScanReport:
    """Aggregated scan results across all static rules."""

    results: list[RuleResult]

    @property
    def passed(self) -> bool:
        return all(item.passed for item in self.results)

    @property
    def failed_rules(self) -> list[RuleResult]:
        return [item for item in self.results if not item.passed]

    def to_dict(self) -> dict[str, bool]:
        return {item.rule: item.passed for item in self.results}


class ScanError(RuntimeError):
    """Raised when generated integration files fail one or more scanner rules."""

    def __init__(self, report: ScanReport) -> None:
        self.report = report
        failures = "; ".join(f"{r.rule}: {r.details}" for r in report.failed_rules)
        super().__init__(f"Static scan failed: {failures}")


def _parse_python_files(files: dict[str, str]) -> tuple[dict[str, ast.Module], list[str]]:
    """Parse all .py files into AST trees, returning parse errors if any."""
    trees: dict[str, ast.Module] = {}
    errors: list[str] = []
    for filename, source in files.items():
        if not filename.endswith(".py"):
            continue
        try:
            trees[filename] = ast.parse(source, filename=filename)
        except SyntaxError as exc:
            errors.append(f"{filename}:{exc.lineno}: {exc.msg}")
    return trees, errors


def _call_name(node: ast.Call) -> str:
    """Return dotted or simple function name for an AST Call."""
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _check_only_get_requests(trees: dict[str, ast.Module]) -> RuleResult:
    """Rule 1: Allow only GET requests; reject POST/PUT/PATCH/DELETE."""
    violations: list[str] = []
    for filename, tree in trees.items():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            attr_name = _call_name(node).lower()
            if attr_name in _MUTATING_HTTP_METHODS:
                violations.append(f"{filename}:{node.lineno} calls '.{attr_name}()'")
                continue

            if attr_name == "request":
                # Positional method arg: client.request("POST", ...) / session.request("DELETE", ...)
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    verb = node.args[0].value.strip().lower()
                    if verb in _MUTATING_HTTP_METHODS:
                        violations.append(f"{filename}:{node.lineno} uses HTTP method '{verb.upper()}'")
                # Keyword method arg: request(method="POST", ...)
                for kw in node.keywords:
                    if kw.arg == "method" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        verb = kw.value.value.strip().lower()
                        if verb in _MUTATING_HTTP_METHODS:
                            violations.append(f"{filename}:{node.lineno} uses HTTP method '{verb.upper()}'")

    if violations:
        return RuleResult(
            rule="only_get_requests",
            passed=False,
            details="; ".join(violations),
        )
    return RuleResult(
        rule="only_get_requests",
        passed=True,
        details="Only GET HTTP requests detected.",
    )


def _is_hardcoded_secret_value(node: ast.AST) -> str | None:
    """Return description if an AST expression represents a hardcoded secret string."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        val = node.value.strip()
        if not val or val.lower() in _PLACEHOLDER_VALUES:
            return None
        if val.startswith(("<", "${", "{")) and val.endswith((">", "}")):
            return None
        return "literal string assigned to secret variable/key"
    return None


def _check_no_hardcoded_secrets(trees: dict[str, ast.Module]) -> RuleResult:
    """Rule 2: Reject hardcoded API keys, tokens, passwords, or Authorization Bearer literals."""
    violations: list[str] = []

    for filename, tree in trees.items():
        for node in ast.walk(tree):
            # Known token prefixes anywhere in string constants
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if _SECRET_PREFIX_RE.search(node.value):
                    violations.append(f"{filename}:{node.lineno} contains known token prefix")
                if re.match(r"^Bearer\s+[A-Za-z0-9._-]{8,}$", node.value.strip()):
                    violations.append(f"{filename}:{node.lineno} contains hardcoded Bearer token")

            # Direct assignments: api_key = "...", TOKEN = "..."
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and _SECRET_NAME_RE.match(target.id):
                        reason = _is_hardcoded_secret_value(node.value)
                        if reason:
                            violations.append(f"{filename}:{node.lineno} '{target.id}' has {reason}")
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
                if _SECRET_NAME_RE.match(node.target.id):
                    reason = _is_hardcoded_secret_value(node.value)
                    if reason:
                        violations.append(f"{filename}:{node.lineno} '{node.target.id}' has {reason}")

            # Dictionary literal entries: {"Authorization": "Bearer ..."} or {"api_key": "xyz"}
            elif isinstance(node, ast.Dict):
                for key_node, val_node in zip(node.keys, node.values):
                    if not (isinstance(key_node, ast.Constant) and isinstance(key_node.value, str)):
                        continue
                    key_str = key_node.value.strip()
                    if key_str.lower() == "authorization" and isinstance(val_node, ast.Constant) and isinstance(val_node.value, str):
                        if val_node.value.strip():
                            violations.append(f"{filename}:{node.lineno} hardcodes Authorization header")
                    elif _SECRET_NAME_RE.match(key_str):
                        reason = _is_hardcoded_secret_value(val_node)
                        if reason:
                            violations.append(f"{filename}:{node.lineno} dict key '{key_str}' has {reason}")

    if violations:
        return RuleResult(
            rule="no_hardcoded_secrets",
            passed=False,
            details="; ".join(dict.fromkeys(violations)),
        )
    return RuleResult(
        rule="no_hardcoded_secrets",
        passed=True,
        details="No hardcoded secrets detected.",
    )


def _docstring_node_ids(tree: ast.Module) -> set[int]:
    """Collect AST node ids for module, class, and function docstrings."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    ids.add(id(val))
    return ids


def _extract_hosts_from_ast(trees: dict[str, ast.Module]) -> list[tuple[str, int, str]]:
    """Collect (filename, lineno, hostname) for all http(s) URLs in code string constants."""
    found: list[tuple[str, int, str]] = []
    for filename, tree in trees.items():
        docstring_ids = _docstring_node_ids(tree)
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
                continue
            if id(node) in docstring_ids:
                continue
            for raw_url in _URL_RE.findall(node.value):
                parsed = urlparse(raw_url.rstrip(".,;"))
                if parsed.hostname:
                    found.append((filename, node.lineno, parsed.hostname.lower()))
    return found


def _infer_base_url_host(trees: dict[str, ast.Module]) -> str | None:
    """Infer expected vendor API host from `base_url = 'https://...'` in client code."""
    for tree in trees.values():
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "__init__":
                defaults = list(node.args.defaults) + [
                    d for d in node.args.kw_defaults if d is not None
                ]
                arg_names = [a.arg for a in node.args.args] + [a.arg for a in node.args.kwonlyargs]
                for kw in node.args.kwonlyargs:
                    if kw.arg == "base_url":
                        idx = node.args.kwonlyargs.index(kw)
                        default_node = node.args.kw_defaults[idx]
                        if isinstance(default_node, ast.Constant) and isinstance(default_node.value, str):
                            host = urlparse(default_node.value).hostname
                            if host:
                                return host.lower()
                for arg, default_node in zip(reversed(node.args.args), reversed(node.args.defaults)):
                    if arg.arg == "base_url" and isinstance(default_node, ast.Constant) and isinstance(default_node.value, str):
                        host = urlparse(default_node.value).hostname
                        if host:
                            return host.lower()
                _ = (defaults, arg_names)
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id.lower() == "base_url":
                        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                            host = urlparse(node.value.value).hostname
                            if host:
                                return host.lower()
    return None


def _registrable_domain(host: str) -> str:
    """Return the coarse two-label domain suffix (e.g. calendly.com)."""
    parts = [p for p in host.lower().split(".") if p]
    return ".".join(parts[-2:]) if len(parts) >= 2 else host.lower()


def _check_only_vendor_api_host(
    trees: dict[str, ast.Module],
    *,
    allowed_hosts: Iterable[str] | None = None,
    base_url: str | None = None,
    docs_url: str | None = None,
) -> RuleResult:
    """Rule 3: Ensure all URLs in code target only the vendor's API host."""
    urls = _extract_hosts_from_ast(trees)
    explicit_hosts = {h.strip().lower() for h in (allowed_hosts or []) if h and h.strip()}
    if base_url:
        parsed_base = urlparse(base_url)
        if parsed_base.hostname:
            explicit_hosts.add(parsed_base.hostname.lower())

    inferred_host = _infer_base_url_host(trees)
    if inferred_host:
        explicit_hosts.add(inferred_host)

    docs_domain: str | None = None
    if docs_url:
        docs_host = urlparse(docs_url).hostname
        if docs_host:
            docs_domain = _registrable_domain(docs_host)

    if not explicit_hosts and not docs_domain:
        distinct = {host for _, _, host in urls}
        if len(distinct) > 1:
            return RuleResult(
                rule="only_vendor_api_host",
                passed=False,
                details=f"Multiple distinct hosts referenced: {sorted(distinct)}",
            )
        if not distinct:
            return RuleResult(
                rule="only_vendor_api_host",
                passed=False,
                details="No vendor API host URL found in generated code.",
            )
        return RuleResult(
            rule="only_vendor_api_host",
            passed=True,
            details=f"Only host '{next(iter(distinct))}' referenced.",
        )

    violations: list[str] = []
    for filename, lineno, host in urls:
        if explicit_hosts:
            if host not in explicit_hosts:
                violations.append(f"{filename}:{lineno} references non-vendor host '{host}' (allowed: {sorted(explicit_hosts)})")
        elif docs_domain and not (host == docs_domain or host.endswith(f".{docs_domain}")):
            violations.append(f"{filename}:{lineno} references host '{host}' outside vendor domain '{docs_domain}'")

    if violations:
        return RuleResult(
            rule="only_vendor_api_host",
            passed=False,
            details="; ".join(dict.fromkeys(violations)),
        )
    allowed_desc = sorted(explicit_hosts) if explicit_hosts else [f"*.{docs_domain}"]
    return RuleResult(
        rule="only_vendor_api_host",
        passed=True,
        details=f"All URLs match vendor host(s): {', '.join(allowed_desc)}.",
    )


def _check_max_pages_present(trees: dict[str, ast.Module]) -> RuleResult:
    """Rule 4: Ensure `max_pages` pagination cap is defined and enforced."""
    has_param = False
    has_enforcement = False

    for tree in trees.values():
        for node in ast.walk(tree):
            if isinstance(node, ast.arg) and node.arg == "max_pages":
                has_param = True
            elif isinstance(node, ast.Compare):
                names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
                if "max_pages" in names:
                    has_enforcement = True
            elif isinstance(node, ast.Call) and _call_name(node) == "range":
                names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
                if "max_pages" in names:
                    has_enforcement = True

    if has_param and has_enforcement:
        return RuleResult(
            rule="max_pages_present",
            passed=True,
            details="'max_pages' parameter and loop cap enforcement detected.",
        )
    return RuleResult(
        rule="max_pages_present",
        passed=False,
        details="Missing 'max_pages' parameter or loop cap comparison/range enforcement.",
    )


def _check_backoff_present(trees: dict[str, ast.Module]) -> RuleResult:
    """Rule 5: Ensure retry sleep with exponential backoff logic is present."""
    has_sleep = False
    has_exponential = False
    has_backoff_name = False

    for tree in trees.values():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _call_name(node) == "sleep":
                has_sleep = True
            elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Pow, ast.LShift)):
                has_exponential = True
            elif isinstance(node, ast.Name) and "backoff" in node.id.lower():
                has_backoff_name = True
            elif isinstance(node, ast.Attribute) and "backoff" in node.attr.lower():
                has_backoff_name = True
            elif isinstance(node, ast.arg) and "backoff" in node.arg.lower():
                has_backoff_name = True

    if has_sleep and (has_exponential or has_backoff_name):
        return RuleResult(
            rule="backoff_present",
            passed=True,
            details="Sleep and exponential backoff retry logic detected.",
        )
    return RuleResult(
        rule="backoff_present",
        passed=False,
        details="Missing sleep/exponential backoff retry implementation.",
    )


def _is_masked_call(node: ast.AST) -> bool:
    """Return True if node is a call to a PII masking/redaction helper."""
    if not isinstance(node, ast.Call):
        return False
    name = _call_name(node).lower()
    return any(hint in name for hint in _MASK_FUNC_HINTS)


def _contains_unmasked_email_expr(node: ast.AST) -> str | None:
    """Inspect an expression inside a logging call for unmasked email/PII references."""
    if _is_masked_call(node):
        return None

    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        if _EMAIL_LITERAL_RE.search(node.value):
            return "raw email literal in log call"
        return None

    if isinstance(node, ast.Name):
        if _EMAIL_FIELD_RE.search(node.id):
            return f"unmasked '{node.id}' variable in log call"
        return None

    if isinstance(node, ast.Attribute):
        if _EMAIL_FIELD_RE.search(node.attr):
            return f"unmasked '.{node.attr}' attribute in log call"
        return _contains_unmasked_email_expr(node.value)

    if isinstance(node, ast.Subscript):
        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            if _EMAIL_FIELD_RE.search(node.slice.value):
                return f"unmasked ['{node.slice.value}'] subscript in log call"
        return _contains_unmasked_email_expr(node.value)

    if isinstance(node, ast.Dict):
        for key_node, val_node in zip(node.keys, node.values):
            if (
                isinstance(key_node, ast.Constant)
                and isinstance(key_node.value, str)
                and _EMAIL_FIELD_RE.search(key_node.value)
                and not _is_masked_call(val_node)
                and not (
                    isinstance(val_node, ast.Constant)
                    and isinstance(val_node.value, str)
                    and not _EMAIL_LITERAL_RE.search(val_node.value)
                )
            ):
                return f"unmasked dict value for email key '{key_node.value}' in log call"

    if isinstance(node, ast.Call):
        if _call_name(node) == "get" and node.args:
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str) and _EMAIL_FIELD_RE.search(first.value):
                return f"unmasked .get('{first.value}') in log call"

    for child in ast.iter_child_nodes(node):
        if _is_masked_call(child):
            continue
        found = _contains_unmasked_email_expr(child)
        if found:
            return found
    return None


def _check_no_raw_email_logging(trees: dict[str, ast.Module]) -> RuleResult:
    """Rule 6: Ensure logging/print calls never emit unmasked emails or PII."""
    violations: list[str] = []

    for filename, tree in trees.items():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            call_name = _call_name(node).lower()
            if call_name not in _LOGGING_CALL_NAMES:
                continue

            # Ignore non-logging `.get()` / unrelated methods; only check logger.*/logging.*/print
            if isinstance(node.func, ast.Attribute):
                obj = node.func.value
                obj_hint = ""
                if isinstance(obj, ast.Name):
                    obj_hint = obj.id.lower()
                elif isinstance(obj, ast.Attribute):
                    obj_hint = obj.attr.lower()
                if "log" not in obj_hint:
                    continue

            for arg in node.args:
                reason = _contains_unmasked_email_expr(arg)
                if reason:
                    violations.append(f"{filename}:{node.lineno} {reason}")
            for kw in node.keywords:
                reason = _contains_unmasked_email_expr(kw.value)
                if reason:
                    violations.append(f"{filename}:{node.lineno} {reason}")

    if violations:
        return RuleResult(
            rule="no_raw_email_logging",
            passed=False,
            details="; ".join(dict.fromkeys(violations)),
        )
    return RuleResult(
        rule="no_raw_email_logging",
        passed=True,
        details="No unmasked email logging detected.",
    )


def scan_sources(
    files: dict[str, str],
    *,
    allowed_hosts: Iterable[str] | None = None,
    base_url: str | None = None,
    docs_url: str | None = None,
) -> ScanReport:
    """Run all static policy checks against an in-memory map of generated files."""
    trees, syntax_errors = _parse_python_files(files)
    if syntax_errors:
        return ScanReport(
            results=[
                RuleResult(
                    rule="valid_python_syntax",
                    passed=False,
                    details="; ".join(syntax_errors),
                )
            ]
        )

    results = [
        _check_only_get_requests(trees),
        _check_no_hardcoded_secrets(trees),
        _check_only_vendor_api_host(
            trees,
            allowed_hosts=allowed_hosts,
            base_url=base_url,
            docs_url=docs_url,
        ),
        _check_max_pages_present(trees),
        _check_backoff_present(trees),
        _check_no_raw_email_logging(trees),
    ]
    return ScanReport(results=results)


def scan_directory(
    directory: Path | str,
    *,
    allowed_hosts: Iterable[str] | None = None,
    base_url: str | None = None,
    docs_url: str | None = None,
) -> ScanReport:
    """Load all files from a generated integration directory and run static checks."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Integration directory does not exist: {root}")

    files = {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(root.iterdir())
        if path.is_file() and path.suffix == ".py"
    }
    return scan_sources(
        files,
        allowed_hosts=allowed_hosts,
        base_url=base_url,
        docs_url=docs_url,
    )
