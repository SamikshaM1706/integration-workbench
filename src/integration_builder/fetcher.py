"""Fetch and extract API documentation from a URL for LLM consumption."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Iterable
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup, Tag

DEFAULT_TIMEOUT = httpx.Timeout(connect=10.0, read=30.0, write=10.0, pool=10.0)
DEFAULT_HEADERS = {
    "User-Agent": (
        "integration-builder/0.1 (+https://github.com/integration-workbench)"
    ),
    "Accept": "text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.8",
}

_STRIP_TAGS = ("script", "style", "noscript", "svg", "iframe")
_CHROME_TAGS = ("nav", "footer", "aside")
_CORE_KEYWORDS = (
    "auth",
    "bearer",
    "token",
    "oauth",
    "api key",
    "rate limit",
    "retry-after",
    "429",
    "pagination",
    "page_token",
    "cursor",
    "user",
    "organization",
    "usage",
    "event",
)


class DocFetchError(RuntimeError):
    """Raised when API documentation cannot be retrieved or extracted."""


@dataclass
class FetchedDocs:
    """Extracted documentation bundle ready for prompt construction."""

    source_url: str
    content: str
    fetched_urls: list[str] = field(default_factory=list)
    discovered_specs: list[str] = field(default_factory=list)


def infer_app_name(url: str) -> str:
    """Infer a clean filesystem-safe app slug from an API docs URL."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if not host:
        return "api_app"

    parts = [p for p in host.split(".") if p]
    strip_prefixes = {"developer", "developers", "docs", "doc", "api", "www"}
    while len(parts) > 1 and parts[0] in strip_prefixes:
        parts.pop(0)

    candidate = parts[0] if parts else host
    slug = re.sub(r"[^a-z0-9_]+", "_", candidate).strip("_")
    return slug or "api_app"


def _goal_terms(goals: Iterable[str]) -> list[str]:
    """Expand goals into lowercase search terms."""
    terms: list[str] = list(_CORE_KEYWORDS)
    for goal in goals:
        for token in re.findall(r"[a-z0-9_]+", goal.lower()):
            if len(token) >= 3 and token not in terms:
                terms.append(token)
    return terms


def _is_same_origin(base_url: str, candidate_url: str) -> bool:
    """Return True if candidate_url shares scheme and netloc with base_url."""
    base = urlparse(base_url)
    cand = urlparse(candidate_url)
    return bool(cand.scheme in {"http", "https"} and cand.netloc == base.netloc)


def _compact_openapi_json(raw_text: str, terms: list[str]) -> str | None:
    """Compact an OpenAPI/Swagger JSON document, prioritizing goal-matching paths."""
    try:
        spec = json.loads(raw_text)
    except json.JSONDecodeError:
        return None

    if not isinstance(spec, dict) or (
        "openapi" not in spec and "swagger" not in spec and "paths" not in spec
    ):
        return None

    summary: dict[str, object] = {}
    for key in ("openapi", "swagger", "info", "servers", "host", "basePath", "security"):
        if key in spec:
            summary[key] = spec[key]

    components = spec.get("components")
    if isinstance(components, dict) and "securitySchemes" in components:
        summary["securitySchemes"] = components["securitySchemes"]
    elif "securityDefinitions" in spec:
        summary["securityDefinitions"] = spec["securityDefinitions"]

    paths = spec.get("paths")
    if isinstance(paths, dict):
        scored_paths: list[tuple[int, str, object]] = []
        for path, ops in paths.items():
            blob = f"{path} {json.dumps(ops, ensure_ascii=False)[:1500]}".lower()
            score = sum(1 for t in terms if t in blob)
            scored_paths.append((score, path, ops))
        scored_paths.sort(key=lambda item: (-item[0], item[1]))
        summary["paths"] = {path: ops for _, path, ops in scored_paths[:40]}

    return json.dumps(summary, indent=2, ensure_ascii=False)


def _extract_embedded_specs_and_links(
    soup: BeautifulSoup, page_url: str, terms: list[str]
) -> tuple[list[str], list[str], list[str]]:
    """Extract candidate OpenAPI spec URLs, inline JSON blobs, and scored doc links."""
    spec_urls: list[str] = []
    inline_specs: list[str] = []
    link_candidates: list[tuple[int, str]] = []

    for link_tag in soup.find_all("link", href=True):
        href = urljoin(page_url, str(link_tag["href"]))
        if any(tok in href.lower() for tok in ("openapi", "swagger", "api-docs")):
            if href not in spec_urls:
                spec_urls.append(href)

    for script_tag in soup.find_all("script"):
        script_text = script_tag.string or script_tag.get_text() or ""
        for match in re.findall(
            r"""https?://[^\s"'<>]+?(?:openapi|swagger)[^\s"'<>]*?\.(?:json|ya?ml)""",
            script_text,
            flags=re.IGNORECASE,
        ):
            if match not in spec_urls:
                spec_urls.append(match)

        if script_tag.get("type") == "application/json" and len(script_text) > 100:
            compacted = _compact_openapi_json(script_text, terms)
            if compacted:
                inline_specs.append(compacted)

    seen_links: set[str] = set()
    for anchor in soup.find_all("a", href=True):
        raw_href = str(anchor["href"]).strip()
        if not raw_href or raw_href.startswith(("#", "mailto:", "javascript:")):
            continue
        full_url = urljoin(page_url, raw_href).split("#", 1)[0]
        if full_url in seen_links or not _is_same_origin(page_url, full_url):
            continue
        seen_links.add(full_url)

        if any(tok in full_url.lower() for tok in ("openapi.json", "openapi.yaml", "swagger.json")):
            if full_url not in spec_urls:
                spec_urls.append(full_url)
            continue

        anchor_text = anchor.get_text(" ", strip=True).lower()
        haystack = f"{full_url.lower()} {anchor_text}"
        score = sum(2 if t in anchor_text else 1 for t in terms if t in haystack)
        if score > 0:
            link_candidates.append((score, full_url))

    link_candidates.sort(key=lambda item: (-item[0], item[1]))
    top_links = [url for _, url in link_candidates]
    return spec_urls, inline_specs, top_links


def _html_to_text(html: str) -> str:
    """Convert an HTML document into clean, readable text with headings and code blocks."""
    soup = BeautifulSoup(html, "html.parser")
    for tag_name in _STRIP_TAGS + _CHROME_TAGS:
        for node in soup.find_all(tag_name):
            node.decompose()

    root: Tag | BeautifulSoup = soup.find("main") or soup.find("article") or soup.body or soup
    lines: list[str] = []
    for elem in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "tr"]):
        if elem.name == "pre":
            code = elem.get_text("\n", strip=True)
            if code:
                lines.append(f"\n```\n{code}\n```\n")
            continue
        if elem.name == "tr":
            cells = [c.get_text(" ", strip=True) for c in elem.find_all(["th", "td"])]
            row = " | ".join(c for c in cells if c)
            if row:
                lines.append(row)
            continue

        text = elem.get_text(" ", strip=True)
        if not text:
            continue
        if elem.name in {"h1", "h2", "h3", "h4"}:
            level = int(elem.name[1])
            lines.append(f"\n{'#' * level} {text}")
        elif elem.name == "li":
            lines.append(f"- {text}")
        else:
            lines.append(text)

    if not lines:
        fallback = root.get_text("\n", strip=True)
        return re.sub(r"\n{3,}", "\n\n", fallback).strip()

    deduped: list[str] = []
    for line in lines:
        if not deduped or deduped[-1] != line:
            deduped.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(deduped)).strip()


def _budget_sections(sections: list[tuple[str, str]], terms: list[str], max_chars: int) -> str:
    """Combine fetched sections within max_chars, prioritizing goal-relevant sections."""
    if not sections:
        return ""

    scored: list[tuple[int, int, str, str]] = []
    for idx, (label, text) in enumerate(sections):
        lowered = f"{label}\n{text[:4000]}".lower()
        score = sum(1 for t in terms if t in lowered)
        # Keep the primary page high priority when tied.
        scored.append((score, -idx, label, text))

    scored.sort(reverse=True)

    chunks: list[str] = []
    remaining = max_chars
    for _, _, label, text in scored:
        header = f"=== SOURCE: {label} ===\n"
        if remaining <= len(header) + 200:
            break
        budget = remaining - len(header) - 2
        body = text[:budget]
        if len(text) > budget:
            body = f"{body.rstrip()}\n...[truncated]"
        chunks.append(f"{header}{body}")
        remaining -= len(header) + len(body) + 2

    return "\n\n".join(chunks).strip()


def _safe_get(client: httpx.Client, url: str) -> httpx.Response | None:
    """Fetch a secondary discovery URL, returning None on non-fatal HTTP/network errors."""
    try:
        response = client.get(url)
        if response.status_code < 400:
            return response
    except httpx.HTTPError:
        return None
    return None


def fetch_docs(
    url: str,
    goals: Iterable[str],
    *,
    max_chars: int = 60_000,
    max_linked_pages: int = 5,
    client: httpx.Client | None = None,
) -> FetchedDocs:
    """Fetch an API documentation URL and extract normalized text for the given goals."""
    terms = _goal_terms(goals)
    own_client = client is None
    http_client = client or httpx.Client(
        timeout=DEFAULT_TIMEOUT,
        headers=DEFAULT_HEADERS,
        follow_redirects=True,
    )

    try:
        try:
            response = http_client.get(url)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise DocFetchError(f"Failed to fetch documentation URL '{url}': {exc}") from exc

        final_url = str(response.url)
        content_type = response.headers.get("content-type", "").lower()
        fetched_urls: list[str] = [final_url]
        discovered_specs: list[str] = []
        sections: list[tuple[str, str]] = []

        if "json" in content_type or final_url.lower().endswith(".json"):
            compacted = _compact_openapi_json(response.text, terms)
            sections.append((final_url, compacted or response.text))
        elif "html" in content_type or "<html" in response.text[:500].lower():
            soup = BeautifulSoup(response.text, "html.parser")
            spec_urls, inline_specs, candidate_links = _extract_embedded_specs_and_links(
                soup, final_url, terms
            )
            page_text = _html_to_text(response.text)
            if page_text:
                sections.append((final_url, page_text))

            for idx, inline in enumerate(inline_specs, start=1):
                sections.append((f"{final_url}#inline-spec-{idx}", inline))

            # Probe standard discovery endpoints on the same origin if no spec was found yet.
            parsed = urlparse(final_url)
            origin = f"{parsed.scheme}://{parsed.netloc}"
            for well_known in (f"{origin}/llms.txt", f"{origin}/openapi.json"):
                if well_known not in spec_urls and well_known != final_url:
                    spec_urls.append(well_known)

            for spec_url in spec_urls[:4]:
                spec_resp = _safe_get(http_client, spec_url)
                if spec_resp is None:
                    continue
                spec_final = str(spec_resp.url)
                if spec_final not in fetched_urls:
                    fetched_urls.append(spec_final)
                compacted = _compact_openapi_json(spec_resp.text, terms)
                if compacted:
                    discovered_specs.append(spec_final)
                    sections.append((spec_final, compacted))
                elif "llms.txt" in spec_final and len(spec_resp.text.strip()) > 80:
                    discovered_specs.append(spec_final)
                    sections.append((spec_final, spec_resp.text.strip()))

            for link_url in candidate_links[:max_linked_pages]:
                if link_url in fetched_urls:
                    continue
                sub_resp = _safe_get(http_client, link_url)
                if sub_resp is None:
                    continue
                sub_final = str(sub_resp.url)
                if sub_final in fetched_urls:
                    continue
                fetched_urls.append(sub_final)
                sub_ct = sub_resp.headers.get("content-type", "").lower()
                if "json" in sub_ct:
                    sub_text = _compact_openapi_json(sub_resp.text, terms) or sub_resp.text
                else:
                    sub_text = _html_to_text(sub_resp.text)
                if sub_text:
                    sections.append((sub_final, sub_text))
        else:
            sections.append((final_url, response.text.strip()))

        combined = _budget_sections(sections, terms, max_chars=max_chars)
        if len(combined) < 150:
            raise DocFetchError(
                f"Extracted documentation from '{url}' is too sparse ({len(combined)} chars). "
                "The site may require client-side JS rendering or expose an OpenAPI spec at a different URL."
            )

        return FetchedDocs(
            source_url=final_url,
            content=combined,
            fetched_urls=fetched_urls,
            discovered_specs=discovered_specs,
        )
    finally:
        if own_client:
            http_client.close()
