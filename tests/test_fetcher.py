"""Tests for documentation fetching and extraction."""

from __future__ import annotations

import json

import httpx
import pytest

from integration_builder.fetcher import DocFetchError, fetch_docs, infer_app_name


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "https://developer.calendly.com/api-docs/4b402d5ab3edd-calendly-developer",
            "calendly",
        ),
        ("https://docs.stripe.com/api", "stripe"),
        ("https://api.example.io/v2/docs", "example"),
    ],
)
def test_infer_app_name(url: str, expected: str) -> None:
    assert infer_app_name(url) == expected


def test_fetch_docs_html_discovers_links_and_openapi() -> None:
    index_html = """
    <html>
      <head>
        <title>Calendly Developer Docs</title>
        <script>window.__SPEC = "https://developer.calendly.com/openapi.json";</script>
      </head>
      <body>
        <nav>Navigation noise should be stripped</nav>
        <main>
          <h1>Calendly API v2</h1>
          <p>Base URL: https://api.calendly.com. Authenticate using Bearer tokens.</p>
          <a href="/docs/pagination">Pagination and Rate Limits</a>
          <a href="/pricing">Pricing</a>
        </main>
      </body>
    </html>
    """
    openapi_spec = {
        "openapi": "3.0.0",
        "info": {"title": "Calendly API", "version": "2.0"},
        "servers": [{"url": "https://api.calendly.com"}],
        "components": {
            "securitySchemes": {
                "bearerAuth": {"type": "http", "scheme": "bearer"}
            }
        },
        "paths": {
            "/organization_memberships": {"get": {"summary": "List organization memberships"}},
            "/scheduled_events": {"get": {"summary": "List scheduled events"}},
        },
    }
    pagination_html = """
    <html><body><main>
      <h2>Pagination</h2>
      <p>Use page_token and count query parameters. HTTP 429 includes Retry-After.</p>
    </main></body></html>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://developer.calendly.com/api-docs/4b402d5ab3edd-calendly-developer":
            return httpx.Response(200, text=index_html, headers={"content-type": "text/html"})
        if url == "https://developer.calendly.com/openapi.json":
            return httpx.Response(
                200,
                text=json.dumps(openapi_spec),
                headers={"content-type": "application/json"},
            )
        if url == "https://developer.calendly.com/docs/pagination":
            return httpx.Response(200, text=pagination_html, headers={"content-type": "text/html"})
        return httpx.Response(404, text="Not found")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    docs = fetch_docs(
        "https://developer.calendly.com/api-docs/4b402d5ab3edd-calendly-developer",
        goals=["auth", "list users", "usage data"],
        client=client,
    )

    assert "https://api.calendly.com" in docs.content
    assert "/organization_memberships" in docs.content
    assert "page_token" in docs.content
    assert "Navigation noise" not in docs.content
    assert "https://developer.calendly.com/openapi.json" in docs.discovered_specs


def test_fetch_docs_raises_on_thin_spa_shell() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="<html><body><div id='root'></div><script src='app.js'></script></body></html>",
            headers={"content-type": "text/html"},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(DocFetchError, match="too sparse"):
        fetch_docs("https://developer.example.com/docs", goals=["auth"], client=client)


def test_fetch_docs_raises_on_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Server error")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(DocFetchError, match="Failed to fetch"):
        fetch_docs("https://developer.example.com/docs", goals=["auth"], client=client)
