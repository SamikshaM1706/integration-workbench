"""Generated read-only sync helpers with pagination cap."""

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
