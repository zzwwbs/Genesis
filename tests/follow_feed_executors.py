"""Executors for the follow-feed compile tests: one that records the context it was given."""

from __future__ import annotations

from typing import Any

SEEN: list[dict[str, Any]] = []


def record(invocation: Any) -> dict[str, Any]:
    """Keep each actor's view of the posts, and write nothing."""
    context = invocation.context
    data = getattr(context, "data", context) or {}
    SEEN.append(
        {
            "actors": tuple(invocation.actor_ids),
            "posts": [dict(post) for post in (data.get("posts") or ())],
        }
    )
    return {}
