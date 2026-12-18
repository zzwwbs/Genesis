"""The one heatwave feed rule no admitted operation expresses: the union."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _carrier(inputs: Mapping[str, Any], artifact: str) -> list[Any]:
    """The records of the current-round carrier named ``artifact``."""
    records: list[Any] = []
    for entry in inputs.values():
        if not isinstance(entry, Mapping) or entry.get("artifact_type") != artifact:
            continue
        value = entry.get("value")
        if isinstance(value, list | tuple):
            records.extend(value)
    return records


def union(invocation: Any) -> dict[str, Any]:
    """Followed posts in post order, then each new top-3 post in rank order."""
    context = getattr(invocation.context, "data", invocation.context)
    data = context if isinstance(context, Mapping) else {}
    state = data.get("state") if isinstance(data.get("state"), Mapping) else {}
    inputs = data.get("inputs") if isinstance(data.get("inputs"), Mapping) else {}
    posts = {str(post["id"]): dict(post) for post in (state.get("posts") or ())}
    followed = [dict(post) for post in _carrier(inputs, "followed-items")]
    seen = {str(post["id"]) for post in followed}
    home = list(followed)
    for ranked in _carrier(inputs, "top-repost-items"):
        key = str(ranked.get("key"))
        if key in seen or key not in posts:
            continue
        seen.add(key)
        home.append(dict(posts[key]))
    return {"home-feed": home}
