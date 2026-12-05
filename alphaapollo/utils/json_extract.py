"""JSON extraction from LLM responses (a util — not a tool)."""

from __future__ import annotations

import json
import re
from typing import Any


class ReplyParseError(ValueError):
    """A model reply that contains no parseable JSON object."""


_THINK_TAG = re.compile(r"<\s*(/?)\s*think\s*>", re.IGNORECASE)


def _visible(text: str) -> str:
    """Text outside (nested, any-case) thought spans; an unclosed opening hides the rest
    (the boundary of ``spatial_reasoning.utils.visible_text``)."""
    pieces, depth, cursor = [], 0, 0
    for match in _THINK_TAG.finditer(text):
        if depth == 0:
            pieces.append(text[cursor : match.start()])
        depth = max(0, depth - 1) if match.group(1) else depth + 1
        cursor = match.end()
    if depth == 0:
        pieces.append(text[cursor:])
    return "".join(pieces)


def extract_json(text: str) -> dict[str, Any]:
    """The first JSON object in the visible part of an LLM response (thought spans removed).

    A reply without one raises ``ReplyParseError``: an unreadable reply is a failed call,
    never an empty answer."""
    cleaned = _visible(str(text or "")).strip()
    start = cleaned.find("{")
    if start != -1:
        try:
            value, _ = json.JSONDecoder().raw_decode(cleaned, start)
        except json.JSONDecodeError:
            value = None
        if isinstance(value, dict):
            return value
    raise ReplyParseError(f"model reply contains no JSON object: {cleaned[:200]!r}")


# Perception replies without a JSON object, in order (a worker process runs one case;
# spatial_harness/common/perception.py keeps them as <case>/unreadable_replies.json).
UNREADABLE_REPLIES: list[str] = []


def extract_json_or_empty(text: str) -> dict[str, Any]:
    """``extract_json`` for perception replies: a reply without a JSON object reads as ``{}``
    and the caller's defaults apply. Each one is recorded in ``UNREADABLE_REPLIES``."""
    try:
        return extract_json(text)
    except ReplyParseError as exc:
        UNREADABLE_REPLIES.append(str(exc))
        return {}


__all__ = ["ReplyParseError", "UNREADABLE_REPLIES", "extract_json", "extract_json_or_empty"]
