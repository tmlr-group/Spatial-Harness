"""One visible-output boundary for policy actions and answer extraction."""

import re

_THINK_TAG = re.compile(r"<\s*(/?)\s*think\s*>", re.IGNORECASE)


def visible_text(text: str | None) -> str:
    """Remove nested thought spans; an unclosed opening hides the remaining text."""
    raw = text or ""
    pieces, depth, cursor = [], 0, 0
    for match in _THINK_TAG.finditer(raw):
        if depth == 0:
            pieces.append(raw[cursor : match.start()])
        if match.group(1):
            depth = max(0, depth - 1)
        else:
            depth += 1
        cursor = match.end()
    if depth == 0:
        pieces.append(raw[cursor:])
    return "".join(pieces)


def has_unclosed_thought(text: str | None) -> bool:
    depth = 0
    for match in _THINK_TAG.finditer(text or ""):
        depth = max(0, depth - 1) if match.group(1) else depth + 1
    return depth > 0
