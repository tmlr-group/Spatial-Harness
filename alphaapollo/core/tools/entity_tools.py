"""Entity-extraction logic for the ``extract_entities`` tool.

Pure functions behind ``SpatialReasoningToolGroup.extract_entities`` (the @tool method that
holds the LLM). Analogous to ``informalmath_verify.py`` behind the ``informalmath_verify`` tool:
this module is the logic, the group method is the registered tool. "Given a piece of text,
return the physical entities named in it."
"""

from __future__ import annotations

from alphaapollo.utils.json_extract import extract_json_or_empty

ENTITY_EXTRACT_PROMPT = """You extract the physical scene entities named in a piece of text.

Text:
{text}

Return ONLY a JSON object with one key:
- "entities": array of {{"name": str, "detect": str}} — every PHYSICAL object/thing explicitly \
named in the text. "name" is a short canonical noun phrase (e.g. "wooden dining table", "black \
sneaker"); "detect" is the 1-2 word common category a visual detector would recognize \
("black mesh office chair" -> "office chair", "stacked cardboard boxes" -> "cardboard box").
People count as physical entities ("person", "man in red shirt").
Annotation markers drawn ON the image (numbers, letters, x marks, circles, arrows) count as \
entities: when the text ties a marker to an object, keep them in one name ("white truck marked 1", \
detect "truck"); a bare marker ("the point marked X") becomes its own entity ("x mark").
EXCLUDE pure answers (yes/no/none), bare directions (left/right/up/down/front/behind), \
numbers, non-physical or abstract words, and words about the capture itself \
(image, video, photo, camera, view).

Output the JSON object and nothing else."""

# Answer tokens that are never scene objects.
_NON_REFERENTS = {
    "yes",
    "no",
    "none",
    "left",
    "right",
    "up",
    "down",
    "front",
    "back",
    "behind",
    "above",
    "below",
    "true",
    "false",
    "same",
    "different",
    # meta nouns about the capture itself, never scene objects
    "image",
    "images",
    "camera",
    "view",
    "views",
    "viewpoint",
    "viewpoints",
    "photo",
    "photos",
    "picture",
    "video",
    "videos",
    "object",
    "objects",
    "scene",
}


def clean_entities(items) -> tuple[list[str], dict[str, str]]:
    """Filter non-referents and dedupe (case-insensitive, first spelling wins).

    Returns (entities, detect_aliases) — the alias is the LLM's short detector-friendly
    category name, kept only when it actually differs from the entity name."""
    out: list[str] = []
    seen: set[str] = set()
    aliases: dict[str, str] = {}
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict):
            name, detect = str(item.get("name") or "").strip(), str(item.get("detect") or "").strip()
        else:
            name, detect = str(item or "").strip(), ""
        key = name.lower()
        if not name or key in _NON_REFERENTS or key in seen:
            continue
        seen.add(key)
        out.append(name)
        if detect and detect.lower() != key and detect.lower() not in _NON_REFERENTS:
            aliases[name] = detect
    return out, aliases


def extract_entities(text: str, llm) -> tuple[list[str], dict[str, str]]:
    """One LLM call: text → (physical scene entities, detector aliases), gated + deduped."""
    if not text or not text.strip():
        return [], {}
    raw = extract_json_or_empty(llm.get_action_from_gpt(ENTITY_EXTRACT_PROMPT.format(text=text)))
    return clean_entities(raw.get("entities", []))


__all__ = ["ENTITY_EXTRACT_PROMPT", "clean_entities", "extract_entities"]
