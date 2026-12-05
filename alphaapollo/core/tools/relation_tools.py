"""Relation-extraction logic for the ``extract_relations`` tool.

Pure functions behind ``SpatialReasoningToolGroup.extract_relations`` (the @tool method that
holds the LLM). "Given a piece of text AND a set of entities, return the spatial relations
explicitly stated BETWEEN those entities."

Scope: entities are REQUIRED; a relation is kept when AT LEAST ONE endpoint is in the provided
set (the other endpoint is a 1-hop neighbour the caller folds into the query-critical set X). A
relation touching NONE of the given entities is ignored. The relation *label* is NOT restricted
to a fixed vocabulary (the WorldState contract's ``relation`` is a free string): the graph inverts
canonical opposites (left/right, front/behind), mirrors symmetric labels (near, same_position),
and leaves any other (asymmetric) label one-directional — so no in-scope relation is dropped or
wrongly mirrored. Canonical labels are a prompt *preference*, not a hard filter.
"""

from __future__ import annotations

import json
import re

from alphaapollo.utils.json_extract import extract_json_or_empty

# Direction labels the downstream graph knows how to invert (left_of<->right_of, ...). Offered to
# the LLM as preferred labels for consistency; NOT used to filter — other relations are kept too.
CANONICAL_RELATIONS = (
    "left_of",
    "right_of",
    "in_front_of",
    "behind",
    "near",
    "facing_toward",
    "same_position",
)

RELATION_EXTRACT_PROMPT = """You extract the spatial relations EXPLICITLY stated in a piece of text, \
that INVOLVE a given set of entities. A relation touching none of them is ignored. \
Questions, answer alternatives and hypothetical turns are NOT observed scene relations. \
For example, "is the cup left or right of the desk?" supplies NO relation. \
An observer turning left does NOT state that a target is left of that observer. \
Return an empty relations array when no object-to-object relation is explicitly asserted.

Entities (JSON array):
{entities}

Text:
{text}

Return ONLY a JSON object with one key:
- "relations": array of {{"subject": str, "relation": str, "object": str, "frame": str}} — \
ONLY relations explicitly stated in the text where AT LEAST ONE of "subject"/"object" is an entity \
from the list above (use EXACTLY those names as written; the OTHER endpoint may be a new entity it \
relates to). Ignore any relation that involves none of the listed entities. Never infer or guess. \
Prefer these canonical labels when they fit: {canonical}; otherwise use a short relation phrase \
that matches the text. \
"frame" is "world", "ego" (relative to a viewer/camera), or "image_<n>" when the statement is \
explicitly about what a specific image shows ("in image 2, the chair is left of the table" → \
"image_2"); omit it if the text does not say.

Output the JSON object and nothing else."""


def canonical_relation(value: str) -> str:
    """Normalize the depth-label alias only; preserve scope and other vocabulary."""
    value = str(value or "").strip()
    return "in_front_of" if value.lower() in {"front_of", "in_front_of"} else value


def coerce_relations(items) -> list[dict[str, str]]:
    """Keep well-formed relations (non-empty subject/relation/object); default frame; dedupe.

    No relation-vocabulary filter — the contract's ``relation`` is a free string.
    """
    out: list[dict[str, str]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        subject = str(item.get("subject") or "").strip()
        relation = canonical_relation(item.get("relation"))
        obj = str(item.get("object") or "").strip()
        frame = str(item.get("frame") or "world").strip().lower()
        if frame not in ("world", "ego") and not re.fullmatch(r"image_\d+", frame):
            frame = "world"  # world | ego | image_<n> (1-based); anything else defaults to world
        if not (subject and relation and obj):
            continue
        key = (subject.lower(), relation.lower(), obj.lower(), frame)
        if key in seen:
            continue
        seen.add(key)
        out.append({"subject": subject, "relation": relation, "object": obj, "frame": frame})
    return out


def extract_relations(text: str, entities, llm) -> list[dict[str, str]]:
    """One LLM call: text + entities → spatial relations involving those entities.

    ``entities`` is required — with no entities there is nothing to ask for. A relation is kept
    when AT LEAST ONE endpoint is in the provided list (the other endpoint is a 1-hop neighbour
    the caller folds into X); a relation with NEITHER endpoint in the list is ignored.
    """
    names = [str(e).strip() for e in (entities or []) if str(e).strip()]
    if not text or not text.strip() or not names:
        return []
    prompt = RELATION_EXTRACT_PROMPT.format(
        text=text, entities=json.dumps(names), canonical=", ".join(CANONICAL_RELATIONS)
    )
    raw = extract_json_or_empty(llm.get_action_from_gpt(prompt))
    allowed = {n.lower() for n in names}
    return [
        rel
        for rel in coerce_relations(raw.get("relations", []))
        if rel["subject"].lower() in allowed or rel["object"].lower() in allowed
    ]


__all__ = ["CANONICAL_RELATIONS", "RELATION_EXTRACT_PROMPT", "coerce_relations", "extract_relations"]
