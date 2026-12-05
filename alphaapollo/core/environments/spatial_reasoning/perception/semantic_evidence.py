"""Evidence type checks; independent of dataset, answer options and scores."""

from __future__ import annotations
import re


def is_location_marker(name: str) -> bool:
    """Conservative lexical types for non-directional annotation/location handles.

    A marked physical object ("chair near mark 7") still has an intrinsic front.
    Directional arrows and marker pens are not classified as location handles.
    Any other name is not a location handle.
    """
    text = " ".join(str(name).casefold().replace("’", "'").split())
    text = re.sub(r"^(?:the|a|an)\s+", "", text)
    label = r"[\w'\"-]+"
    return bool(
        re.fullmatch(
            rf"(?:{label} (?:mark|marked point|marked location)|"
            rf"(?:mark|point|location|position|dot|cross) {label}|"
            r"(?:marked|marked reference|reference) (?:point|location|position)|"
            r"(?:x|cross) marker|x mark|cross mark)",
            text,
        )
    ) and not bool(re.search(r"\b(?:arrow|pen)\b", text))


def declarative_context(context: str) -> str:
    """Reject entire query/choice/hypothetical clauses, never answer them as facts.

    Deliberately conservative: uncertain text evidence can be omitted; inventing a
    spatial constraint is worse. Sentence-level filtering keeps independent premises.
    """
    kept = []
    for sentence in re.split(r"(?<=[.!?])\s+|[\r\n]+", str(context or "")):
        sentence = sentence.strip()
        if not sentence or "?" in sentence:
            continue
        if re.match(r"(?:\(?[A-H][).:]\s|choose\b|provide\b|answer\b|options?\b)", sentence, re.I):
            continue
        if re.match(r"(?:if|suppose|imagine|assuming|for someone|for a person)\b", sentence, re.I):
            continue
        if re.search(
            r"(?:^|[,;:]\s*)(?:what|which|where|how|whether|will|would|could|can|is|are|does|do)\b", sentence, re.I
        ):
            continue
        kept.append(sentence)
    return "\n".join(kept)


def missing_query_entities(entities, cognitive_map) -> list[str]:
    """A missing map point is unknown, never an out-of-view/absence observation."""
    represented = {
        " ".join(str(o.get("name", "")).casefold().split())
        for k in ("objects", "views")
        for o in cognitive_map.get(k, [])
    }
    return [str(e) for e in entities if " ".join(str(e).casefold().split()) not in represented]
