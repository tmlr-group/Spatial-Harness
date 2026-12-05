"""Step 1 — scene-text parse + entity / relation / camera-pose extraction.

One LLM call splits context/query/query_operator; an inconsistent primary requirement gets
at most one text-only review. Tools then build the query-critical entity set
X — the query + answer choices + explicit selector spans (+ the stated shown subject). Context relations are
extracted among X in one focused call; X is never grown along them (entities harvested from
context relations tend to produce objects that are not in the scene). Per-image camera poses
are relative to image 0. Text only — images enter at the vision step.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from alphaapollo.core.environments.spatial_reasoning.perception.input_grounding import (
    resolve_explicit_entities,
)
from alphaapollo.core.environments.spatial_reasoning.perception.prompts import SCENE_TEXT_PARSE_PROMPT
from alphaapollo.utils.json_extract import extract_json_or_empty


class _VLM(Protocol):
    def get_action_from_gpt(self, obs: str, images: Any = None, engine_image_indices: Any = None) -> str: ...


class _ToolGroup(Protocol):
    def execute_tool(self, name: str, *args: Any, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class Rel:
    subject: str
    relation: str
    object: str
    source: str = "text"
    frame: str = "world"
    confidence: float = 1.0


@dataclass
class ParsedQuery:
    context: str
    query: str
    choices: list[str]
    entities: list[str]
    detect_aliases: dict[str, str] = field(default_factory=dict)  # entity → short detector category
    text_relations: list[Rel] = field(default_factory=list)
    camera_poses: list[dict] = field(
        default_factory=list
    )  # per-image {view_idx, yaw_deg?, dx?, dy?} vs image 0 (stated fields only)
    camera_pattern: str | None = None  # CAMERA_PATTERN letter A|B|C|D — the capture-semantics signal
    query_operator: str = "unknown"
    required_info: list[dict] = field(
        default_factory=list
    )  # [{class, span, role, span_verbatim}] — feeds the fallback router
    viewpoint_anchor: str | None = None
    contract_validation: dict[str, Any] = field(default_factory=dict)


def parse_question(
    question: str,
    choices: list[str],
    vlm: _VLM,
    toolgroup: _ToolGroup,
    *,
    n_images: int = 1,
    explicit_entity_handles: list[str] | None = None,
) -> ParsedQuery:
    """Scene-text parse (LLM) + entity / relation / camera-pose extraction (via tools).

    The structural split uses one LLM call, plus at most one consistency review. The entity set X is
    exactly the query-critical seed — query + answer choices + selector spans
    (``extract_entities``) plus the stated shown subject. Context relations are extracted among X;
    entities they connect to do NOT join X. Per-image camera poses come from
    ``extract_camera_poses`` (full question). ``explicit_entity_handles`` is
    an optional, generic text-side bridge for inputs that carry named visual
    annotations; only handles written verbatim in the question are admitted.
    """
    prompt = SCENE_TEXT_PARSE_PROMPT.format(question=question, choices=json.dumps(choices), n_images=n_images)
    raw, validation = _parse_consistent_contract(
        prompt,
        question,
        choices,
        vlm,
    )
    seed, detect_aliases = _extract_entities_via_tool(toolgroup, _entity_source_text(raw, choices, question))
    for handle in resolve_explicit_entities(question, explicit_entity_handles or ()):
        if all(handle.casefold() != entity.casefold() for entity in seed):
            seed.append(handle)
    subject = re.sub(r"^(?:the|a|an)\s+", "", str(raw.get("shown_subject") or "").strip(), flags=re.IGNORECASE)
    if subject and subject.lower() not in ("null", "none") and all(subject.lower() != e.lower() for e in seed):
        seed = [*seed, subject]  # the scene's stated center object is query-critical for layout
    keep: dict[str, str] = {}
    for name in seed:
        low = str(name).strip().lower()
        if low:
            keep.setdefault(low, str(name).strip())
    entities = list(keep.values())
    relation_dicts: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for rel in _extract_relations_via_tool(toolgroup, _relation_source_text(raw, question), entities):
        # the frame is part of the claim: "left_of in image 1" and "in image 2" are two
        # constraints in two camera frames, not duplicates
        key = (
            str(rel.get("subject") or "").strip().lower(),
            str(rel.get("relation") or "").strip().lower(),
            str(rel.get("object") or "").strip().lower(),
            str(rel.get("frame") or "world").strip().lower(),
        )
        if key[0] and key[2] and key not in seen:
            seen.add(key)
            relation_dicts.append(rel)
    camera_poses, camera_pattern = _extract_camera_poses_via_tool(toolgroup, question, n_images)
    parsed = build_parsed_query(
        raw,
        choices=choices,
        n_images=n_images,
        entities=entities,
        detect_aliases=detect_aliases,
        relation_dicts=relation_dicts,
        camera_poses=camera_poses,
        camera_pattern=camera_pattern,
        source_text="\n".join([question, *[str(choice) for choice in choices]]),
    )
    parsed.contract_validation = validation
    if validation["status"] == "unresolved":
        # A contradictory contract is not positive evidence that the map can answer it.
        # Preserve the extraction and let the capability router handle unknowns.
        span = parsed.query if _contains_span(question, parsed.query) else question
        parsed.required_info.append(
            {
                "class": "unsupported_other",
                "span": span,
                "role": "answer_condition",
            }
        )
    return parsed


# Only primary operators whose minimum answer requirement is unambiguous in the
# query schema. This is not a keyword classifier and never selects an answer.
_PRIMARY_REQUIREMENTS = {
    "distance": frozenset({"distance_order", "metric_geometry", "vertical_geometry"}),
    "orientation": frozenset({"object_orientation", "metric_geometry", "vertical_geometry", "image_plane"}),
    "camera_motion": frozenset({"camera_motion"}),
}
_QUERY_OPERATORS = frozenset(
    {
        "relation",
        "orientation",
        "perspective",
        "camera_motion",
        "distance",
        "count",
        "existence",
        "change",
        "identify",
        "measure",
        "navigate",
        "predict",
        "unknown",
    }
)


def primary_requirement_issues(raw: dict[str, Any], source_text: str) -> list[dict]:
    operator = str(raw.get("query_operator") or "").strip().casefold()
    expected = _PRIMARY_REQUIREMENTS.get(operator)
    if expected is None:
        return []
    atoms = _coerce_required_info(raw.get("required_info"), source_text=source_text)
    answers = {x["class"] for x in atoms if x["role"] == "answer_condition"}
    if answers & expected:
        return []
    rejected_spans = (
        [
            {"class": item.get("class"), "span": item.get("span"), "reason": "not_a_verbatim_source_span"}
            for item in (raw.get("required_info") or [])
            if isinstance(item, dict)
            and str(item.get("role") or "answer_condition").strip() == "answer_condition"
            and item.get("span")
            and not _contains_span(source_text, str(item["span"]))
        ]
        if isinstance(raw.get("required_info"), list)
        else []
    )
    return [
        {
            "code": "primary_operator_missing_answer_requirement",
            "operator": operator,
            "expected_any": sorted(expected),
            "observed_answer_classes": sorted(answers),
            "rejected_answer_spans": rejected_spans,
        }
    ]


def _parse_consistent_contract(prompt: str, question: str, choices: list[str], vlm: _VLM):
    """One text parse, at most one evidence-preserving consistency reconsideration.

    Either the operator or the requirement list can be wrong. The model must
    reconsider the source text; we never relabel a span from an operator alone.
    Transport failures propagate. An unresolved semantic conflict is recorded and
    routed through the unknown-capability policy by the caller.
    """
    source = "\n".join([question, *[str(choice) for choice in choices]])
    # An unreadable reply leaves the contract empty; entities, relations and camera poses
    # still come from the question text.
    original = extract_json_or_empty(vlm.get_action_from_gpt(prompt))
    issues = primary_requirement_issues(original, source)
    validation = {"status": "not_needed", "additional_parse_calls": 0, "initial_issues": issues, "final_issues": []}
    if not issues:
        return original, validation
    repair_prompt = (
        prompt + "\n\n[Contract consistency review]\n"
        "The previous text-only extraction has an internal inconsistency. Reread the "
        "ORIGINAL question and choices above. Either the primary operator or the "
        "requirement labels may be wrong: correct the erroneous field from the text, "
        "without assuming that the operator is authoritative. Preserve other supported "
        "requirements. Do not solve the question or infer visual facts. Return a complete "
        "JSON object using the same schema. A rejected span must be replaced by an exact "
        "contiguous quote from the original text, including its original word forms; do "
        "not repeat a paraphrase as evidence.\nPrevious JSON:\n"
        + json.dumps(original, ensure_ascii=False)
        + "\nValidation diagnostics:\n"
        + json.dumps(issues, ensure_ascii=False)
    )
    repaired = extract_json_or_empty(vlm.get_action_from_gpt(repair_prompt))
    remaining = primary_requirement_issues(repaired, source)
    atoms = _coerce_required_info(repaired.get("required_info"), source_text=source)
    reviewed_operator = str(repaired.get("query_operator") or "unknown").strip().casefold()
    if (
        not str(repaired.get("query") or "").strip()
        or reviewed_operator not in (_QUERY_OPERATORS - {"unknown"})
        or not any(x["role"] == "answer_condition" for x in atoms)
    ):
        remaining.append({"code": "incomplete_consistency_review"})
    resolved = not remaining
    validation.update(
        status="repaired" if resolved else "unresolved",
        additional_parse_calls=1,
        initial_contract=original,
        reviewed_contract=repaired,
        final_issues=remaining,
    )
    return (repaired if resolved else original), validation


def build_parsed_query(
    raw: dict[str, Any],
    *,
    choices: list[str],
    n_images: int,
    entities: list[str],
    relation_dicts: list[dict[str, Any]],
    camera_poses: list[dict[str, Any]],
    detect_aliases: dict[str, str] | None = None,
    camera_pattern: str | None = None,
    source_text: str | None = None,
) -> ParsedQuery:
    """Pure assembly from parsed scene JSON + the already-expanded entities / relations / poses."""
    return ParsedQuery(
        context=str(raw.get("context", "")).strip(),
        query=str(raw.get("query", "")).strip(),
        choices=list(choices),
        entities=list(dict.fromkeys(entities)),
        detect_aliases=dict(detect_aliases or {}),
        text_relations=_coerce_relations(relation_dicts),
        camera_poses=list(camera_poses),
        camera_pattern=camera_pattern,
        query_operator=str(raw.get("query_operator", "unknown")).strip() or "unknown",
        required_info=_coerce_required_info(
            raw.get("required_info"),
            source_text=source_text,
            query_operator=str(raw.get("query_operator") or "").strip().lower(),
            choices=list(choices) or (list(raw.get("choices")) if isinstance(raw.get("choices"), list) else []),
        ),
        viewpoint_anchor=_coerce_anchor(raw.get("viewpoint_anchor")),
    )


def _coerce_required_info(
    items: Any,
    *,
    source_text: str | None = None,
    query_operator: str | None = None,
    choices: list[str] | None = None,
) -> list[dict]:
    """Normalize requirement atoms; never delete a named capability.

    ``route_query`` owns the routing contract (unknown or malformed answer conditions fail
    closed), so every atom that names a class reaches it: a paraphrased span must not make
    an unsupported requirement vanish and send the question down the map path. When source
    text is available, ``span_verbatim`` records whether the span is a verbatim quote
    (after whitespace/case normalization). Only items naming no class are dropped — an
    extractor miss, which the router keeps on the main path.
    """
    if not isinstance(items, list):
        return []
    out: list[dict] = []
    seen: set[tuple[str, str, str]] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        cls = str(item.get("class") or "").strip().lower()
        span = str(item.get("span") or "").strip()
        role = str(item.get("role") or "answer_condition").strip()
        if not cls:
            continue
        normalized = {"class": cls, "span": span, "role": role}
        if source_text is not None:
            normalized["span_verbatim"] = _contains_span(source_text, span)
        key = tuple(normalized[field] for field in ("class", "span", "role"))
        if key not in seen:
            seen.add(key)
            out.append(normalized)
    relational_answers = {item["class"] for item in out if item["role"] == "answer_condition"} & {
        "horizontal_relation",
        "object_orientation",
        "perspective_transform",
        "directional_visibility",
        "distance_order",
        "relation_existence",
        "metric_geometry",
    }
    if relational_answers:
        normalized: list[dict] = []
        for item in out:
            if item["class"] != "scene_inventory" or item["role"] != "answer_condition":
                normalized.append(item)
                continue
            if str(query_operator or "").strip().lower() == "existence":
                normalized.append({**item, "class": "relation_existence"})
                continue
            if str(query_operator or "").strip().lower() != "count" or any(
                _contains_span(choice, item["span"]) for choice in (choices or [])
            ):
                continue
            normalized.append(item)
        out = normalized
    return out


def _contains_span(source_text: str, span: str) -> bool:
    normalize = lambda value: " ".join(str(value or "").casefold().split())
    return bool(normalize(span)) and normalize(span) in normalize(source_text)


def _coerce_anchor(value: Any) -> str | None:
    anchor = re.sub(r"^(?:the|a|an)\s+", "", str(value or "").strip(), flags=re.IGNORECASE)
    return anchor if anchor and anchor.lower() not in ("null", "none") else None


def _entity_source_text(raw: dict[str, Any], choices: list[str], question: str) -> str:
    """Text handed to extract_entities: query, answer options, and explicit selector spans.

    Selector spans recover context antecedents such as ``the counter`` in "go to the counter;
    will I face away from it?" without admitting every context noun into the query-critical
    entity set. Options come from the dataset when supplied, else from the scene parse.
    """
    query = str(raw.get("query", "")).strip() or str(question or "").strip()
    parsed = raw.get("choices")
    options = choices or (parsed if isinstance(parsed, list) else [])
    selectors = [
        str(item.get("span") or "").strip()
        for item in (raw.get("required_info") or [])
        if isinstance(item, dict) and str(item.get("role") or "").strip() == "referent_selector"
    ]
    parts = [query, *[str(c).strip() for c in options], *selectors]
    return "\n".join(dict.fromkeys(part for part in parts if part))


def _extract_entities_via_tool(toolgroup: _ToolGroup, text: str) -> tuple[list[str], dict[str, str]]:
    """Call the registered extract_entities tool; return (entities, detector aliases)."""
    if not text:
        return [], {}
    result = toolgroup.execute_tool("extract_entities", {"text": text})
    if not isinstance(result, dict):
        return [], {}
    entities = [str(e).strip() for e in (result.get("entities") or []) if str(e).strip()]
    raw_aliases = result.get("detect_aliases")
    aliases = {
        str(k).strip(): str(v).strip()
        for k, v in (raw_aliases.items() if isinstance(raw_aliases, dict) else ())
        if str(k).strip() and str(v).strip()
    }
    return entities, aliases


def _relation_source_text(raw: dict[str, Any], question: str) -> str:
    """Only declarative context is evidence; no fallback to a question/choices."""
    from .semantic_evidence import declarative_context

    return declarative_context(str(raw.get("context") or ""))


def _extract_relations_via_tool(toolgroup: _ToolGroup, text: str, entities: list[str]) -> list[dict[str, Any]]:
    """Call the registered extract_relations tool; return its relation dicts (empty on failure).

    Relations are extracted among the query-critical entities, so with no entities there is
    nothing to ask for — skip the call entirely.
    """
    if not text or not entities:
        return []
    result = toolgroup.execute_tool("extract_relations", {"text": text, "entities": list(entities)})
    relations = result.get("relations") if isinstance(result, dict) else None
    return list(relations or [])


def _extract_camera_poses_via_tool(
    toolgroup: _ToolGroup, text: str, n_images: int
) -> tuple[list[dict[str, Any]], str | None]:
    """Call the registered extract_camera_poses tool; return (pose hints, pattern letter)
    (empty/None on failure).

    Only meaningful with multiple images (poses are relative to image 0) — skip otherwise.
    """
    if not text or n_images <= 1:
        return [], None
    result = toolgroup.execute_tool("extract_camera_poses", {"text": text, "n_images": n_images})
    poses = result.get("poses") if isinstance(result, dict) else None
    pattern = result.get("pattern") if isinstance(result, dict) else None
    return list(poses or []), (str(pattern) if pattern else None)


def _coerce_relations(items: Any) -> list[Rel]:
    out: list[Rel] = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        subj = str(item.get("subject") or "").strip()
        from alphaapollo.core.tools.relation_tools import canonical_relation

        rel = canonical_relation(item.get("relation"))
        obj = str(item.get("object") or "").strip()
        if subj and rel and obj:
            out.append(
                Rel(
                    subject=subj,
                    relation=rel,
                    object=obj,
                    source="text",
                    frame=str(item.get("frame") or "world"),
                    confidence=float(item.get("confidence", 1.0)),
                )
            )
    return out


def parsed_query_to_dict(parsed: ParsedQuery) -> dict[str, Any]:
    """Lossless JSON form of a parsed query (the frozen query contract payload)."""
    from dataclasses import asdict

    return asdict(parsed)


__all__ = ["ParsedQuery", "Rel", "build_parsed_query", "parse_question", "parsed_query_to_dict"]
