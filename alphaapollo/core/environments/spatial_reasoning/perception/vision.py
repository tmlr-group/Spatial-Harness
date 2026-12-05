"""Per-(entity, image) vision observations.

Calls the image-parser detector, depth, and orientation tools and returns camera-frame
observations (bbox, depth, facing, confidence) plus per-view intrinsics. Camera poses are
NOT needed here; world-frame projection happens once cameras are solved.

Assumed tool-result contracts (the running MCP backends must match):
  detect_objects   -> {"bboxes": [{"name": str, "bbox": [x1,y1,x2,y2], "confidence": float}, ...]}
  estimate_depth   -> {"intrinsics": {"fx","fy","cx","cy"}, "depths": [float per input bbox]}
  orient_any_raw   -> {"phi_deg": float, "has_front_conf": float}
A tool result with score == 0 is a technical failure and raises (``tool_payload``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from alphaapollo.core.environments.spatial_reasoning.perception.geometry import Bbox, bbox_iou
from alphaapollo.core.environments.spatial_reasoning.perception.input_grounding import VisualReference

_DEDUPE_IOU = 0.92
_ORIENT_MIN_CONF = 0.5
_RERANK_MIN_SCORE = 0.5  # semantic label bindings below this are noise, not recall (false-visible guard)


class _ToolGroup(Protocol):
    def execute_tool(self, name: str, *args: Any, **kwargs: Any) -> Any: ...
    def get_tool(self, name: str) -> Any: ...


@dataclass(frozen=True)
class Observation:
    entity: str
    view_idx: int
    bbox: Bbox
    depth_m: float | None
    facing_cam: float | None
    confidence: float
    source: str = "detector"
    from_visual_reference: bool = False


def observe(
    image_refs: Sequence[str],
    entities: Sequence[str],
    toolgroup: _ToolGroup,
    binding_sink: dict | None = None,
    detect_aliases: Mapping[str, str] | None = None,
    visual_references: Sequence[VisualReference] = (),
) -> tuple[list[Observation], dict[int, dict[str, float]]]:
    """Run detect → depth → orient per view; return observations + per-view intrinsics.

    Detector labels that don't literally match an entity name are reconciled through the
    ``match_object_semantics`` reranker when it is served (synonyms/plurals/compound spans —
    "armchair" → "chair"); ``binding_sink[(view_idx, entity)]`` records reranker bindings
    ``{"label", "score"}`` so the identity layer can carry their provenance.

    ``detect_aliases`` (entity → short category name, LLM-produced at text parse) drives one
    recall retry per view: entities whose full phrase yielded no box are re-asked by their
    alias — the generative detector grounds "office chair" where "black mesh office chair"
    came back empty. An alias is ambiguous, and skipped, when it is another entity's own
    name or when several entities share it ("red chair" and "blue chair" → "chair": a chair
    box cannot say which one it is); ``binding_sink["ambiguous_aliases"]`` records the skip.
    Explicit ``visual_references`` replace detector localization only for their named
    entity/view pairs; the depth and orientation tools still measure their boxes.
    """
    from .semantic_evidence import is_location_marker

    observations: list[Observation] = []
    intrinsics_by_view: dict[int, dict[str, float]] = {}
    name_index = {e.strip().lower(): e.strip() for e in entities}
    supplied_by_view: dict[int, dict[str, VisualReference]] = {}
    for reference in visual_references:
        entity = name_index.get(reference.entity.casefold())
        if entity is None:
            continue
        by_name = supplied_by_view.setdefault(reference.view_idx, {})
        if entity.casefold() in by_name:
            raise ValueError(f"duplicate visual reference for {entity!r} in view {reference.view_idx}")
        by_name[entity.casefold()] = reference

    for view_idx, image_ref in enumerate(image_refs):
        supplied = supplied_by_view.get(view_idx, {})
        detector_entities = [entity for entity in entities if entity.casefold() not in supplied]
        raw = detect_boxes(toolgroup, image_ref, detector_entities) if detector_entities else None
        if raw is not None and binding_sink is not None:
            # a successful scan with ZERO boxes is absence evidence, not a failure —
            # the frame layer needs the distinction for closed-world inventories
            binding_sink.setdefault("detect_ok_views", set()).add(view_idx)
        detections = _dedupe(raw or [])
        rebound = _reconcile_labels(toolgroup, detections, list(entities), name_index)

        pairs: list[tuple[dict[str, Any], str]] = [
            (
                {
                    "name": entity,
                    "bbox": list(reference.bbox),
                    "confidence": reference.confidence,
                    "source": reference.source,
                    "input_reference": True,
                },
                entity,
            )
            for entity in entities
            if (reference := supplied.get(entity.casefold())) is not None
        ]
        for det in detections:
            label = str(det.get("name", "")).strip().lower()
            entity = name_index.get(label)
            rerank_score: float | None = None
            if entity is None and _canonical(label) in rebound:
                entity, rerank_score = rebound[_canonical(label)]
            if entity is None or entity.casefold() in supplied or _as_bbox(det.get("bbox")) is None:
                continue  # label outside the queried set / malformed box
            if rerank_score is not None and binding_sink is not None:
                # Several detections in one view can bind to the entity; keep the weakest,
                # which is what the identity layer reports across views.
                previous = binding_sink.get((view_idx, entity))
                if previous is None or rerank_score < previous["score"]:
                    binding_sink[(view_idx, entity)] = {"label": label, "score": rerank_score}
            pairs.append((det, entity))

        covered = {e.lower() for _, e in pairs}
        sharing: dict[str, set[str]] = {}
        for ent, alias in (detect_aliases or {}).items():
            el, al = str(ent).strip().lower(), str(alias).strip().lower()
            if al and el in name_index and al != el and al not in name_index:
                sharing.setdefault(al, set()).add(name_index[el])
        alias_to_entity = {
            al: next(iter(ents))
            for al, ents in sharing.items()
            if len(ents) == 1 and next(iter(ents)).lower() not in covered
        }
        ambiguous = {
            al: sorted(ents)
            for al, ents in sharing.items()
            if len(ents) > 1 and any(e.lower() not in covered for e in ents)
        }
        if ambiguous and binding_sink is not None:
            binding_sink.setdefault("ambiguous_aliases", {})[view_idx] = ambiguous
        if alias_to_entity:
            for det in _dedupe(detect_boxes(toolgroup, image_ref, sorted(alias_to_entity)) or []):
                entity = alias_to_entity.get(str(det.get("name", "")).strip().lower())
                if entity is not None and _as_bbox(det.get("bbox")) is not None:
                    pairs.append((det, entity))
        if not pairs:
            continue

        intrinsics, depths = _depth(
            toolgroup.execute_tool("estimate_depth", {"image_ref": image_ref, "bboxes": [d["bbox"] for d, _ in pairs]})
        )
        if intrinsics:
            intrinsics_by_view[view_idx] = intrinsics
        for di, (det, entity) in enumerate(pairs):
            bbox = _as_bbox(det.get("bbox"))
            depth_m = depths[di] if di < len(depths) else None
            facing = (
                None
                if is_location_marker(entity)
                else _orient(
                    toolgroup.execute_tool("orient_any_raw", {"image_ref": image_ref, "bbox_xyxy": list(bbox)})
                )
            )
            observations.append(
                Observation(
                    entity=entity,
                    view_idx=view_idx,
                    bbox=bbox,
                    depth_m=depth_m,
                    facing_cam=facing,
                    confidence=float(det.get("confidence", 1.0)),
                    source=str(det.get("source") or "detector"),
                    from_visual_reference=bool(det.get("input_reference")),
                )
            )
    return observations, intrinsics_by_view


def detect_boxes(toolgroup: _ToolGroup, image_ref: str, entities: list[str]) -> list[dict[str, Any]] | None:
    """Detector boxes for ``entities`` in one image; ``_dedupe`` arbitrates overlaps.

    [] = the detector scanned successfully and found zero boxes; None = no scan. A failed
    detector call raises (``tool_payload``).
    """
    result = tool_payload(toolgroup.execute_tool("detect_objects", {"image_ref": image_ref, "object_names": entities}))
    return [b for b in (result.get("bboxes") or []) if isinstance(b, dict)] if result else None


def _reconcile_labels(
    toolgroup: _ToolGroup,
    detections: list[dict[str, Any]],
    entities: list[str],
    name_index: dict[str, str],
) -> dict[str, tuple[str, float]]:
    """Unmatched detector labels → entity names via the reranker (one call per view).

    Returns {canonical label: (entity, match score)}, keyed by the server's normalization
    (whitespace collapsed, case folded) so spellings that differ only in spacing share one
    decision. Empty when the tool is not served or every
    label matched literally — reconciliation is a recall bonus, never a gate. A failed call
    raises like every other tool failure.
    """
    unmatched = [
        lab
        for lab in dict.fromkeys(str(d.get("name", "")).strip().lower() for d in detections)
        if lab and lab not in name_index
    ]
    if not unmatched or toolgroup.get_tool("match_object_semantics") is None:
        return {}
    queries: dict[str, str] = {}
    for label in unmatched:
        queries.setdefault(_canonical(label), label)
    result = tool_payload(
        toolgroup.execute_tool(
            "match_object_semantics", {"queries": list(queries.values()), "candidates": list(entities)}
        )
    )
    # The server returns whitespace-collapsed strings; map them back to our keys.
    candidates = {_canonical(key): entity for key, entity in name_index.items()}
    out: dict[str, tuple[str, float]] = {}
    for m in result.get("matches") or []:
        if not isinstance(m, dict) or not m.get("matched"):
            continue
        entity = candidates.get(_canonical(m.get("candidate")))
        query = _canonical(m.get("query"))
        score = float(m.get("score")) if isinstance(m.get("score"), (int, float)) else 0.0
        if entity and query in queries and score >= _RERANK_MIN_SCORE:
            out[query] = (entity, score)
    return out


def _canonical(text: Any) -> str:
    """The reranker server's string normalization: whitespace collapsed, case folded."""
    return " ".join(str(text or "").split()).lower()


def _depth(raw: Any) -> tuple[dict[str, float], list[float | None]]:
    result = tool_payload(raw)
    intr = result.get("intrinsics") if isinstance(result.get("intrinsics"), dict) else {}
    raw_depths = result.get("depths") or []
    depths = [float(d) if isinstance(d, (int, float)) else None for d in raw_depths]
    return {k: float(v) for k, v in intr.items() if isinstance(v, (int, float))}, depths


def _orient(raw: Any) -> float | None:
    result = tool_payload(raw)
    phi, conf = result.get("phi_deg"), result.get("has_front_conf", 1.0)
    if isinstance(phi, (int, float)) and float(conf or 0.0) >= _ORIENT_MIN_CONF:
        return float(phi)
    return None


# Detector boxes that are not boxes (non-finite, or x2 <= x1 / y2 <= y1: the depth service's
# own rule), dropped before measurement; spatial_harness/common/perception.py keeps them as
# <case>/invalid_boxes.json (a worker process runs one case).
INVALID_BOXES: list[dict[str, Any]] = []


def _valid_box(bbox: Bbox) -> bool:
    x1, y1, x2, y2 = bbox
    return all(math.isfinite(v) for v in bbox) and x2 > x1 and y2 > y1


def _dedupe(detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Within-view NMS at 0.92 IoU per normalized name.
    An invalid box is dropped (recorded in ``INVALID_BOXES``); the view's other boxes
    are still measured."""
    by_name: dict[str, list[dict[str, Any]]] = {}
    for det in sorted(detections, key=lambda d: float(d.get("confidence", 0.0)), reverse=True):
        bbox = _as_bbox(det.get("bbox"))
        if bbox is None:
            continue
        if not _valid_box(bbox):
            INVALID_BOXES.append({"name": det.get("name"), "bbox": list(det.get("bbox"))})
            continue
        key = str(det.get("name", "")).strip().lower()
        kept = by_name.setdefault(key, [])
        if not any(bbox_iou(bbox, _as_bbox(k["bbox"])) >= _DEDUPE_IOU for k in kept):
            kept.append(det)
    return [d for group in by_name.values() for d in group]


def _as_bbox(value: Any) -> Bbox | None:
    if isinstance(value, (list, tuple)) and len(value) == 4 and all(isinstance(v, (int, float)) for v in value):
        return (float(value[0]), float(value[1]), float(value[2]), float(value[3]))
    return None


def tool_payload(result: Any) -> dict[str, Any]:
    """The payload of one measurement-tool result.

    ``None`` (the tool is not served) is an empty measurement. Any unsuccessful result is a
    technical failure and raises: a malformed result, a structured infrastructure error, or
    score 0 (a service error)."""
    from alphaapollo.core.tools.failures import ToolInfrastructureError

    if result is None:
        return {}
    if not isinstance(result, dict):
        raise ToolInfrastructureError(f"malformed tool result: {type(result).__name__}")
    if result.get("infrastructure_error") or result.get("failed_entities"):
        raise ToolInfrastructureError(str(result.get("infrastructure_error") or result["failed_entities"]))
    if float(result.get("score", 1) or 0) <= 0:
        raise ToolInfrastructureError(
            str(result.get("error") or result.get("text_result") or "tool returned score 0")[:400]
        )
    return result


__all__ = ["Observation", "detect_boxes", "observe", "tool_payload"]
