"""Bind explicitly supplied visual regions to text-resolved scene entities.

Some visual reasoning inputs identify an object with a supplied box or mask
instead of requiring open-vocabulary detection. This module keeps that input
contract generic: callers provide named regions, and the text channel resolves
which names the question actually mentions.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from alphaapollo.core.environments.spatial_reasoning.perception.geometry import Bbox
from alphaapollo.core.environments.spatial_reasoning.perception.graph import (
    FrameNode,
    FrameObservation,
    FrameWorldState,
    MetricPair,
    ObjectNode,
    PoseHypothesis,
)


@dataclass(frozen=True)
class VisualReference:
    """One externally supplied image region with a stable textual handle."""

    entity: str
    view_idx: int
    bbox: Bbox
    mask_rle: dict[str, Any] | None = None
    confidence: float = 1.0
    source: str = "input_region"


def coerce_visual_references(items: Sequence[Mapping[str, Any]]) -> list[VisualReference]:
    """Validate serialized visual references at the dataset-to-perception boundary."""
    references: list[VisualReference] = []
    for item in items:
        entity = str(item.get("entity") or "").strip()
        bbox = item.get("bbox")
        if not entity:
            raise ValueError("visual reference requires a non-empty entity handle")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError(f"{entity}: visual reference requires bbox=[x1,y1,x2,y2]")
        if not all(isinstance(value, int | float) for value in bbox):
            raise ValueError(f"{entity}: visual reference bbox must be numeric")
        if not all(math.isfinite(float(value)) for value in bbox):
            raise ValueError(f"{entity}: visual reference bbox must be finite")
        if float(bbox[2]) <= float(bbox[0]) or float(bbox[3]) <= float(bbox[1]):
            raise ValueError(f"{entity}: visual reference bbox must have positive area")
        view_idx = int(item.get("view_idx", 0))
        if view_idx < 0:
            raise ValueError(f"{entity}: visual reference view_idx must be non-negative")
        confidence = float(item.get("confidence", 1.0))
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError(f"{entity}: visual reference confidence must be in [0, 1]")
        mask_rle = item.get("mask_rle")
        if mask_rle is not None:
            if not isinstance(mask_rle, Mapping):
                raise ValueError(f"{entity}: visual reference mask_rle must be an object")
            size, counts = mask_rle.get("size"), mask_rle.get("counts")
            if (
                not isinstance(size, (list, tuple))
                or len(size) != 2
                or not all(isinstance(value, int) and value > 0 for value in size)
            ):
                raise ValueError(f"{entity}: visual reference mask_rle requires positive size=[height,width]")
            if not (
                isinstance(counts, str)
                and counts
                or isinstance(counts, (list, tuple))
                and counts
                and all(isinstance(value, int) and value >= 0 for value in counts)
            ):
                raise ValueError(f"{entity}: visual reference mask_rle has invalid counts")
            mask_rle = {"size": list(size), "counts": list(counts) if isinstance(counts, tuple) else counts}
        references.append(
            VisualReference(
                entity=entity,
                view_idx=view_idx,
                bbox=tuple(float(value) for value in bbox),
                mask_rle=mask_rle,
                confidence=confidence,
                source=str(item.get("source") or "input_region"),
            )
        )
    return references


def resolve_explicit_entities(text: str, candidates: Sequence[str]) -> list[str]:
    """Resolve externally supplied entity handles mentioned verbatim in text.

    This deliberately has no dataset vocabulary: labels, named regions, arrows,
    and other externally supplied visual handles all follow the same exact-text
    contract. It augments the VLM text parse when a caller supplies regions; it
    does not infer a supplied region from an arbitrary noun phrase.
    """
    seen: set[str] = set()
    matches: list[tuple[int, int, str]] = []
    for index, candidate in enumerate(candidates):
        name = str(candidate or "").strip()
        key = name.casefold()
        if not name:
            continue
        # A single textual handle may deliberately identify one supplied region
        # in each view. Resolve that handle once here; per-view uniqueness is
        # enforced later by ``resolve_visual_references``.
        if key in seen:
            continue
        seen.add(key)
        escaped = re.escape(name).replace(r"\ ", r"\s+")
        match = re.search(rf"(?<!\w){escaped}(?!\w)", str(text or ""), flags=re.IGNORECASE)
        if match is not None:
            matches.append((match.start(), index, name))
    return [name for _, _, name in sorted(matches)]


def resolve_visual_references(
    question: str,
    references: Sequence[VisualReference],
) -> list[VisualReference]:
    """Return question-mentioned supplied regions in textual order.

    This is text-side reference resolution, not a dataset-specific prompt or a
    detector fallback. A question that does not name a supplied handle cannot
    safely select a region and therefore fails closed.
    """
    by_name: dict[str, list[VisualReference]] = {}
    for reference in references:
        by_name.setdefault(reference.entity.casefold(), []).append(reference)
    if any(len({reference.view_idx for reference in grouped}) != len(grouped) for grouped in by_name.values()):
        raise ValueError("visual reference entity handles must be unique within a view")
    names = resolve_explicit_entities(question, [grouped[0].entity for grouped in by_name.values()])
    if not names:
        raise ValueError("question does not name a supplied visual reference")
    return [reference for name in names for reference in by_name[name.casefold()]]


def build_metric_state(
    references: Sequence[VisualReference],
    geometry: Mapping[str, Any],
) -> FrameWorldState:
    """Build a continuous single-view state from named region measurements.

    The contract is intentionally narrow: a vision tool measures supplied image
    regions, this function validates its named output, and the result is the
    normal ``FrameWorldState`` consumed by the grounded Reasoner.  No BEV is
    constructed here, so metric precision is not quantized before MuJoCo.
    """
    references = list(references)
    if not references:
        raise ValueError("metric state requires at least one visual reference")
    if any(reference.view_idx != 0 for reference in references):
        raise ValueError("metric state currently requires one image at view_idx=0")
    names = [reference.entity for reference in references]
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("metric state visual-reference entity handles must be unique")

    raw_regions = geometry.get("regions")
    if not isinstance(raw_regions, list) or len(raw_regions) != len(names):
        raise ValueError("metric state has incomplete region geometry")
    regions = {str(region.get("name") or ""): region for region in raw_regions if isinstance(region, Mapping)}
    if len(regions) != len(raw_regions) or set(regions) != set(names):
        raise ValueError("metric state geometry entity handles do not match visual references")

    observations: list[FrameObservation] = []
    for reference in references:
        region = regions[reference.entity]
        center = _triple(region.get("aabb_center_cam_m"), f"{reference.entity}.aabb_center_cam_m")
        extent = _triple(region.get("extent_cam_m"), f"{reference.entity}.extent_cam_m")
        x, y, z = center
        if z <= 0:
            raise ValueError(f"{reference.entity}: metric geometry lies behind the camera")
        observations.append(
            FrameObservation(
                entity=reference.entity,
                state="visible",
                bearing_deg=-math.degrees(math.atan2(x, z)),
                elevation_deg=-math.degrees(math.atan2(y, z)),
                depth_m=z,
                bbox=reference.bbox,
                width_m=float(region.get("width_m", extent[0])),
                height_m=float(region.get("height_m", extent[1])),
                aabb_center_cam_m=center,
                extent_cam_m=extent,
                horizontal_principal_extents_m=_pair(
                    region.get("horizontal_principal_extents_m"),
                    f"{reference.entity}.horizontal_principal_extents_m",
                ),
                geometry_point_count=int(region.get("point_count", 0)),
                confidence=float(region.get("confidence", reference.confidence)),
                source=str(region.get("source", reference.source)),
                input_reference=True,
            )
        )

    pairs: list[MetricPair] = []
    for raw_pair in geometry.get("pairs") or ():
        if not isinstance(raw_pair, Mapping):
            raise ValueError("metric state contains malformed pair geometry")
        subject, object_name = str(raw_pair.get("subject") or ""), str(raw_pair.get("object") or "")
        if subject not in regions or object_name not in regions or subject == object_name:
            raise ValueError("metric pair entity handles do not match visual references")
        pairs.append(
            MetricPair(
                view_idx=0,
                subject=subject,
                object=object_name,
                center_distance_m=_optional_float(raw_pair.get("center_distance_m")),
                surface_distance_m=_optional_float(raw_pair.get("surface_distance_m")),
                horizontal_distance_m=_optional_float(raw_pair.get("horizontal_distance_m")),
                vertical_distance_m=_optional_float(raw_pair.get("vertical_distance_m")),
                horizontal_surface_gap_m=_optional_float(raw_pair.get("horizontal_surface_gap_m")),
                vertical_surface_gap_m=_optional_float(raw_pair.get("vertical_surface_gap_m")),
                depth_surface_gap_m=_optional_float(raw_pair.get("depth_surface_gap_m")),
                clock_hour=int(raw_pair["clock_hour"]) if raw_pair.get("clock_hour") is not None else None,
                confidence=float(raw_pair.get("confidence", 1.0)),
                source=str(raw_pair.get("source", "metric_geometry")),
            )
        )

    return FrameWorldState(
        objects=tuple(ObjectNode(name=name) for name in names),
        frames=(
            FrameNode(
                name="Image 1",
                view_idx=0,
                inventory_complete=True,
                scanned=tuple(names),
                observations=tuple(observations),
            ),
        ),
        pose_hypotheses=(
            PoseHypothesis(
                view_idx=0,
                yaw_deg=0.0,
                dx=0.0,
                dy=0.0,
                source="input_camera",
                yaw_conf=1.0,
                pos_conf=1.0,
            ),
        ),
        metric_pairs=tuple(pairs),
    )


def compile_metric_scene(state: FrameWorldState) -> dict[str, Any]:
    """Compile continuous camera-frame geometry to the MuJoCo scene convention."""
    if len(state.frames) != 1:
        raise ValueError("metric scene compilation requires one camera frame")
    objects = []
    for observation in state.frames[0].observations:
        if observation.aabb_center_cam_m is None or observation.extent_cam_m is None:
            raise ValueError(f"{observation.entity}: missing metric geometry")
        x, y, z = observation.aabb_center_cam_m
        ex, ey, ez = observation.extent_cam_m
        objects.append(
            {
                "name": observation.entity,
                "center_m": [x, z, -y],
                "extent_m": [ex, ez, ey],
                "confidence": observation.confidence,
                "source": observation.source,
            }
        )
    return {
        "coordinate_convention": "x right, y forward, z up; metres",
        "camera": {"position_m": [0.0, 0.0, 0.0], "look_direction": [0.0, 1.0, 0.0]},
        "objects": objects,
        "measurements": [pair.model_dump() for pair in state.metric_pairs],
    }


def metric_context(state: FrameWorldState) -> str:
    """Serialize the continuous graph fields read by the fine-grained Reasoner."""
    if len(state.frames) != 1:
        raise ValueError("metric context requires one camera frame")
    objects = []
    for observation in state.frames[0].observations:
        item = {
            "name": observation.entity,
            "center_camera_m": observation.aabb_center_cam_m,
            "size_xyz_m": observation.extent_cam_m,
            "width_m": observation.width_m,
            "height_m": observation.height_m,
            "confidence": round(observation.confidence, 3),
        }
        objects.append(item)
    pairs = []
    for pair in state.metric_pairs:
        item = {
            "subject": pair.subject,
            "object": pair.object,
            "center_distance_m": pair.center_distance_m,
            "surface_clearance_m": pair.surface_distance_m,
            "horizontal_distance_m": pair.horizontal_distance_m,
            "vertical_distance_m": pair.vertical_distance_m,
            "clock_hour": pair.clock_hour,
            "confidence": round(pair.confidence, 3),
        }
        pairs.append(item)
    return json.dumps(
        {
            "coordinate_convention": "camera: +x right, +y down, +z forward; metres",
            "objects": objects,
            "pairs": pairs,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _triple(value: Any, field: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{field} must contain three coordinates")
    result = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{field} contains a non-finite coordinate")
    return result


def _pair(value: Any, field: str) -> tuple[float, float] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{field} must contain two values")
    result = tuple(float(item) for item in value)
    if not all(math.isfinite(item) and item >= 0 for item in result):
        raise ValueError(f"{field} contains an invalid extent")
    return result


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"invalid metric value {value!r}")
    return result


__all__ = [
    "VisualReference",
    "build_metric_state",
    "compile_metric_scene",
    "coerce_visual_references",
    "metric_context",
    "resolve_explicit_entities",
    "resolve_visual_references",
]
