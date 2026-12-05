"""Capability router for the end-to-end spatial perceiver.

The scene-text VLM extracts atomic information requirements; it never chooses a route.
``route_query`` checks whether the compiled BEV represents every answer-condition capability.

The decision is expressed directly as ``use_perceiver: bool``. A false decision bypasses or
discards the generated state and leaves the original images for the downstream VLM. Richer
measurements that are discarded during compilation do not count as supported. Unknown or malformed
requirements fail closed. An empty extraction stays on the main perceiver path so an extractor miss
cannot disable the system's core competence. A confidently wrong state is outside this
router's reach: it checks what the map can represent, not whether the map is right.
"""

from __future__ import annotations

from dataclasses import dataclass, field

SUPPORTED = "supported"
NOT_REPRESENTABLE = "not_representable"
DISABLED = "disabled"  # implemented in part but not validated end to end

# Canonical atomic requirements. Compound questions emit every applicable class and pass only
# when all classes are SUPPORTED. This vocabulary is domain-oriented rather than benchmark-
# oriented; ``unsupported_other`` closes the open world without pretending the list is exhaustive.
CAPABILITY: dict[str, str] = {
    # Qualitative physical left/right/front/behind is represented by object positions.
    "horizontal_relation": SUPPORTED,
    # Object heading is separate from camera heading and image-plane orientation.
    "object_orientation": SUPPORTED,
    # A hypothetical observer/viewpoint change uses BEV positions and numeric facing.
    "perspective_transform": SUPPORTED,
    # Whether a target lies in the observer's facing direction is derivable from BEV
    # positions and heading. Physical occlusion remains a separate unsupported class.
    "directional_visibility": SUPPORTED,
    # Actual camera translation/yaw is represented by the ordered view poses.
    "camera_motion": SUPPORTED,
    # Nearer/farther ordering is directly available from mapped object positions.
    "distance_order": SUPPORTED,
    # Query-targeted perception can search for a named object and the BEV can represent
    # whether it satisfies a stated spatial relation. This is narrower than inventory.
    "relation_existence": SUPPORTED,
    # Numeric planar positions, metric depth, and numeric headings survive into the BEV.
    # This supports planar distances, coordinates, and angles; object extent/shape and
    # non-planar measurements are classified separately below.
    "metric_geometry": SUPPORTED,
    # The compiled map is query-targeted rather than a closed-world scene inventory:
    # an unmapped object is not evidence of absence, and counts need not be complete.
    "scene_inventory": NOT_REPRESENTABLE,
    # Upstream identity evidence is not exposed in reasoner-visible WorldState, so names
    # alone cannot establish that detections in separate views are the same object.
    "cross_view_identity": NOT_REPRESENTABLE,
    # Motion candidates exist upstream, but object movement/change is not validated end
    # to end and stays disabled.
    "object_change": DISABLED,
    # Color, material, text, and visual state are pixel-backed attributes discarded by
    # compilation; this also makes appearance-based referent selection unsupported.
    "appearance_state": NOT_REPRESENTABLE,
    # The BEV contract is SE(2): height, elevation, up/down motion, pitch, and roll are
    # not recoverable from its planar positions and yaw.
    "vertical_geometry": NOT_REPRESENTABLE,
    # Point objects have no region boundaries or occupied areas from which containment,
    # overlap, coverage, or disconnection could be established.
    "region_topology": NOT_REPRESENTABLE,
    # Pixels, bounding boxes, crop state, and per-view projections are absent, so screen
    # left/right must not be conflated with physical ground-plane left/right.
    "image_plane": NOT_REPRESENTABLE,
    # Physical visibility is dropped and the point map lacks occluder extents/line-of-
    # sight geometry; this class is for hidden/blocked/occluded questions, not the
    # supported facing-direction test above.
    "visibility_occlusion": NOT_REPRESENTABLE,
    # Objects are compiled as positioned points without contour, extent, size, area,
    # volume, curvature, or fit geometry.
    "shape_geometry": NOT_REPRESENTABLE,
    # WorldState is a flat object list and does not preserve part-of/component hierarchy.
    "part_structure": NOT_REPRESENTABLE,
    # Point proximity cannot establish touching, support, attachment, holding, or
    # collision without object extents and physical/contact state.
    "physical_contact_state": NOT_REPRESENTABLE,
    # A query-targeted sparse map does not guarantee complete scene coverage or explicit
    # grouping/symmetry structure needed for global rows, circles, or clusters.
    "layout_pattern": NOT_REPRESENTABLE,
    # Coordinates use a local arbitrary origin/axis and carry no compass, geographic,
    # address, or other global datum.
    "absolute_location": NOT_REPRESENTABLE,
    # There is no free-space model, obstacle extent, traversability constraint, or
    # connectivity graph for reachability and path planning.
    "path_reachability": NOT_REPRESENTABLE,
    # Hypothetical object manipulation requires editable state plus causal/physical
    # transition logic; a static map and disabled object-change path provide neither.
    "counterfactual_dynamics": NOT_REPRESENTABLE,
    # Future trajectories, collisions, and state changes require temporal dynamics or a
    # behavior model, neither of which is exposed to the reasoner.
    "future_prediction": NOT_REPRESENTABLE,
    # View index records input ordering, not necessarily real event time; no event
    # timeline or reliable timestamps survive compilation.
    "temporal_order": NOT_REPRESENTABLE,
    # Open-world safety valve: an unclassified spatial need has no positive map
    # capability proof and therefore fails closed to the image path.
    "unsupported_other": NOT_REPRESENTABLE,
}

_VALID_ROLES = frozenset({"answer_condition", "referent_selector"})


@dataclass(frozen=True)
class RouteDecision:
    use_perceiver: bool
    layer: str  # "capability" | "default" | "error"
    reason: str
    required_capabilities: tuple[str, ...] = field(default=())

    def as_dict(self) -> dict:
        return {
            "use_perceiver": self.use_perceiver,
            "layer": self.layer,
            "reason": self.reason,
            "required_capabilities": list(self.required_capabilities),
        }


def route_query(required_info: list[dict] | None) -> RouteDecision:
    """Capability routing — every atomic answer-condition requirement must be supported end to end.

    The VLM output is untrusted. One malformed, unknown, disabled, or unsupported
    answer-condition atom bypasses the perceiver. Referent selectors do not route: they
    guide upstream grounding, while the compiled BEV only needs to preserve the information
    required to decide the answer. ``referent_selector`` accidentally emitted as a class is
    likewise ignored.
    """
    labels, invalid = _validated_labels(required_info)
    if invalid:
        return RouteDecision(False, "default", invalid, labels)
    if not labels:
        return RouteDecision(
            True,
            "default",
            "no BEV capability requirements extracted; using the main perceiver path",
            (),
        )
    for lab in labels:
        cap = CAPABILITY.get(lab)
        if cap is None:
            return RouteDecision(
                False,
                "capability",
                f"unknown information requirement {lab!r}",
                labels,
            )
        if cap != SUPPORTED:
            return RouteDecision(
                False,
                "capability",
                f"{lab!r} is {cap} in the current perceiver contract",
                labels,
            )
    return RouteDecision(
        True,
        "capability",
        "all required capabilities are supported end to end",
        labels,
    )


def _canonical_label(value: object) -> str:
    return str(value or "").strip().lower()


def _validated_labels(required_info: list[dict] | None) -> tuple[tuple[str, ...], str | None]:
    if required_info is None:
        return (), None
    if not isinstance(required_info, list):
        return (), "required_info is not a list"
    labels: list[str] = []
    for index, item in enumerate(required_info):
        if not isinstance(item, dict):
            return tuple(dict.fromkeys(labels)), f"required_info[{index}] is not an object"
        label = _canonical_label(item.get("class"))
        span = str(item.get("span") or "").strip()
        role = str(item.get("role") or "answer_condition").strip()
        if role == "referent_selector":
            continue
        if not label or not span or role not in _VALID_ROLES:
            return tuple(dict.fromkeys(labels)), f"required_info[{index}] is malformed"
        if label == "referent_selector":
            continue
        labels.append(label)
    return tuple(dict.fromkeys(labels)), None


__all__ = [
    "CAPABILITY",
    "DISABLED",
    "NOT_REPRESENTABLE",
    "RouteDecision",
    "SUPPORTED",
    "route_query",
]
