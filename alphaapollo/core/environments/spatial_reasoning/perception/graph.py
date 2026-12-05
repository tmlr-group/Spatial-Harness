"""Frame-anchored world state — the factored scene representation.

The world state is the MEASUREMENT GRAPH, not a solved global picture:

  W = ( objects O, frames F, observations Θ, pose hypotheses T, identities implicit in Θ )

Each frame is one image's egocentric local state (camera at origin, optical axis = 0°
bearing, CCW+ / left positive). Frames are glued by pose hypotheses — ALL measurement
sources are kept as parallel candidates with per-component confidences; nothing is
arbitrated at build time. Global charts (the BEV cogmap, MuJoCo scene) are compiled on
demand by ``compile.compile_frame_state`` — a lossy projection of this state, never
the state itself. Motion edges and consistency notes are DERIVED from loop residuals
(``derive``), which is also where "the map disagrees with itself" becomes data
instead of silent corruption.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

FRAME_SCHEMA_VERSION = "frame-v1"

# Relation names shared by the Perceiver stages. The compiled map consumes the pair relations
# in MAP_PAIR_RELATIONS; "near" has no direction and "behind" claims are too unreliable to use.
LATERAL_RELATIONS = ("left_of", "right_of")
MAP_PAIR_RELATIONS = ("left_of", "right_of", "in_front_of")

_cfg = ConfigDict(extra="forbid", frozen=True, validate_assignment=True)


@dataclass(frozen=True)
class Tunables:
    """Thresholds shared across perception modules; module-specific constants stay next to
    the code that uses them.

    max_query_pairs: probe budget per item (query-critical pair probes).
    center_bearing_deg: |bearing| below this counts as "on the optical axis" (axial rule).
    lateral_contradiction_deg: a VLM lateral claim fighting a ≥this signed detector
        bearing gap is dropped (recorded in consistency_notes, never silently).
    """

    max_query_pairs: int = 8
    center_bearing_deg: float = 18.0
    lateral_contradiction_deg: float = 15.0


TUNABLES = Tunables()


class FrameObservation(BaseModel):
    """One (frame, entity) egocentric measurement — the most reliable layer of the state.

    ``state`` semantics: visible = seen by detector and/or VLM; absent = the frame WAS
    scanned for this entity and it is not there (closed-world per frame — the key to
    existence questions); unknown = the scan itself failed, absence claims are off-limits.
    """

    model_config = _cfg
    entity: str
    state: Literal["visible", "absent", "unknown"] = "visible"
    bearing_deg: float | None = None  # CCW+ off the optical axis (left positive)
    bearing_bin: str | None = None  # coarse VLM bin when no detector: left|center|right
    elevation_deg: float | None = None  # up positive — vertical relations live here
    depth_m: float | None = None
    depth_rank: int | None = None  # VLM ordinal (1 = nearest), fallback radius cue
    facing_cam_deg: float | None = None  # Orient-Anything phi: 0 = front toward camera
    facing_bin: str | None = None  # VLM: toward|away|left|right
    bbox: tuple[float, float, float, float] | None = None  # image-plane questions read this
    width_m: float | None = None  # physical extent from bbox × depth / f (metric only)
    height_m: float | None = None
    aabb_center_cam_m: tuple[float, float, float] | None = None
    extent_cam_m: tuple[float, float, float] | None = None
    horizontal_principal_extents_m: tuple[float, float] | None = None
    geometry_point_count: int | None = None
    confidence: float = 1.0
    source: str = "detector"  # detector | vlm | fused
    input_reference: bool = False  # externally supplied region, not rediscovered detection


class FrameNode(BaseModel):
    """One image's local state: camera at origin plus everything measured in it."""

    model_config = _cfg
    name: str  # "Image 1" …
    view_idx: int
    inventory_complete: bool = False  # detector AND VLM both scanned this frame
    scanned: tuple[str, ...] = ()  # entity names the scan covered (closed world w.r.t. these)
    fov_deg: float | None = None  # horizontal field of view (from intrinsics)
    observations: tuple[FrameObservation, ...] = ()
    # (a, rel, b) VLM claims as seen in THIS image: left_of/right_of order the two objects in
    # the photo (their bearings), in_front_of/behind order their distance from this camera
    pairwise: tuple[tuple[str, str, str], ...] = ()
    # (a, rel, b) lateral claims judged ACROSS images (b was not visible here), expressed
    # along THIS camera's physical left/right axis rather than in the photo
    camera_pairwise: tuple[tuple[str, str, str], ...] = ()
    note: str = ""  # one-clause momentary action/arrangement state


class PoseHypothesis(BaseModel):
    """One measurement source's opinion of frame ``view_idx``'s pose RELATIVE TO FRAME 0.

    Parallel hypotheses per frame are the point — yaw, x and y each select their own
    highest-confidence measured value. None means unknown, not zero. ``pos_conf``
    applies only to axes this hypothesis actually supplies; a complete selected
    position has the minimum confidence of its x and y sources (zero if either is
    missing). Every losing measurement stays visible to readers and diagnostics.
    """

    model_config = _cfg
    view_idx: int
    yaw_deg: float | None = None  # CCW+ relative to frame 0
    dx: float | None = None  # world cells rel frame 0 (anchor faces up)
    dy: float | None = None
    source: str = "default"  # text | landmark | reloc3r | vlm_motion | default
    yaw_conf: float = 0.0
    pos_conf: float = 0.0
    # Explicit text equality: position(view_idx) == position(position_equal_to).
    # Inherited coordinates keep their measurement confidence, never text .95.
    position_equal_to: int | None = None


class ObjectNode(BaseModel):
    """Global identity. ``observed=False`` marks a text-mentioned entity no frame found —
    explicit "we looked" rather than silent absence."""

    model_config = _cfg
    name: str
    attrs: dict[str, str] = {}  # query-conditioned appearance ("color": "red")
    observed: bool = True


class TextEdge(BaseModel):
    model_config = _cfg
    subject: str
    relation: str
    object: str
    scope: str = "world"  # "world" | "frame:<view_idx>" — text keeps its frame scope
    confidence: float = 1.0
    source: str = "text"  # text | probe_cross — stated text always outranks probes


class IdentityRecord(BaseModel):
    """Cross-frame identity binding for one object: which frames saw it, how the detector
    labels were bound to the entity name (exact name vs reranker semantic match), and whether
    any frame held multiple candidate detections (twin ambiguity — kept, not merged away)."""

    model_config = _cfg
    object: str
    sightings: tuple[tuple[int, int], ...] = ()  # (view_idx, detection_count)
    binding: str = "name"  # name | reranker
    confidence: float = 0.9
    ambiguous: bool = False  # some frame held ≥2 candidate detections


class MotionEdge(BaseModel):
    """Derived: the same object's observations disagree across frames beyond what the
    pose hypotheses explain, while co-visible anchors agree → the object moved."""

    model_config = _cfg
    entity: str
    from_view: int
    to_view: int
    residual: float  # grid cells (degrees when bearing-only, bin steps when bin-only)
    residual_kind: str = "cells"  # cells | degrees | bins
    anchors: int = 0  # co-visible control objects backing the verdict
    verdict: Literal["moved", "stationary", "unknown"] = "unknown"
    confidence: float = 1.0  # anchored verdicts high; pose-only verdicts low
    evidence: str = ""


class MetricPair(BaseModel):
    """Query-region geometry measured in one camera frame.

    Camera coordinates follow the image-tool convention: +x right, +y down,
    +z forward. Pair measurements stay in the measurement graph so the metric
    engine can compile a continuous scene without treating a BEV projection as truth.
    """

    model_config = _cfg
    view_idx: int
    subject: str
    object: str
    center_distance_m: float | None = None
    surface_distance_m: float | None = None
    horizontal_distance_m: float | None = None
    vertical_distance_m: float | None = None
    horizontal_surface_gap_m: float | None = None
    vertical_surface_gap_m: float | None = None
    depth_surface_gap_m: float | None = None
    clock_hour: int | None = None
    confidence: float = 1.0
    source: str = "metric_geometry"


class FrameWorldState(BaseModel):
    model_config = _cfg
    schema_version: Literal["frame-v1"] = FRAME_SCHEMA_VERSION
    objects: tuple[ObjectNode, ...] = ()
    frames: tuple[FrameNode, ...] = ()
    pose_hypotheses: tuple[PoseHypothesis, ...] = ()
    text_relations: tuple[TextEdge, ...] = ()
    identities: tuple[IdentityRecord, ...] = ()
    motions: tuple[MotionEdge, ...] = ()
    metric_pairs: tuple[MetricPair, ...] = ()
    consistency_notes: tuple[str, ...] = ()  # "pose between F1,F3 suspect: all residuals large"
    query_pairs: tuple[tuple[str, str], ...] = ()  # query-critical pairs (probe stage) — layout margin prior
    grid_range: tuple[int, int] = (0, 9)
    grid_scale: float = 1.0

    def frame(self, view_idx: int) -> FrameNode | None:
        return next((f for f in self.frames if f.view_idx == view_idx), None)

    def observations_of(self, entity: str) -> list[tuple[int, FrameObservation]]:
        low = entity.lower()
        return [(f.view_idx, o) for f in self.frames for o in f.observations if o.entity.lower() == low]


__all__ = [
    "FRAME_SCHEMA_VERSION",
    "FrameNode",
    "FrameObservation",
    "FrameWorldState",
    "IdentityRecord",
    "MetricPair",
    "MotionEdge",
    "ObjectNode",
    "PoseHypothesis",
    "TextEdge",
]
