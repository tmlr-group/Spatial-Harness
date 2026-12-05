"""Evidence fusion — multi-source, multi-view, confidence-weighted (pure code).

Every visible observation is a candidate, weighted by (its own confidence) × (a source
prior) × (the pose confidence of the frame that saw it) × (a metric bonus when measured
depth backed the ray).

POSITIONS take each object's single highest-weight ray. A cross-view weighted median
would blur per-view depth-scale errors into every pair relation, and forcing one coherent
reference view would swap good central observations for poor edge-of-FOV ones (detector
confidence tracks measurement quality, so the max-weight ray is the best measurement).

FACINGS fuse by weighted vote over 90° bins refined by an in-bin circular mean — a facing
is a per-object quantity with no cross-view cancellation to protect, so pooling votes
across views is safe.

Dominance rule: metric rays (bearing+depth) silence ordinal rays (bin + rank radius) for
the same object. Facings use only the orientation tool's numeric angle; VLM facing bins
cast no vote.

A ray needs its camera: positions come only from views whose position and heading are
both measured (an unknown view's chart pose is a placeholder, so an object seen only
there stays off the map), facings only from views whose heading is measured. A VLM depth
rank is read on its own image's metric scale (``rank_ranges``), never as a fixed number
of cells beside metres.

Nothing here knows about any dataset — every weight comes from the graph itself.
"""

from __future__ import annotations

import math

from alphaapollo.core.environments.spatial_reasoning.perception.derive import (
    pose_component_known,
    position_confidence,
    select_pose_components,
)
from alphaapollo.core.environments.spatial_reasoning.perception.graph import (
    FrameNode,
    FrameObservation,
    FrameWorldState,
)
from alphaapollo.core.environments.spatial_reasoning.perception.geometry import polar_to_world

# keys = FrameObservation.source values ("fused" = detector box the VLM confirmed)
SOURCE_PRIOR = {"detector": 1.0, "fused": 1.0, "vlm": 0.6}
_METRIC_W = 1.0  # bearing + measured depth
_ORDINAL_W = 0.45  # bin bearing / rank-radius fallback
_FACING_NUMERIC_W = 1.0
_POSE_FLOOR = 0.35  # an unmeasured pose still lets its frame speak, quietly
_DEFAULT_POSE_CONF = 0.2

_BEARING_BIN_DEG = {"left": 45.0, "center": 0.0, "right": -45.0}


def pose_confidences(state: FrameWorldState) -> dict[int, tuple[float, float]]:
    """Per view: (yaw_conf, pos_conf) of the winning hypotheses. The anchor frame is the
    gauge (1, 1); a frame with no opinion for a component gets the default-pose confidence."""
    out: dict[int, tuple[float, float]] = {}
    for f in state.frames:
        if f.view_idx == 0:
            out[0] = (1.0, 1.0)
            continue
        hyps = [h for h in state.pose_hypotheses if h.view_idx == f.view_idx]
        yaw = select_pose_components(hyps)[0]
        yaw_c = yaw.yaw_conf if yaw is not None else _DEFAULT_POSE_CONF
        pos_c = position_confidence(hyps)
        out[f.view_idx] = (max(yaw_c, _DEFAULT_POSE_CONF), max(pos_c, _DEFAULT_POSE_CONF))
    return out


def placeable_views(state: FrameWorldState) -> set[int]:
    """Views whose camera position and heading are both measured (anchor 0 always)."""
    return {view for view, flags in pose_component_known(state).items() if all(flags)}


def _bearing(obs: FrameObservation) -> float | None:
    if obs.bearing_deg is not None:
        return obs.bearing_deg
    return _BEARING_BIN_DEG.get(obs.bearing_bin) if obs.bearing_bin is not None else None


def rank_ranges(frame: FrameNode) -> dict[str, float]:
    """Ray range in metres for each visible observation of ``frame`` that has a VLM depth
    rank but no measured depth.

    A rank orders distance from the camera within one image, so it is read on that image's
    own metric scale: observations carrying both a rank and a measured depth anchor the
    rank → range curve (median per rank, made non-decreasing because ranks are ordered),
    interpolated linearly between anchors, proportionally below the first and along the
    mean slope above the last. Empty without an anchor: ranks are never put on an assumed
    scale beside metres.
    """
    by_rank: dict[int, list[float]] = {}
    for obs in frame.observations:
        bearing = _bearing(obs)
        if (
            obs.state == "visible"
            and obs.depth_rank
            and obs.depth_m is not None
            and bearing is not None
            and abs(bearing) < 89.0
        ):
            by_rank.setdefault(int(obs.depth_rank), []).append(obs.depth_m / math.cos(math.radians(bearing)))
    if not by_rank:
        return {}
    ranks = sorted(by_rank)
    ranges: list[float] = []
    for rank in ranks:
        values = sorted(by_rank[rank])
        ranges.append(max(values[len(values) // 2], ranges[-1] if ranges else 0.0))
    slope = (ranges[-1] - ranges[0]) / (ranks[-1] - ranks[0]) if len(ranks) > 1 else 0.0
    slope = slope if slope > 0 else ranges[0] / ranks[0]

    def at(rank: int) -> float:
        if rank <= ranks[0]:
            return ranges[0] * rank / ranks[0]
        if rank >= ranks[-1]:
            return ranges[-1] + (rank - ranks[-1]) * slope
        for (r0, d0), (r1, d1) in zip(zip(ranks, ranges), zip(ranks[1:], ranges[1:])):
            if r0 <= rank <= r1:
                return d0 + (d1 - d0) * (rank - r0) / (r1 - r0)
        return ranges[-1]

    return {
        obs.entity: at(int(obs.depth_rank))
        for obs in frame.observations
        if obs.state == "visible" and obs.depth_m is None and obs.depth_rank
    }


def project_observation(
    obs: FrameObservation,
    cam_yaw: float,
    cam_pos: tuple[float, float],
    grid_scale: float,
    rank_range: float | None = None,
) -> tuple[tuple[float, float], bool] | None:
    """Observation → (anchor-chart point, is_metric). Metric (bearing+depth) preferred;
    a depth rank placed at its image's rank range (``rank_ranges``) next, and coarse bin +
    depth-rank radius (1 + rank cells, a fixed heuristic spacing) only for an image with no
    measured depth to read ranks against."""
    bearing = _bearing(obs)
    if bearing is None:
        return None
    if obs.depth_m is not None and abs(bearing) < 89.0:
        # MoGe depth is z-depth → ray range = depth / cos(bearing)
        dist = (obs.depth_m / math.cos(math.radians(bearing))) / grid_scale
        return polar_to_world(cam_pos, cam_yaw + bearing, dist), True
    if obs.depth_m is None and rank_range is not None:
        return polar_to_world(cam_pos, cam_yaw + bearing, rank_range / grid_scale), False
    return polar_to_world(cam_pos, cam_yaw + bearing, 1.0 + float(obs.depth_rank or 1)), False


def world_facing(obs: FrameObservation, cam_yaw: float) -> float | None:
    """Object world yaw from the orient tool's phi (0 = front toward camera). VLM facing
    bins are too unreliable to use, so they cast no vote — a wrong stated facing misleads
    readers more than an absent one."""
    from .semantic_evidence import is_location_marker

    if is_location_marker(obs.entity) or obs.facing_cam_deg is None:
        return None
    return (cam_yaw + 180.0 - obs.facing_cam_deg) % 360.0


def circular_fuse(votes: list[tuple[float, float]]) -> float | None:
    """(yaw_deg, weight) votes → weighted vote over 90° bins, then a weighted circular
    mean of the votes inside the winning bin, snapped back to the bin grid."""
    if not votes:
        return None
    bins: dict[float, float] = {}
    for deg, w in votes:
        bins[round(deg / 90.0) * 90.0 % 360.0] = bins.get(round(deg / 90.0) * 90.0 % 360.0, 0.0) + w
    win = max(bins, key=lambda b: bins[b])
    sx = sy = 0.0
    for deg, w in votes:
        if round(deg / 90.0) * 90.0 % 360.0 == win:
            sx += w * math.cos(math.radians(deg))
            sy += w * math.sin(math.radians(deg))
    mean = math.degrees(math.atan2(sy, sx)) if (sx or sy) else win
    return round(mean / 90.0) * 90.0 % 360.0


def fuse_object_chart(
    state: FrameWorldState,
    cams: dict[int, tuple[float, tuple[float, float]]],
    grid_scale: float,
) -> dict[str, dict]:
    """All visible observations → one fused chart entry per object:
    ``{"pos": (x, y), "facing": deg | None}``.
    Objects with no projectable observation from a fully posed view are omitted (never
    guessed)."""
    pose_conf = pose_confidences(state)
    known = pose_component_known(state)
    placeable = {view for view, flags in known.items() if all(flags)}
    rank_range = {f.view_idx: rank_ranges(f) for f in state.frames}
    # per object: view -> (point, weight, is_metric); plus facing vote pools
    rays: dict[str, dict[int, tuple[tuple[float, float], float, bool]]] = {}
    facing_num: dict[str, list[tuple[float, float]]] = {}
    for obj in state.objects:
        for view_idx, obs in state.observations_of(obj.name):
            if obs.state != "visible" or view_idx not in cams or not known.get(view_idx, (False,) * 3)[2]:
                continue
            yaw, pos = cams[view_idx]
            yc, pc = pose_conf.get(view_idx, (_DEFAULT_POSE_CONF, _DEFAULT_POSE_CONF))
            trust = _POSE_FLOOR + (1.0 - _POSE_FLOOR) * min(yc, pc)
            source_prior = 1.0 if obs.input_reference else SOURCE_PRIOR.get(obs.source, 0.6)
            base = max(0.05, obs.confidence) * source_prior * trust
            proj = (
                project_observation(obs, yaw, pos, grid_scale, rank_range.get(view_idx, {}).get(obs.entity))
                if view_idx in placeable
                else None
            )
            if proj is not None:
                pt, is_metric = proj
                w = base * (_METRIC_W if is_metric else _ORDINAL_W)
                kept = rays.setdefault(obj.name, {})
                if view_idx not in kept or w > kept[view_idx][1]:
                    kept[view_idx] = (pt, w, is_metric)
            f_deg = world_facing(obs, yaw)
            if f_deg is not None:
                facing_num.setdefault(obj.name, []).append((f_deg, base * _FACING_NUMERIC_W))
    chart: dict[str, dict] = {}
    for obj in state.objects:
        by_view = rays.get(obj.name)
        if not by_view:
            continue
        # dominance (metric rays silence ordinal), then the max-weight ray in the tier
        metric = {v: r for v, r in by_view.items() if r[2]}
        pool = metric or by_view
        pick = max(pool.values(), key=lambda r: r[1])
        chart[obj.name] = {
            "pos": pick[0],
            "facing": circular_fuse(facing_num.get(obj.name) or []),
        }
    return chart


__all__ = [
    "SOURCE_PRIOR",
    "circular_fuse",
    "fuse_object_chart",
    "placeable_views",
    "pose_confidences",
    "project_observation",
    "rank_ranges",
    "world_facing",
]
