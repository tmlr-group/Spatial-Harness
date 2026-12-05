"""Derived layer — loop-residual consistency and motion detection (pure code).

The same machinery answers two questions:
  * did an OBJECT move between frames?  (its residual is large while co-visible anchors
    agree → MotionEdge verdict "moved")
  * is a POSE hypothesis wrong?         (ALL objects' residuals are large for a frame
    pair → the pose is suspect; recorded as a consistency note, never silently "fixed")
With no co-visible anchor the two are indistinguishable → verdict "unknown", honestly.

Residuals are computed in the anchor chart: each frame's best pose hypothesis (argmax
per-component confidence) places its camera; observations project via bearing+depth.
Bearing-only observations fall back to angular residuals, and only when the two cameras
are co-located (direction change is meaningless across a baseline without depth).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from statistics import median

from alphaapollo.core.environments.spatial_reasoning.perception.graph import (
    FrameObservation,
    FrameWorldState,
    MotionEdge,
    PoseHypothesis,
)
from alphaapollo.core.environments.spatial_reasoning.perception.geometry import polar_to_world

_MOVE_CELLS = 2.0  # metric residual above this = candidate motion
_MOVE_DEG = 35.0  # angular residual (co-located cameras) above this = candidate motion
_ANCHOR_CELLS = 1.0  # co-visible anchors must agree within this for a "moved" verdict
_ANCHOR_DEG = 20.0

_BIN_IDX = {"left": 0.0, "center": 1.0, "right": 2.0}


def _bin_delta(a: FrameObservation, b: FrameObservation) -> float | None:
    """Signed image-thirds shift between two VLM bin observations (+ = drifted rightward)."""
    ia, ib = _BIN_IDX.get(a.bearing_bin or ""), _BIN_IDX.get(b.bearing_bin or "")
    if ia is None or ib is None:
        return None
    return ib - ia


def select_pose_components(
    hypotheses: Iterable[PoseHypothesis],
) -> tuple[PoseHypothesis | None, PoseHypothesis | None, PoseHypothesis | None]:
    """Select measured yaw/x/y independently, without filling unknown components."""
    hypotheses = list(hypotheses)
    constrained = [h for h in hypotheses if getattr(h, "position_equal_to", None) is not None]

    def select(component, confidence):
        def valid(h):
            value, conf = getattr(h, component), getattr(h, confidence)
            return value is not None and math.isfinite(value) and math.isfinite(conf) and conf > 0

        candidates = hypotheses
        if component in ("dx", "dy") and constrained:
            # Absolute text remains authoritative. Otherwise an explicit equality
            # can resolve an axis or leave it unknown; unrelated visual values
            # must not silently contradict it.
            absolute_text = [h for h in hypotheses if h.source == "text" and valid(h)]
            candidates = absolute_text or constrained
        return max((h for h in candidates if valid(h)), key=lambda h: getattr(h, confidence), default=None)

    return (select("yaw_deg", "yaw_conf"), select("dx", "pos_conf"), select("dy", "pos_conf"))


def position_confidence(hypotheses: Iterable[PoseHypothesis]) -> float:
    """A complete position is only as certain as its least certain axis."""
    _, x, y = select_pose_components(hypotheses)
    return min(x.pos_conf, y.pos_conf) if x is not None and y is not None else 0.0


def pose_component_known(state: FrameWorldState) -> dict[int, tuple[bool, bool, bool]]:
    """Measured (x, y, facing) flags; only anchor 0 is a known coordinate gauge."""
    out = {0: (True, True, True)}
    for frame in state.frames:
        if frame.view_idx == 0:
            continue
        yaw, x, y = select_pose_components(h for h in state.pose_hypotheses if h.view_idx == frame.view_idx)
        out[frame.view_idx] = (x is not None, y is not None, yaw is not None)
    return out


def best_poses(state: FrameWorldState) -> dict[int, tuple[float, tuple[float, float]]]:
    """Per frame: (world yaw, world position) from the highest-confidence hypotheses.

    Anchor chart: frame 0 at the grid center facing up (90°); yaw and position picked
    independently (a text yaw may pair with a reloc3r translation, exactly like the source-priority
    ladder). A component with no hypothesis takes the anchor value as a chart placeholder,
    flagged by ``pose_component_known``; fusion never projects an object through one.
    """
    lo, hi = state.grid_range
    center = float((lo + hi) // 2)
    out: dict[int, tuple[float, tuple[float, float]]] = {0: (90.0, (center, center))}
    by_view: dict[int, list[PoseHypothesis]] = {}
    for h in state.pose_hypotheses:
        by_view.setdefault(h.view_idx, []).append(h)
    for f in state.frames:
        if f.view_idx == 0:
            continue
        hyps = by_view.get(f.view_idx, [])
        yaw_h, x_h, y_h = select_pose_components(hyps)
        yaw = 90.0 + (yaw_h.yaw_deg if yaw_h else 0.0)
        # These zeros are chart defaults, never new pose hypotheses/measurements.
        pos = (center + (x_h.dx if x_h else 0.0), center + (y_h.dy if y_h else 0.0))
        out[f.view_idx] = (yaw % 360.0, pos)
    return out


def register_positions(
    state: FrameWorldState,
    cams: dict[int, tuple[float, tuple[float, float]]],
    grid_scale: float,
) -> tuple[dict[int, tuple[float, tuple[float, float]]], dict[int, str]]:
    """Put displaced cameras on the objects' metric scale.

    Camera displacements from text viewpoints, Reloc3r (a unit direction) and VLM motion
    are unit steps, while objects are placed from metric depth / ``grid_scale``; projecting
    an object through such a camera misplaces it by the scale error. Each displaced view
    with a measured pose is re-positioned from objects it shares with an already placed
    view — the anchor and cameras co-located with it first, then registered views in turn:
    every shared detector-measured object gives one candidate camera position (its chart
    point minus its ray from this camera) and the coordinate-wise median is adopted. Only
    the position changes; the heading stays the selected hypothesis.

    Map compilation only: motion residuals (``derive_motion``) keep the selected poses,
    since fitting a camera to the objects would absorb the very motion they test.

    Returns ``(cams, status)``; status per view is "anchor", "co-located", "registered",
    "unregistered" (displaced, no measured object shared with a placed view) or "unplaced"
    (position or heading unknown — fusion never projects through it).
    """
    known = pose_component_known(state)
    out = dict(cams)
    anchor = cams[0][1]
    status: dict[int, str] = {}
    for view in sorted(cams):
        if view == 0:
            status[view] = "anchor"
        elif not all(known.get(view, (False, False, False))):
            status[view] = "unplaced"
        elif math.hypot(cams[view][1][0] - anchor[0], cams[view][1][1] - anchor[1]) < 1e-9:
            status[view] = "co-located"
        else:
            status[view] = "displaced"

    def rays(view: int) -> dict[str, tuple[float, float]]:
        frame = state.frame(view)
        return {
            o.entity.lower(): (o.bearing_deg, o.depth_m / math.cos(math.radians(o.bearing_deg)) / grid_scale)
            for o in (frame.observations if frame else ())
            if o.state == "visible"
            and o.bearing_deg is not None
            and o.depth_m is not None
            and abs(o.bearing_deg) < 89.0
        }

    points: dict[str, tuple[float, float]] = {}

    def place(view: int) -> None:
        yaw, pos = out[view]
        for name, (bearing, dist) in rays(view).items():
            points.setdefault(name, polar_to_world(pos, yaw + bearing, dist))

    for view in sorted(v for v, kind in status.items() if kind in ("anchor", "co-located")):
        place(view)
    progress = True
    while progress:
        progress = False
        for view in sorted(v for v, kind in status.items() if kind == "displaced"):
            yaw = out[view][0]
            candidates = []
            for name, (bearing, dist) in rays(view).items():
                if name in points:
                    ox, oy = polar_to_world((0.0, 0.0), yaw + bearing, dist)
                    candidates.append((points[name][0] - ox, points[name][1] - oy))
            if not candidates:
                continue
            out[view] = (yaw, (median(c[0] for c in candidates), median(c[1] for c in candidates)))
            status[view] = "registered"
            place(view)
            progress = True
    return out, {view: ("unregistered" if kind == "displaced" else kind) for view, kind in status.items()}


def _world_point(
    obs: FrameObservation, cam: tuple[float, tuple[float, float]], grid_scale: float
) -> tuple[float, float] | None:
    yaw, pos = cam
    if obs.bearing_deg is not None and obs.depth_m is not None and abs(obs.bearing_deg) < 89.0:
        # MoGe depth is z-depth (along the optical axis), so ray range = depth / cos(bearing);
        # using z-depth as the range would pull off-axis objects toward the camera.
        rng = obs.depth_m / math.cos(math.radians(obs.bearing_deg))
        return polar_to_world(pos, yaw + obs.bearing_deg, rng / grid_scale)
    return None


def _bearing_world(obs: FrameObservation, cam: tuple[float, tuple[float, float]]) -> float | None:
    if obs.bearing_deg is None:
        return None
    return (cam[0] + obs.bearing_deg) % 360.0


def _residual(
    a: FrameObservation,
    b: FrameObservation,
    cam_a: tuple[float, tuple[float, float]],
    cam_b: tuple[float, tuple[float, float]],
    grid_scale: float,
    colocated: bool,
) -> tuple[float, str] | None:
    """Residual of "the object stayed put" between two frames, or None when incomparable."""
    pa, pb = _world_point(a, cam_a, grid_scale), _world_point(b, cam_b, grid_scale)
    if pa is not None and pb is not None:
        return math.hypot(pa[0] - pb[0], pa[1] - pb[1]), "cells"
    da, db = _bearing_world(a, cam_a), _bearing_world(b, cam_b)
    if da is not None and db is not None and colocated:
        return abs((da - db + 180.0) % 360.0 - 180.0), "degrees"
    return None


def _measured_colocated(
    a: int,
    b: int,
    cams: dict[int, tuple[float, tuple[float, float]]],
    pos_conf: dict[int, float],
) -> bool:
    """Bearing-only residuals need MEASURED co-location — two default (unmeasured) positions
    merely LOOK identical; real translation would turn parallax into fake motion.
    Frame 0 is the anchor (measured by definition)."""
    if (a != 0 and pos_conf.get(a, 0.0) <= 0.0) or (b != 0 and pos_conf.get(b, 0.0) <= 0.0):
        return False
    return math.hypot(cams[a][1][0] - cams[b][1][0], cams[a][1][1] - cams[b][1][1]) < 0.5


def derive_motion(state: FrameWorldState) -> tuple[list[MotionEdge], list[str]]:
    """→ (motion edges, consistency notes) from pairwise loop residuals.

    ALL frame pairs (k < l) are compared (n ≤ 4 → ≤ 6 pairs): an object visible in F0 and
    F2 but occluded in F1 still gets its residual. Differential diagnosis
    per pair: one object out while same-kind anchors' median is in → that object moved;
    everything out (n ≥ 2) → the PAIR's pose is suspect (note, no motion edges).
    """
    cams = best_poses(state)
    pos_conf = {view: position_confidence(h for h in state.pose_hypotheses if h.view_idx == view) for view in cams}
    selected_yaw = {v: select_pose_components(h for h in state.pose_hypotheses if h.view_idx == v)[0] for v in cams}
    motions: list[MotionEdge] = []
    notes: list[str] = []
    views = sorted(cams)
    for i, k in enumerate(views):
        for nxt in views[i + 1 :]:
            fa, fb = state.frame(k), state.frame(nxt)
            if fa is None or fb is None:
                continue
            a_by = {o.entity: o for o in fa.observations if o.state == "visible"}
            b_by = {o.entity: o for o in fb.observations if o.state == "visible"}
            colocated = _measured_colocated(k, nxt, cams, pos_conf)
            yaw_trusted = all(
                v == 0 or (selected_yaw[v] is not None and selected_yaw[v].yaw_conf >= 0.5) for v in (k, nxt)
            )
            # A compiled chart default cannot establish a world-space residual.
            position_measured = all(v == 0 or pos_conf.get(v, 0.0) > 0.0 for v in (k, nxt))
            pose_measured = position_measured and all(v == 0 or selected_yaw[v] is not None for v in (k, nxt))
            pose_ok_for_still = yaw_trusted and position_measured
            # Co-visible entities in the first frame's observation order: a set's order
            # varies with the per-process string hash, and the motion edges (and the evidence
            # text compiled from them) must not.
            co_visible = [ent for ent in a_by if ent in b_by]
            residuals: dict[str, tuple[float, str]] = {}
            for ent in co_visible:
                r = (
                    _residual(a_by[ent], b_by[ent], cams[k], cams[nxt], state.grid_scale, colocated)
                    if pose_measured
                    else None
                )
                if r is not None:
                    residuals[ent] = r
            # bin-tier fallback: entities the detector never measured still carry VLM image
            # thirds — differential evidence (one bin shifts while co-visible bins stay put)
            # separates object motion from camera change at coarse granularity. When the
            # detector measures nothing in a scene, object-movement queries would otherwise get
            # no motion record at all.
            bins: dict[str, float] = {}
            for ent in co_visible:
                if ent in residuals:
                    continue  # a metric residual already speaks for this entity
                d = _bin_delta(a_by[ent], b_by[ent])
                if d is not None:
                    bins[ent] = d
            if bins and yaw_trusted:
                shifted = {e for e, d in bins.items() if abs(d) >= 1.0}
                if shifted == set(bins) and len(bins) >= 2:
                    notes.append(
                        f"frames {k},{nxt}: every co-visible bin shifted — camera change, no bin-tier verdicts"
                    )
                else:
                    for ent, d in bins.items():
                        calm = [e for e in bins if e != ent and abs(bins[e]) < 1.0]
                        if abs(d) >= 1.0 and calm:
                            a_o, b_o = a_by[ent], b_by[ent]
                            rank_note = ""
                            if a_o.depth_rank and b_o.depth_rank and a_o.depth_rank != b_o.depth_rank:
                                rank_note = (
                                    f"; depth rank {a_o.depth_rank}→{b_o.depth_rank} "
                                    f"({'nearer' if b_o.depth_rank < a_o.depth_rank else 'farther'})"
                                )
                            motions.append(
                                MotionEdge(
                                    entity=ent,
                                    from_view=k,
                                    to_view=nxt,
                                    residual=abs(d),
                                    residual_kind="bins",
                                    anchors=len(calm),
                                    verdict="moved",
                                    confidence=0.5,
                                    evidence=(
                                        f"bearing bin {a_o.bearing_bin}→{b_o.bearing_bin} "
                                        f"({'rightward' if d > 0 else 'leftward'} in image) while "
                                        f"{len(calm)} co-visible bin(s) stayed put{rank_note}"
                                    ),
                                )
                            )
                        elif abs(d) < 1.0 and len(bins) >= 2 and pose_ok_for_still:
                            motions.append(
                                MotionEdge(
                                    entity=ent,
                                    from_view=k,
                                    to_view=nxt,
                                    residual=abs(d),
                                    residual_kind="bins",
                                    anchors=len(bins) - 1,
                                    verdict="stationary",
                                    confidence=0.4,
                                    evidence="bearing bin unchanged (coarse image thirds) under trusted poses",
                                )
                            )
            if not residuals:
                continue
            big = {e for e, (r, kind) in residuals.items() if r > (_MOVE_CELLS if kind == "cells" else _MOVE_DEG)}
            if not big:
                if pose_ok_for_still:
                    # small residuals under trusted poses = positive "did not move" evidence —
                    # obj-movement "No" answers need this stated, not inferred from silence
                    for ent, (r, kind) in residuals.items():
                        motions.append(
                            MotionEdge(
                                entity=ent,
                                from_view=k,
                                to_view=nxt,
                                residual=round(r, 2),
                                residual_kind=kind,
                                anchors=len(residuals) - 1,
                                verdict="stationary",
                                confidence=0.7,
                                evidence=f"residual {r:.1f}{'' if kind == 'cells' else '°'} within threshold under trusted poses",
                            )
                        )
                continue
            if len(big) == len(residuals) and len(residuals) >= 2:
                # every co-visible object off by a lot → blame the pose, not the objects
                notes.append(f"pose between frames {k},{nxt} suspect: all {len(residuals)} co-visible residuals large")
                continue
            for ent in (e for e in residuals if e in big):
                r, kind = residuals[ent]
                anchors = [e for e in residuals if e != ent and residuals[e][1] == kind]  # same units only
                anchor_vals = [residuals[e][0] for e in anchors]
                calm = bool(anchor_vals) and median(anchor_vals) <= (_ANCHOR_CELLS if kind == "cells" else _ANCHOR_DEG)
                if anchors and calm:
                    verdict, conf = "moved", 0.9
                    evidence = (
                        f"residual {r:.1f}{'' if kind == 'cells' else '°'} vs "
                        f"median anchor {median(anchor_vals):.1f} over {len(anchors)} co-visible object(s)"
                    )
                elif not anchors and pose_ok_for_still:
                    # no co-visible control object, but both poses are independently measured —
                    # emit a LOW-confidence verdict instead of silence (readers hedge on it)
                    verdict, conf = "moved", 0.4
                    evidence = (
                        f"residual {r:.1f}{'' if kind == 'cells' else '°'} with trusted poses "
                        f"but no co-visible anchor — motion likely, pose error not excluded"
                    )
                else:
                    verdict, conf = "unknown", 0.2
                    evidence = (
                        "anchors disagree — cannot separate object motion from pose error"
                        if anchors
                        else "no comparable co-visible anchor and unmeasured pose"
                    )
                motions.append(
                    MotionEdge(
                        entity=ent,
                        from_view=k,
                        to_view=nxt,
                        residual=round(r, 2),
                        residual_kind=kind,
                        anchors=len(anchors),
                        verdict=verdict,
                        confidence=conf,
                        evidence=evidence,
                    )
                )
            if pose_ok_for_still:
                for ent, (r, kind) in residuals.items():
                    if ent in big:
                        continue
                    motions.append(
                        MotionEdge(
                            entity=ent,
                            from_view=k,
                            to_view=nxt,
                            residual=round(r, 2),
                            residual_kind=kind,
                            anchors=len(residuals) - 1,
                            verdict="stationary",
                            confidence=0.7,
                            evidence=f"residual {r:.1f}{'' if kind == 'cells' else '°'} within threshold under trusted poses",
                        )
                    )
    return motions, notes


__all__ = ["best_poses", "derive_motion", "register_positions"]
