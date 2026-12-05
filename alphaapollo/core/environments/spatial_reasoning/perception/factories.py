"""Edge factories — turn raw tool/VLM measurements into frame-graph elements (pure code).

Three factories, one per gluing layer:
  ``build_frames``           — per-frame egocentric observations (detector metric + VLM
                               qualitative fused; explicit absent/unknown states).
  ``build_pose_hypotheses``  — every pose measurement source kept as a parallel hypothesis
                               with per-component confidence; NOTHING is arbitrated here.
                               Source priority is expressed as the confidence ordering
                               (text > landmark > reloc3r > vlm_motion for yaw,
                               text > reloc3r > vlm_motion for position); a zero-drift
                               landmark vote is demoted below reloc3r when reloc3r reports
                               a turn.
  ``build_objects``          — global identities: name-token binding across frames,
                               query-conditioned attrs, observed flag for text-mentioned
                               entities no frame found.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from alphaapollo.core.environments.spatial_reasoning.perception.derive import select_pose_components
from alphaapollo.core.environments.spatial_reasoning.perception.graph import (
    TUNABLES,
    FrameNode,
    FrameObservation,
    IdentityRecord,
    ObjectNode,
    PoseHypothesis,
)
from alphaapollo.core.environments.spatial_reasoning.perception.geometry import (
    forward_vector,
    pixel_bearing_deg,
    pixel_elevation_deg,
    right_vector,
    snap_direction_8way,
)
from alphaapollo.core.environments.spatial_reasoning.perception.registration import (
    BEARING_OFFSET_DEG,
    MOVE_STEP,
    TURN_DELTA_DEG,
    _snap45,
    _wrap180,
)
from alphaapollo.core.environments.spatial_reasoning.perception.vision import Observation

# confidence encoding of the source-reliability ladders (compile picks per-component argmax)
_YAW_CONF = {"text": 0.95, "landmark": 0.6, "reloc3r": 0.5, "vlm_motion": 0.4}
_POS_CONF = {"text": 0.95, "reloc3r": 0.7, "vlm_motion": 0.4}
_LANDMARK_ZERO_DEMOTED = 0.45  # < reloc3r: a zero-drift landmark vote loses to a ≥15° reloc3r yaw
_LANDMARK_CHAINED = 0.55  # chained through an earlier frame's hypothesis: below direct landmark
_COARSE_BEARING_CONF = 0.4  # VLM three-bin bearing vs detector's continuous angle
_DET_UNCONFIRMED_CONF = 0.35  # detector box the VLM scan did not confirm (false-visible guard)


def _finite_component(value) -> float | None:
    """Missing, boolean and non-finite payloads are not pose measurements."""
    if value is None or isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def build_frames(
    n_images: int,
    entities: Sequence[str],
    observations: Sequence[Observation],
    intrinsics_by_view: Mapping[int, Mapping[str, float]],
    view_obs: Sequence[dict],
    detect_ok_views: set[int] | None = None,
    no_absent: set[str] | None = None,
    notes: list[str] | None = None,
) -> list[FrameNode]:
    """Fuse detector metric observations with VLM qualitative ones into per-frame nodes.

    State assignment per (frame, entity): detector hit and/or VLM visible → ``visible``;
    explicit VLM negative without a detector hit → ``absent``;
    omitted/unknown visibility or a failed scan → ``unknown``. ``detect_ok_views`` marks views whose detector
    scan SUCCEEDED (zero boxes included — that is the strongest absence evidence and must
    not be read as a failed detector). ``no_absent`` names entities (lowercased
    match) exempt from closed-world absence — harvested anchors were never part of the
    VLM's scan ask, so a frame not re-spotting one is ``unknown``, not ``absent``; they
    are likewise excluded from the frame's ``scanned`` inventory.
    """
    from .semantic_evidence import is_location_marker

    no_absent = {str(e).lower() for e in (no_absent or ())}
    det_by_view: dict[int, dict[str, Observation]] = {}
    for o in observations or ():
        best = det_by_view.setdefault(o.view_idx, {})
        if o.entity not in best or o.confidence > best[o.entity].confidence:
            best[o.entity] = o

    frames: list[FrameNode] = []
    for v in range(n_images):
        vo = (view_obs[v] if v < len(view_obs or []) else {}) or {}
        if float(vo.get("score", 1) or 0) <= 0:  # a failed observe_view is NOT a scan
            vo = {}
        vlm_ok = bool(vo.get("observations") is not None and vo != {})
        det_ok = (
            (v in detect_ok_views)
            if detect_ok_views is not None
            else (v in det_by_view or bool(intrinsics_by_view.get(v)))
        )
        vlm_by_entity = {o["entity"]: o for o in vo.get("observations", [])}
        intr = intrinsics_by_view.get(v) or {}

        obs: list[FrameObservation] = []
        for ent in dict.fromkeys(entities):
            det = det_by_view.get(v, {}).get(ent)
            vlm = vlm_by_entity.get(ent)
            if det is not None:
                vlm_confirms = bool(vlm and vlm.get("visible"))
                # cross-check gate: the VLM scanned this frame and did NOT see the entity the
                # detector claims — likely a mislabeled box; keep it visible but distrusted
                conf = det.confidence
                if vlm_ok and not vlm_confirms and not det.from_visual_reference:
                    conf = min(conf, _DET_UNCONFIRMED_CONF)
                w_m = h_m = None
                if det.depth_m is not None and intr.get("fx") and intr.get("fy"):
                    w_m = round((det.bbox[2] - det.bbox[0]) * det.depth_m / float(intr["fx"]), 2)
                    h_m = round((det.bbox[3] - det.bbox[1]) * det.depth_m / float(intr["fy"]), 2)
                obs.append(
                    FrameObservation(
                        entity=ent,
                        state="visible",
                        bearing_deg=pixel_bearing_deg(det.bbox, intr),
                        elevation_deg=pixel_elevation_deg(det.bbox, intr),
                        depth_m=det.depth_m,
                        depth_rank=(vlm or {}).get("depth_rank") or None,
                        facing_cam_deg=None if is_location_marker(ent) else det.facing_cam,
                        facing_bin=None if is_location_marker(ent) else (vlm or {}).get("facing"),
                        bearing_bin=(vlm or {}).get("bearing") if vlm_confirms else None,
                        bbox=det.bbox,
                        width_m=w_m,
                        height_m=h_m,
                        confidence=conf,
                        source=det.source if det.from_visual_reference else ("fused" if vlm_confirms else det.source),
                        input_reference=det.from_visual_reference,
                    )
                )
            elif vlm is not None and vlm.get("visible"):
                obs.append(
                    FrameObservation(
                        entity=ent,
                        state="visible",
                        bearing_bin=vlm.get("bearing"),
                        depth_rank=vlm.get("depth_rank") or None,
                        facing_bin=None if is_location_marker(ent) else vlm.get("facing"),
                        confidence=_COARSE_BEARING_CONF,
                        source="vlm",
                    )
                )
            elif vlm is not None and vlm.get("visible") is False and ent.lower() not in no_absent:
                # Only an explicit negative is absence; omitted/unknown is not a scan verdict
                obs.append(FrameObservation(entity=ent, state="absent", confidence=1.0, source="vlm"))
            else:
                obs.append(FrameObservation(entity=ent, state="unknown", confidence=0.0, source="vlm"))
        # pairwise claims (open observe ask + targeted probes, merged upstream): a lateral
        # claim fighting a large signed detector bearing gap is dropped, loudly.
        bearing_of = {o.entity: o.bearing_deg for o in obs if o.bearing_deg is not None}
        claims: list[tuple[str, str, str]] = []
        for c in vo.get("pairwise") or []:
            a, rel, b = str(c.get("a", "")), str(c.get("rel", "")), str(c.get("b", ""))
            if not (a and rel and b):
                continue
            ba, bb = bearing_of.get(a), bearing_of.get(b)
            if rel in ("left_of", "right_of") and ba is not None and bb is not None:
                gap = ba - bb  # CCW+ left positive: a left_of b ⇒ ba > bb
                bad = (rel == "left_of" and gap < -TUNABLES.lateral_contradiction_deg) or (
                    rel == "right_of" and gap > TUNABLES.lateral_contradiction_deg
                )
                if bad:
                    if notes is not None:
                        notes.append(f"view {v}: dropped VLM claim '{a} {rel} {b}' (detector Δbearing {gap:.0f}°)")
                    continue
            claims.append((a, rel, b))
        camera_claims = tuple(
            (str(c.get("a", "")), str(c.get("rel", "")), str(c.get("b", "")))
            for c in vo.get("camera_pairwise") or []
            if c.get("a") and c.get("rel") and c.get("b")
        )
        fov = None
        if intr.get("fx") and intr.get("cx"):
            fov = round(2.0 * math.degrees(math.atan(float(intr["cx"]) / float(intr["fx"]))), 1)
        frames.append(
            FrameNode(
                name=f"Image {v + 1}",
                view_idx=v,
                inventory_complete=vlm_ok and det_ok and all(o.state != "unknown" for o in obs),
                scanned=tuple(o.entity for o in obs if o.state != "unknown" and o.entity.lower() not in no_absent)
                if vlm_ok
                else (),
                fov_deg=fov,
                observations=tuple(obs),
                pairwise=tuple(claims),
                camera_pairwise=camera_claims,
                note=str(vo.get("scene_note") or ""),
            )
        )
    return frames


def build_pose_hypotheses(
    n_images: int,
    text_poses: Sequence[dict] | None,
    view_obs: Sequence[dict] | None,
    motions: Sequence[dict | None] | None,
    reloc_dirs: Sequence | None = None,
    reloc_yaws: Sequence[float | None] | None = None,
) -> list[PoseHypothesis]:
    """Emit EVERY source's pose opinion (relative to frame 0) as a parallel hypothesis."""
    out: list[PoseHypothesis] = []

    text_by_view = {int(p["view_idx"]): p for p in (text_poses or []) if isinstance(p, dict)}
    for i, t in text_by_view.items():
        if 1 <= i < n_images:
            yaw = _finite_component(t.get("yaw_deg"))
            yaw = yaw % 360.0 if yaw is not None else None
            dx = _finite_component(t.get("dx"))
            dy = _finite_component(t.get("dy"))
            # A text pose that states at least one component and is not marked in_place
            # takes zero for a displacement component it omits. An in_place pose leaves it
            # open; its position is tied to the previous view below.
            if (yaw is not None or dx is not None or dy is not None) and t.get("in_place") is not True:
                if "dx" not in t:
                    dx = 0.0
                if "dy" not in t:
                    dy = 0.0
            if yaw is not None or dx is not None or dy is not None:
                out.append(
                    PoseHypothesis(
                        view_idx=i,
                        yaw_deg=yaw,
                        dx=dx,
                        dy=dy,
                        source="text",
                        yaw_conf=_YAW_CONF["text"] if yaw is not None else 0.0,
                        pos_conf=_POS_CONF["text"] if dx is not None or dy is not None else 0.0,
                    )
                )

    # landmark drift (yaw only): direct against frame 0, otherwise chained through the nearest
    # earlier frame that already has a yaw hypothesis, so a rotation series of three or more
    # frames is covered even when a frame shares no landmark with frame 0.
    bearings = [_bearing_map(v) for v in (view_obs or [])]
    reloc = list(reloc_yaws or [])
    for i in range(1, n_images):
        if i >= len(bearings):
            continue
        y = None
        conf = _YAW_CONF["landmark"]
        if bearings and bearings[0]:
            shared = set(bearings[0]) & set(bearings[i])
            if shared:
                deltas = [_wrap180(bearings[0][s] - bearings[i][s]) for s in sorted(shared)]
                y = _snap45(sum(deltas) / len(deltas))
        if y is None:  # chained: nearest earlier frame with shared landmarks AND a yaw opinion
            for j in range(i - 1, 0, -1):
                shared = set(bearings[j] if j < len(bearings) else {}) & set(bearings[i])
                base = max(
                    (h for h in out if h.view_idx == j and h.yaw_deg is not None),
                    key=lambda h: h.yaw_conf,
                    default=None,
                )
                if shared and base is not None:
                    deltas = [_wrap180(bearings[j][s] - bearings[i][s]) for s in sorted(shared)]
                    y = _snap45(base.yaw_deg + sum(deltas) / len(deltas))
                    conf = _LANDMARK_CHAINED
                    break
        if y is None:
            continue
        ry = _finite_component(reloc[i]) if i < len(reloc) else None
        if y % 360.0 == 0.0 and ry is not None and abs(_wrap180(float(ry))) >= 15.0:
            conf = _LANDMARK_ZERO_DEMOTED  # 3-bin drift cannot see 20-30° turns; defer to reloc3r
        out.append(PoseHypothesis(view_idx=i, yaw_deg=y, source="landmark", yaw_conf=conf))

    # reloc3r: continuous yaw (15° snap) + unit translation direction, both vs frame 0
    dirs = list(reloc_dirs or [])
    for i in range(1, n_images):
        ry = _finite_component(reloc[i]) if i < len(reloc) else None
        rd = dirs[i] if i < len(dirs) else None
        yaw = round(float(ry) / 15.0) * 15.0 % 360.0 if ry is not None else None
        dx = dy = None
        pos_conf = 0.0
        if rd is not None and len(rd) == 3:
            components = [_finite_component(v) for v in rd]
            ex, ey = components[0], -components[2] if components[2] is not None else None
            mmax = max(abs(ex), abs(ey)) if all(v is not None for v in components) else 0.0
            if mmax > 0.2:  # unit direction: gate planar signal, not physical displacement magnitude
                dx, dy = snap_direction_8way(ex, ey)
                pos_conf = _POS_CONF["reloc3r"]
        if yaw is not None or dx is not None:
            out.append(
                PoseHypothesis(
                    view_idx=i,
                    yaw_deg=yaw,
                    dx=dx,
                    dy=dy,
                    source="reloc3r",
                    yaw_conf=_YAW_CONF["reloc3r"] if yaw is not None else 0.0,
                    pos_conf=pos_conf,
                )
            )

    # VLM motion: per-step odometry chained off the best already-known pose of the previous
    # frame (text, landmark and reloc3r outrank the chain's own dead reckoning).
    # _estimate_motions skips pairs that the pose text already covers, so a text-stated turn
    # at step 1 must still be the base for step 2.
    for i in range(1, n_images):
        previous = [h for h in out if h.view_idx == i - 1]
        py, px, pz = select_pose_components(previous)
        # Only frame 0 is a known gauge origin. An unobserved transition must
        # not be skipped by carrying the last known pose across the gap.
        base_yaw = 0.0 if i == 1 else (py.yaw_deg if py is not None else None)
        base_x = 0.0 if i == 1 else (px.dx if px is not None else None)
        base_y = 0.0 if i == 1 else (pz.dy if pz is not None else None)
        # Resolve the explicit relative position statement before motion chaining.
        # Keep independent Reloc hypotheses for audit; the selector prioritizes
        # equality constraints, including unknown axes (no fabricated origin).
        if text_by_view.get(i, {}).get("in_place") is True:
            for axis, value, hypothesis in (("dx", base_x, px), ("dy", base_y, pz)):
                confidence = 1.0 if i == 1 else (hypothesis.pos_conf if hypothesis else 0.0)
                value = value if confidence > 0 else None
                out.append(
                    PoseHypothesis(
                        view_idx=i,
                        source="text_in_place",
                        position_equal_to=i - 1,
                        **{axis: value},
                        pos_conf=confidence if value is not None else 0.0,
                    )
                )
        m = (motions or [None] * n_images)[i] if i < len(motions or []) else None
        if not m or m.get("stated") is False:
            continue
        turn, move = m.get("turn"), m.get("move")
        turn_known = m.get("turn_stated", turn in TURN_DELTA_DEG) and turn in TURN_DELTA_DEG
        move_known = m.get("move_stated", move in MOVE_STEP) and move in MOVE_STEP
        yaw = _snap45(base_yaw + TURN_DELTA_DEG[turn]) % 360.0 if turn_known and base_yaw is not None else None
        dx = dy = None
        if move_known:
            f, r = MOVE_STEP[move]
            if f == r == 0:
                dx, dy = base_x, base_y  # measured no-move does not supply an unknown origin
            elif base_yaw is not None:
                fx, fy = forward_vector(90.0 + base_yaw)
                rx, ry = right_vector(90.0 + base_yaw)
                dx = base_x + round(f * fx + r * rx) if base_x is not None else None
                dy = base_y + round(f * fy + r * ry) if base_y is not None else None
        if yaw is not None or dx is not None or dy is not None:
            yaw_conf = min(_YAW_CONF["vlm_motion"], py.yaw_conf if py is not None else 1.0) if yaw is not None else 0.0
            # The graph has one position confidence. Be conservative when a
            # partial or mixed-source baseline contributes to the result.
            confidences = [h.pos_conf for h in (px, pz) if h is not None]
            if move_known and MOVE_STEP[move] != (0.0, 0.0) and py is not None:
                confidences.append(py.yaw_conf)
            pos_conf = min([_POS_CONF["vlm_motion"], *confidences]) if dx is not None or dy is not None else 0.0
            out.append(
                PoseHypothesis(
                    view_idx=i,
                    yaw_deg=yaw,
                    dx=dx,
                    dy=dy,
                    source="vlm_motion",
                    yaw_conf=yaw_conf,
                    pos_conf=pos_conf,
                )
            )
    return out


def build_objects(
    entities: Sequence[str],
    frames: Sequence[FrameNode],
    attrs_by_entity: Mapping[str, Mapping[str, str]] | None = None,
) -> list[ObjectNode]:
    """Global identities. Objects are bound across frames by identical normalized name; ``observed``
    goes False for text-mentioned entities no frame actually saw — explicit "we looked"."""
    seen_visible = {o.entity.lower() for f in frames for o in f.observations if o.state == "visible"}
    attrs_by_entity = attrs_by_entity or {}
    return [
        ObjectNode(
            name=e,
            attrs=dict(attrs_by_entity.get(e, {})),
            observed=e.lower() in seen_visible,
        )
        for e in dict.fromkeys(entities)
    ]


def build_identities(
    entities: Sequence[str],
    observations: Sequence[Observation],
    binding_sink: Mapping | None = None,
) -> list[IdentityRecord]:
    """Cross-frame identity records from the RAW detection stream (pre best-per-frame merge,
    so same-frame twins are still countable). Binding provenance: "reranker" when any of the
    object's detections was label-reconciled (confidence = weakest reranker score), else
    exact-"name" binding at 0.9. ``ambiguous`` marks a frame that held ≥2 candidate boxes."""
    counts: dict[str, dict[int, int]] = {}
    for o in observations or ():
        counts.setdefault(o.entity.lower(), {}).setdefault(o.view_idx, 0)
        counts[o.entity.lower()][o.view_idx] += 1
    binding_sink = binding_sink or {}
    out: list[IdentityRecord] = []
    for ent in dict.fromkeys(entities):
        per_view = counts.get(ent.lower())
        if not per_view:
            continue
        rerank_scores = [
            float(v.get("score", 0.0))
            for key, v in binding_sink.items()
            if isinstance(key, tuple) and str(key[1]).lower() == ent.lower()
        ]
        out.append(
            IdentityRecord(
                object=ent,
                sightings=tuple(sorted(per_view.items())),
                binding="reranker" if rerank_scores else "name",
                confidence=round(min(rerank_scores), 3) if rerank_scores else 0.9,
                ambiguous=any(c >= 2 for c in per_view.values()),
            )
        )
    return out


def _bearing_map(view_ob: dict) -> dict[str, float]:
    """name (entity or proposed landmark) → bearing yaw offset, for one view (visible only)."""
    out: dict[str, float] = {}
    for o in (view_ob or {}).get("observations", []):
        if o.get("visible") and o.get("bearing") in BEARING_OFFSET_DEG:
            out[o["entity"].lower()] = BEARING_OFFSET_DEG[o["bearing"]]
    for lm in (view_ob or {}).get("landmarks", []):
        if lm.get("bearing") in BEARING_OFFSET_DEG:
            out.setdefault(lm["name"].lower(), BEARING_OFFSET_DEG[lm["bearing"]])
    return out


__all__ = ["build_frames", "build_identities", "build_objects", "build_pose_hypotheses"]
