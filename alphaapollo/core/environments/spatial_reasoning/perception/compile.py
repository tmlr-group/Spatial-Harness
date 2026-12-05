"""Compile — project the frame-anchored world state down to a global BEV WorldState.

The BEV is a DERIVED artifact: anchor frame 0 at the chart center facing up, place each camera
from its best pose hypotheses, back-project each object's best observation into the anchor
chart, embed the joint layout onto the grid, nudge query-critical text relations, emit the
frozen ``WorldState`` contract. (The continuous world layout, ``compile_world_layout``,
registers displaced cameras to the objects' metric scale; the BEV keeps the raw poses.) The
MuJoCo Reasoner works on top of it. Information only flows DOWN here — nothing compiled is ever written back into the state.
"""

from __future__ import annotations

import math

from alphaapollo.core.environments.spatial_reasoning.perception.derive import (
    best_poses,
    pose_component_known,
    register_positions,
)
from alphaapollo.core.environments.spatial_reasoning.perception.graph import (
    FrameObservation,
    FrameWorldState,
)
from alphaapollo.core.environments.spatial_reasoning.perception.fuse import (
    _BEARING_BIN_DEG,
    fuse_object_chart,
    placeable_views,
    rank_ranges,
)
from alphaapollo.core.environments.spatial_reasoning.perception.geometry import (
    clamp_to_grid,
    forward_distance,
    forward_vector,
    right_vector,
)
from alphaapollo.core.environments.spatial_reasoning.perception.graph import (
    LATERAL_RELATIONS as _LATS,
    MAP_PAIR_RELATIONS as _MAP_PAIR_RELATIONS,
    TUNABLES,
)
from alphaapollo.core.environments.spatial_reasoning.worldstate import (
    CogObject,
    CogView,
    CriticalRelation,
    WorldState,
)

_TARGET_RANGE_CELLS = 3.5  # auto-scale spreads the p90 metric range over this many cells


def _auto_scale(state: FrameWorldState) -> float:
    """Adaptive metres-per-cell: at the default 1 m/cell, typical indoor depths of 1-2 m
    fall into one or two cells and the relative layout is lost in quantization. Spread the
    90th-percentile ray range over ~3.5 cells; never use a coarser scale than the state's
    own. The result scales object placement in both the BEV grid and the continuous world
    layout."""
    ranges = sorted(
        obs.depth_m / max(0.05, math.cos(math.radians(obs.bearing_deg or 0.0)))
        for f in state.frames
        for obs in f.observations
        if obs.state == "visible" and obs.depth_m is not None and abs(obs.bearing_deg or 0.0) < 89.0
    )
    if not ranges:
        return state.grid_scale
    p90 = ranges[min(len(ranges) - 1, int(0.9 * len(ranges)))]
    return round(min(state.grid_scale, max(0.25, p90 / _TARGET_RANGE_CELLS)), 3)


def _soft_squash(v: float, grid_range: tuple[int, int], margin: float = 1.5) -> float:
    """Monotone squash: identity inside the interior band, exponential compression of the
    overflow into the border margin. Interior geometry (angles included) is untouched;
    out-of-grid tails keep their order instead of clamp-collapsing onto the border."""
    lo, hi = grid_range
    a, b = lo + margin, hi - margin
    if a <= v <= b:
        return v
    if v > b:
        return b + margin * (1.0 - math.exp(-(v - b) / (2.0 * margin)))
    return a - margin * (1.0 - math.exp(-(a - v) / (2.0 * margin)))


def _embed_on_grid(points: dict, grid_range: tuple[int, int]) -> dict:
    """Embed a joint continuous layout (cameras + objects) onto the grid, monotonically.

    Interior points keep their metric coordinates exactly, so directions (angles) between
    them are preserved. Only coordinates beyond the interior band are squashed into the
    border margin, which keeps the order of far objects instead of collapsing them onto
    the border."""
    if not points:
        return {}
    return {k: (_soft_squash(p[0], grid_range), _soft_squash(p[1], grid_range)) for k, p in points.items()}


def _trusted_in_place_rotation(state: FrameWorldState, cams: dict) -> bool:
    """Only explicit, high-confidence stationary camera poses qualify.

    Coincident default poses are insufficient. Respect explicit object relations
    and confident object motion instead of assuming every scene is static.
    """
    if len(state.frames) < 2 or state.text_relations or 0 not in cams:
        return False
    if any(m.verdict == "moved" and m.confidence >= 0.8 for m in state.motions):
        return False
    anchor = cams[0][1]
    headings = set()
    for frame in state.frames:
        if frame.view_idx not in cams:
            return False
        yaw, position = cams[frame.view_idx]
        if any(abs(a - b) > 1e-6 for a, b in zip(position, anchor)):
            return False
        headings.add(round(yaw % 360.0, 6))
        if frame.view_idx == 0:
            continue
        if not any(
            h.view_idx == frame.view_idx
            and h.source == "text"
            and h.pos_conf >= 0.9
            and h.yaw_conf >= 0.9
            and h.dx is not None
            and h.dy is not None
            and h.yaw_deg is not None
            and abs(h.dx) <= 1e-6
            and abs(h.dy) <= 1e-6
            and abs(((90.0 + h.yaw_deg - yaw + 180.0) % 360.0) - 180.0) <= 1e-6
            for h in state.pose_hypotheses
        ):
            return False
    return len(headings) >= 2


def compile_frame_state(state: FrameWorldState) -> WorldState:
    grid_range = state.grid_range
    scale = _auto_scale(state)
    # Raw best poses with frame 0 at the grid center. Displaced cameras are not registered
    # to the objects' metric scale here, and the joint layout is not re-centered or shrunk
    # to fit the grid.
    cams = best_poses(state)
    pose_known = pose_component_known(state)
    chart = fuse_object_chart(state, cams, scale)

    # Embed the joint continuous layout (cameras + objects) onto the grid; the soft squash
    # only catches the overflow tails. Metric spacing lives in compile_world_layout.
    joint = {("view", v): pos for v, (_yaw, pos) in cams.items()}
    joint.update({("obj", name): entry["pos"] for name, entry in chart.items()})
    normed = _embed_on_grid(joint, grid_range)

    views = tuple(
        CogView(
            name=f.name,
            position=clamp_to_grid(normed[("view", f.view_idx)], grid_range),
            facing=cams[f.view_idx][0],
            x_known=pose_known[f.view_idx][0],
            y_known=pose_known[f.view_idx][1],
            facing_known=pose_known[f.view_idx][2],
        )
        for f in state.frames
    )

    positions: dict[str, tuple[int, int]] = {name: clamp_to_grid(normed[("obj", name)], grid_range) for name in chart}
    facings: dict[str, float] = {name: entry["facing"] for name, entry in chart.items() if entry["facing"] is not None}

    if _trusted_in_place_rotation(state, cams):
        # A shared camera origin and known rotations already place observed rays
        # in one angular frame. Unanchored pairwise repairs can move an object
        # across the camera without reducing their relative-relation score.
        # Retain the existing fused, scaled, quantized layout in this case.
        return WorldState(
            objects=tuple(
                CogObject(name=obj.name, position=positions[obj.name], facing=facings.get(obj.name))
                for obj in state.objects
                if obj.name in positions
            ),
            views=views,
            critical_relations=(),
            grid_range=grid_range,
            grid_scale=scale,
        )

    world_rels = [r for r in state.text_relations if r.scope == "world"]
    cam_grid = {
        f.view_idx: (views[i].position, cams[f.view_idx][0]) for i, f in enumerate(state.frames) if f.view_idx in cams
    }
    from alphaapollo.core.environments.spatial_reasoning.perception.layout_search import satisfy_text_positions

    locked = satisfy_text_positions(positions, state, cam_grid, grid_range)
    known_yaw_cams = {v: cam for v, cam in cam_grid.items() if pose_known[v][2]}
    _satisfy_view_laterals(positions, state.frames, known_yaw_cams, grid_range, locked)
    _satisfy_axial_order(positions, state.frames, known_yaw_cams, grid_range, locked)
    _destack(positions, grid_range, locked)  # hard text takes precedence over de-stacking

    objects = tuple(
        CogObject(name=obj.name, position=positions[obj.name], facing=facings.get(obj.name))
        for obj in state.objects
        if obj.name in positions
    )
    relations = tuple(
        dict.fromkeys(CriticalRelation(subject=r.subject, relation=r.relation, object=r.object) for r in world_rels)
    )
    ws = WorldState(
        objects=objects,
        views=views,
        critical_relations=relations,
        grid_range=grid_range,
        grid_scale=scale,
    )
    # Joint pass last: the sequential passes above provide the starting layout; the weighted
    # max-satisfaction search then scores every claim together, so a stronger claim is not
    # overwritten by a weaker one that happens to run later.
    from alphaapollo.core.environments.spatial_reasoning.perception.layout_search import refine_layout

    return refine_layout(state, ws)


def compile_world_layout(state: FrameWorldState) -> dict:
    """3D world layout for READERS — continuous coordinates, not the quantized grid.

    The graph stores egocentric spherical evidence (bearing/elevation/depth per frame);
    this compiles it through the best camera poses into one chart so an LLM reader never
    has to do trigonometry in its head: x east, y south (cells), z_m metres above the
    camera axis (relative height), facing world yaw (right=0 CCW+), sizes in metres.
    """
    scale = _auto_scale(state)
    cams, placement = register_positions(state, best_poses(state), scale)
    pose_known = pose_component_known(state)
    cameras = [
        {
            "view": v,
            "name": f"Image {v + 1}",
            "x": round(pos[0], 2),
            "y": round(pos[1], 2),
            "yaw_deg": round(yaw, 1),
            "x_known": pose_known[v][0],
            "y_known": pose_known[v][1],
            "facing_known": pose_known[v][2],
            "position_source": placement[v],
        }
        for v, (yaw, pos) in sorted(cams.items())
    ]
    chart = fuse_object_chart(state, cams, scale)
    objects = []
    for obj in state.objects:
        fused = chart.get(obj.name)
        if fused is None:
            continue
        entry = {"name": obj.name, "x": round(fused["pos"][0], 2), "y": round(fused["pos"][1], 2)}
        best_extra: tuple[float, FrameObservation] | None = None  # richest single obs for z/size
        for view_idx, obs in state.observations_of(obj.name):
            if obs.state != "visible" or view_idx not in cams:
                continue
            score = obs.confidence + (1.0 if obs.depth_m is not None else 0.0)
            if best_extra is None or score > best_extra[0]:
                best_extra = (score, obs)
        if best_extra is not None:
            obs = best_extra[1]
            if obs.depth_m is not None and obs.elevation_deg is not None:
                entry["z_m"] = round(obs.depth_m * math.tan(math.radians(obs.elevation_deg)), 2)
            if obs.width_m is not None:
                entry["width_m"], entry["height_m"] = obs.width_m, obs.height_m
        if fused["facing"] is not None:
            entry["facing_deg"] = fused["facing"]
        objects.append(entry)
    return {
        "convention": "x east, y south (grid cells); z_m metres above camera axis; yaw right=0 CCW+",
        "grid_scale_m_per_cell": scale,
        "cameras": cameras,
        "objects": objects,
    }


_FACING_NOTE = (
    'Note: "facing X" means X is essentially straight ahead of the viewer '
    "(within ~10°), not merely somewhere in the frontal half-plane. "
    "A location mark specifies position only, not observer heading. "
    "Keep observer heading separate from object facing. Use the reference view or "
    "heading stated by the question; a turn is relative to that reference, applied "
    "once. Do not infer a heading from the shape/orientation of a location mark. "
    "A target missing from the map is unknown, not absent or outside the field of view."
)


def _camera_motion_evidence(
    state: FrameWorldState, camera_motions: list | None, compiled: WorldState | None = None
) -> list[str]:
    """Expose raw motion as evidence, never as a second fused map constraint.

    Resolve consecutive-frame displacement in the first frame's basis, using
    the same selected continuous poses as the map compiler. Unknown components
    remain unknown. Keep the raw estimate even when it conflicts.
    """
    # Read the final compiled map, including its layout projection, so the displacement
    # stated in the evidence text matches the map the reader sees.
    from alphaapollo.core.environments.spatial_reasoning.worldstate import coerce_facing_degrees

    compiled = compiled if compiled is not None else compile_frame_state(state)
    poses = {
        frame.view_idx: (coerce_facing_degrees(view.facing), tuple(view.position))
        for frame, view in zip(state.frames, compiled.views)
    }
    known = pose_component_known(state)
    lines = []
    for i, m in enumerate(camera_motions or []):
        if not isinstance(m, dict) or not m.get("stated"):
            continue
        turn, move = m.get("turn", "none"), m.get("move", "none")
        raw = ", ".join(("turn=" + str(turn), "move=" + str(move)))
        label = f"- Image {i} → Image {i + 1}: raw visual estimate: {raw}."
        if i - 1 not in poses or i not in poses:
            lines.append(
                label + " No selected consecutive map pose is available; do not treat this estimate as a fused pose."
            )
            continue
        yaw_a, pos_a = poses[i - 1]
        yaw_b, pos_b = poses[i]
        ka, kb = known[i - 1], known[i]
        details, conflicts = [], []
        if ka[2] and kb[2]:
            delta = (yaw_b - yaw_a + 180.0) % 360.0 - 180.0
            details.append(f"yaw change={delta:.6g} degrees (positive=left)")
            if not math.isclose(abs(delta), 180.0, abs_tol=1e-8):
                if (
                    (turn == "left" and delta < -1e-8)
                    or (turn == "right" and delta > 1e-8)
                    or (turn == "none" and m.get("turn_stated", True) and abs(delta) > 1e-8)
                ):
                    conflicts.append("turn direction")
        else:
            details.append("yaw change=unknown")
        if all(ka) and kb[0] and kb[1]:
            dx, dy = pos_b[0] - pos_a[0], pos_b[1] - pos_a[1]
            forward = sum(a * b for a, b in zip((dx, dy), forward_vector(yaw_a)))
            right = sum(a * b for a, b in zip((dx, dy), right_vector(yaw_a)))
            details.append(f"displacement relative to first view: forward={forward:.6g}, right={right:.6g} grid cells")
            if move == "none" and m.get("move_stated", True) and math.hypot(dx, dy) > 1e-8:
                conflicts.append("translation direction")
            words = str(move).split("_")
            if any(
                (word == "forward" and forward < -1e-8)
                or (word == "backward" and forward > 1e-8)
                or (word == "right" and right < -1e-8)
                or (word == "left" and right > 1e-8)
                for word in words
            ):
                conflicts.append("translation direction")
        else:
            details.append("relative displacement=unknown")
        label += " Selected final map poses imply " + "; ".join(details) + "."
        if conflicts:
            label += " CONFLICT in " + " and ".join(conflicts) + "."
        label += " The raw visual estimate is not an additional map constraint; do not combine it with the selected motion as a second movement. The selected pose is the map's adopted estimate, not ground truth."
        lines.append(label)
    return lines


def compile_evidence_text(state: FrameWorldState, camera_motions: list | None = None) -> str:
    """The evidence layers the BEV cannot carry, as injectable text: hard relations
    (stated text first, then per-view claims), camera-motion estimates, object-motion
    verdicts, per-view egocentric observation rows (only with ≥2 views — single-view
    rows just duplicate the map), the strict facing-semantics note, and the
    pair-coverage statement."""
    lines: list[str] = []
    compiled = compile_frame_state(state)

    unknown = [
        f"- {f.name}: unknown "
        + ", ".join(
            key
            for key, known in zip(("x position", "y position", "heading"), pose_component_known(state)[f.view_idx])
            if not known
        )
        + "; numeric chart values for these components are placeholders, not measurements."
        for f in state.frames
        if not all(pose_component_known(state)[f.view_idx])
    ]
    if unknown:
        lines.extend(["[Unknown camera pose components]", *unknown])

    _, placement = register_positions(state, best_poses(state), _auto_scale(state))
    unscaled = [
        f"- {f.name}: its direction from Image 1 is estimated but its distance is not measured "
        "(no detector-measured object is shared with an image placed at metric scale); "
        "positions derived from this image are approximate."
        for f in state.frames
        if placement.get(f.view_idx) == "unregistered"
    ]
    if unscaled:
        lines.extend(["[Camera distance not measured]", *unscaled])

    on_map = {o.name.lower() for o in compiled.objects}
    placeable = placeable_views(state)
    off_map = []
    for obj in state.objects:
        seen_in = sorted({v for v, o in state.observations_of(obj.name) if o.state == "visible"})
        if seen_in and obj.name.lower() not in on_map:
            images = ", ".join(f"Image {v + 1}" for v in seen_in)
            reason = (
                "no image with a known camera position and heading shows it"
                if not placeable & set(seen_in)
                else "no usable position measurement"
            )
            off_map.append(f"- {obj.name}: seen in {images}, but not placed on the map ({reason}).")
    if off_map:
        lines.extend(["[Observed objects not on the map]", *off_map])

    cam_lines = _camera_motion_evidence(state, camera_motions, compiled)
    if cam_lines:
        lines.append("[Camera motion between consecutive images]")
        lines.extend(cam_lines)

    rels = [f"- {r.subject} {r.relation} {r.object} ({_stated_scope(r.scope)})" for r in state.text_relations]
    seen = set()
    for f in state.frames:
        for claims, where in (
            (f.pairwise, f"as seen in {f.name}"),
            (f.camera_pairwise, f"judged across images, along {f.name}'s camera left/right"),
        ):
            for a, rel, b in claims:
                key = (a.lower(), rel, b.lower(), f.view_idx, where)
                if key not in seen:
                    seen.add(key)
                    rels.append(f"- {a} {rel} {b} ({where})")
    if rels:
        lines.append("[Relations]")
        lines.extend(rels)

    motions = [
        f"- {m.entity}: {m.verdict} between Image {m.from_view + 1} and Image {m.to_view + 1}"
        for m in state.motions
        if m.verdict != "unknown"
    ]
    if motions:
        lines.append("[Object Motion]")
        lines.extend(motions)

    if len(state.frames) >= 2:
        obs_lines = []
        for f in state.frames:
            row = []
            for o in f.observations:
                if o.state != "visible":
                    continue
                bearing = f"{o.bearing_deg:.0f}°" if o.bearing_deg is not None else (o.bearing_bin or "?")
                depth = (
                    f"{o.depth_m:.1f}m" if o.depth_m is not None else (f"rank {o.depth_rank}" if o.depth_rank else "?")
                )
                part = f"{o.entity} ({bearing}, {depth}"
                # Orient phi (0 = front toward the camera) restated in the bearing convention;
                # the VLM facing bin is not shown, as on the map, because it is too unreliable
                if o.facing_cam_deg is not None:
                    facing = (180.0 - o.facing_cam_deg) % 360.0
                    part += f", facing {facing - 360.0 if facing > 180.0 else facing:.0f}°"
                row.append(part + ")")
            if f.note:
                row.append(f"[{f.note}]")
            if row:
                obs_lines.append(f"- {f.name}: " + "; ".join(row))
        if obs_lines:
            lines.append(
                "[Per-image observations] (each in that image's own camera frame. "
                "bearing: 0°=straight ahead, positive=left. depth: metres along the "
                "camera's viewing axis, not straight-line distance; rank N = the Nth "
                "nearest in that image. facing: where the object's front points, in "
                "the bearing convention: 0°=away from the camera, 90°=left, "
                "180°=toward the camera)"
            )
            lines.extend(obs_lines)

    lines.append(_FACING_NOTE)

    cov = _pair_coverage(state) if state.query_pairs else None
    if cov and cov.get("pairs"):
        k, n = int(cov.get("covered", 0)), int(cov["pairs"])
        if k >= max(1, n // 2):
            lines.append(
                f"Map trust: {k}/{n} question-relevant object pairs were directly cross-checked in the images."
            )
        else:
            lines.append(
                f"Map trust: only {k}/{n} question-relevant object pairs have direct "
                "image evidence — where the map and the photos disagree, trust the photos."
            )
    return "\n".join(lines)


_DEPTH_TIE = 1e-6  # equal measured depths (or equal ranks) carry no order


def _pair_coverage(state: FrameWorldState) -> dict:
    """Query pairs holding a claim the map actually used: after the detector-contradiction
    filter, and only relations the layout passes consume."""
    have = {
        frozenset((a.lower(), b.lower()))
        for f in state.frames
        for a, rel, b in (*f.pairwise, *f.camera_pairwise)
        if rel in _MAP_PAIR_RELATIONS
    }
    pairs = [frozenset((a.lower(), b.lower())) for a, b in state.query_pairs]
    return {"pairs": len(pairs), "covered": sum(1 for pair in pairs if pair in have)}


def _stated_scope(scope: str) -> str:
    scope = str(scope or "world")
    if scope.startswith("frame:") and scope[6:].isdigit():
        return f"stated in the question, as shown in Image {int(scope[6:]) + 1}"
    if scope == "ego":
        return "stated in the question, relative to the viewer"
    return "stated in the question"


def _satisfy_view_laterals(
    positions: dict,
    frames,
    cam_grid: dict,
    grid_range: tuple[int, int],
    locked: set,
    max_passes: int = 4,
) -> None:
    """Frame-scoped lateral claims rotated into world half-planes.

    In view v (world yaw θ), "a left_of b" means a lies on the camera-left side of b:
    dot(pos_a − pos_b, −right_vector(θ)) > 0 — for a claim about the photo as well as a
    cross-image one (exact at equal depth; see layout_search). Violations move the claim's
    subject one cell to b's camera-left (mirror for right_of). Text-locked objects never
    move — measurement claims fill in what text left open, they never fight it.
    """
    lo, hi = grid_range
    resolver = {k.lower(): k for k in positions}
    for _ in range(max_passes):
        changed = False
        for f in frames:
            cam = cam_grid.get(f.view_idx)
            if cam is None:
                continue
            _pos, yaw = cam
            rx, ry = right_vector(yaw)
            for a, rel, b in (*f.pairwise, *f.camera_pairwise):
                if rel not in _LATS:
                    continue
                sk, ok = resolver.get(a.lower()), resolver.get(b.lower())
                if sk is None or ok is None or sk in locked or sk == ok:
                    continue
                (ax, ay), (bx, by) = positions[sk], positions[ok]
                d = (ax - bx) * (-rx) + (ay - by) * (-ry)  # + means a is camera-left of b
                if (rel == "left_of" and d > 0) or (rel == "right_of" and d < 0):
                    continue
                s = -1.0 if rel == "left_of" else 1.0  # step direction: ∓right_vector
                nx = min(hi, max(lo, round(bx + s * rx)))
                ny = min(hi, max(lo, round(by + s * ry)))
                if (nx, ny) != (ax, ay):
                    positions[sk] = (nx, ny)
                    changed = True
        if not changed:
            break


def _satisfy_axial_order(
    positions: dict,
    frames,
    cam_grid: dict,
    grid_range: tuple[int, int],
    locked: set,
) -> None:
    """View-axial depth order, from two evidence kinds:
    (1) measured depth of on-axis objects — two objects near a view's optical axis are
        ordered along its facing. Depths
        compare only on one scale: metres (detector depth, or a VLM rank read on the
        image's own metric scale) or, in an image with nothing to read ranks against, ranks
        among themselves. Equal values impose no order;
    (2) the VLM's in_front_of claims. Its 'behind' claims are much less reliable and are
        deliberately not consumed.
    The rule is the same for every object and every dataset."""
    lo, hi = grid_range
    resolver = {k.lower(): k for k in positions}

    def _proj(name, cam):
        return forward_distance(positions[name], cam[0], cam[1])

    def _push_along(name, cam, need):
        (cx, cy), yaw = cam
        fx, fy = forward_vector(yaw)
        px, py = positions[name]
        delta = need - _proj(name, cam)
        positions[name] = (min(hi, max(lo, round(px + delta * fx))), min(hi, max(lo, round(py + delta * fy))))

    def _order(entries, cam):
        """Ascending depth along the camera axis; a level of equal depths stays unordered."""
        nearer = None  # largest projection over strictly nearer levels
        level = level_max = None
        for depth, name in sorted(entries):
            if level is None or depth - level > _DEPTH_TIE:
                if level_max is not None:
                    nearer = level_max if nearer is None else max(nearer, level_max)
                level, level_max = depth, None
            proj = _proj(name, cam)
            if nearer is not None and proj <= nearer and name not in locked:
                _push_along(name, cam, nearer + 1.0)
                proj = _proj(name, cam)
            level_max = proj if level_max is None else max(level_max, proj)

    for f in frames:
        cam = cam_grid.get(f.view_idx)
        if cam is None:
            continue
        ranged = rank_ranges(f)
        metric, ordinal = [], []
        for o in f.observations:
            if o.state != "visible" or o.entity.lower() not in resolver:
                continue
            central = (o.bearing_deg is not None and abs(o.bearing_deg) <= TUNABLES.center_bearing_deg) or (
                o.bearing_deg is None and o.bearing_bin == "center"
            )
            if not central:
                continue
            name = resolver[o.entity.lower()]
            if o.depth_m is not None:
                metric.append((o.depth_m, name))
            elif o.entity in ranged:  # on-axis: range ≈ depth along the axis
                bearing = o.bearing_deg if o.bearing_deg is not None else _BEARING_BIN_DEG["center"]
                metric.append((ranged[o.entity] * math.cos(math.radians(bearing)), name))
            elif o.depth_rank:
                ordinal.append((float(o.depth_rank), name))
        _order(metric, cam)
        _order(ordinal, cam)

        # claim-driven ordering: a in_front_of b (view frame) ⇒ proj(a) < proj(b)
        for a, rel, b in f.pairwise:
            if rel != "in_front_of":
                continue
            ka, kb = resolver.get(a.lower()), resolver.get(b.lower())
            if ka is None or kb is None or ka == kb:
                continue
            if _proj(ka, cam) >= _proj(kb, cam):
                if kb not in locked:
                    _push_along(kb, cam, _proj(ka, cam) + 1.0)
                elif ka not in locked:
                    _push_along(ka, cam, _proj(kb, cam) - 1.0)


def _destack(positions: dict, grid_range: tuple[int, int], locked: set | None = None) -> None:
    """Same-cell de-stack: an unlocked object that lands on an occupied cell moves to the
    first free neighbouring cell (x neighbours first, then y, then diagonals). Locked
    objects never move, and an object with no free neighbour stays where it is, so shared
    cells are reduced, not ruled out."""
    lo, hi = grid_range
    locked = locked or set()
    taken: set[tuple[int, int]] = {positions[name] for name in locked if name in positions}
    for name in list(positions):
        if name in locked:
            continue
        cell = positions[name]
        if cell in taken:
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
                cand = (min(hi, max(lo, cell[0] + dx)), min(hi, max(lo, cell[1] + dy)))
                if cand not in taken:
                    positions[name] = cand
                    cell = cand
                    break
        taken.add(cell)


__all__ = ["compile_evidence_text", "compile_frame_state", "compile_world_layout"]
