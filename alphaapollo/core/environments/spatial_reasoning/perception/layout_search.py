"""Joint layout search — weighted max-satisfaction over all pairwise claims.

Sequential repair passes satisfy constraints one at a time, and each pass is free to break
what an earlier one established. Here every claim becomes a weighted term in one objective
and a deterministic hill-climb moves unlocked objects to the layout that satisfies the
most evidence at once, so more reliable claim types (text, then in_front_of, then
laterals) outweigh less reliable ones instead of being overwritten by them.

Every claim orders two objects along one camera axis (its right or forward vector) or
the world axes; only the camera's heading enters, never its position. A photo's
left/right is read as the camera's left/right: exact when the two objects are about
equally deep, approximate otherwise. Photo claims are not scored as bearings, because
camera displacements are not on the objects' metric scale and a 10x10 grid cannot hold
the angular differences. Every move pays for its displacement, so
evidence-equal layouts keep the compiled placement instead of jumping to the first grid
cell in iteration order.

Pure function of the frame state + compiled map: no tools, no RNG, no API — offline
re-runnable on stored perceiver outputs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from alphaapollo.core.environments.spatial_reasoning.perception.geometry import (
    forward_vector,
    right_vector,
)
from alphaapollo.core.environments.spatial_reasoning.perception.graph import LATERAL_RELATIONS as _LATS
from alphaapollo.core.environments.spatial_reasoning.perception.graph import FrameWorldState
from alphaapollo.core.environments.spatial_reasoning.worldstate import WorldState, coerce_facing_degrees

from .derive import pose_component_known
from ..worldstate import view_pose_known

# Weights order the claim types by reliability: stated text, then VLM in_front_of claims,
# then detector bearing gaps, then VLM lateral claims. Measured depth contributes no
# ordering rows here; in_front_of claims carry the depth-order signal.
_W_TEXT = 20.0
_W_INFRONT = 3.2
_W_LATERAL = 1.6
_W_BEARING = 2.5  # detector Δbearing >15°: continuous geometry, above VLM lateral
_W_QMARGIN = 0.5  # query-pair separation prior: a tie on the queried pair answers
# nothing (several answer options would be entailed at once); among
# layouts that satisfy the evidence equally, prefer the one that
# separates the queried objects along every camera axis. Each term is
# capped at 1 cell, but one term is added per camera axis of every view
# with a known heading, so the summed prior can exceed one evidence row.
_W_MOVE = 0.1  # per cell of displacement from the compiled placement: breaks evidence
# ties toward the measured layout; at most ~1.3 on a 10x10 grid, below
# the weakest evidence row, so it never vetoes a supported claim
_BEARING_GAP_DEG = 15.0

_DEPS = ("in_front_of", "behind")

_TIE_EPS = 0.25  # grid cells are integers: any projected gap below this is a numerical
# phantom (cos 90° ≈ 6e-17 leaks the cross-axis), not a spatial statement


@dataclass(frozen=True)
class _Row:
    """One weighted claim: ``sign`` +1 means ``a`` has the smaller coordinate along ``axis``
    (left_of / in_front_of); names are lowercased."""

    a: str
    b: str
    sign: float
    weight: float
    axis: tuple[float, float]
    text: bool = False


def _constraints(
    state: FrameWorldState,
    cams: dict[int, tuple[tuple[float, float], float]],
    known: dict[int, tuple[bool, bool, bool]] | None = None,
) -> list[_Row]:
    """Every chartable claim of the state as a weighted row (see the module docstring).

    World-scope text rows use the identity gauge (axis of view 0 = map axes).
    """
    if known is None:
        known = pose_component_known(state)
    heading_known = {v for v, flags in known.items() if flags[2]}
    rows: list[_Row] = []

    def axis_row(view: int | None, a: str, b: str, rel: str, weight: float, text: bool = False) -> None:
        if rel not in _LATS + _DEPS:
            return
        if view is None:
            fwd, rgt = (0.0, -1.0), (1.0, 0.0)  # world gauge: up/right of the grid
        elif view in cams and view in heading_known:
            yaw = cams[view][1]
            fwd, rgt = forward_vector(yaw), right_vector(yaw)
        else:
            return
        sign = 1.0 if rel in ("left_of", "in_front_of") else -1.0
        rows.append(_Row(a.lower(), b.lower(), sign, weight, rgt if rel in _LATS else fwd, text=text))

    for r in state.text_relations:
        scope = str(r.scope or "world")
        view = int(scope.split(":", 1)[1]) if scope.startswith("frame:") else (None if scope == "world" else -1)
        if view == -1:  # ego scope: not chartable in any single frame
            continue
        axis_row(view, r.subject, r.object, r.relation, _W_TEXT, text=True)

    for f in state.frames:
        for a, rel, b in f.pairwise:
            if rel == "behind":
                continue  # 'behind' claims are too unreliable to use; excluded as in compile
            axis_row(f.view_idx, a, b, rel, _W_INFRONT if rel == "in_front_of" else _W_LATERAL)
        for a, rel, b in f.camera_pairwise:
            if rel in _LATS:
                axis_row(f.view_idx, a, b, rel, _W_LATERAL)
        vis = [o for o in f.observations if o.state == "visible"]
        for i, oa in enumerate(vis):
            for ob in vis[i + 1 :]:
                if (
                    oa.bearing_deg is not None
                    and ob.bearing_deg is not None
                    and abs(oa.bearing_deg - ob.bearing_deg) > _BEARING_GAP_DEG
                ):
                    # CCW+ left-positive: larger bearing = further left in view
                    a, b = (oa, ob) if oa.bearing_deg > ob.bearing_deg else (ob, oa)
                    axis_row(f.view_idx, a.entity, b.entity, "left_of", _W_BEARING)
    return rows


def _margin(pos: dict, row: _Row) -> float | None:
    """Signed satisfaction margin (positive = the claim holds); None when an endpoint is unplaced."""
    pa, pb = pos.get(row.a), pos.get(row.b)
    if pa is None or pb is None:
        return None
    return row.sign * ((pb[0] - pa[0]) * row.axis[0] + (pb[1] - pa[1]) * row.axis[1])


def _row_score(pos: dict, row: _Row) -> float:
    m = _margin(pos, row)
    if m is None or abs(m) < _TIE_EPS:
        return 0.0  # tie satisfies nothing (and breaks nothing)
    return row.weight if m > 0 else -row.weight


def _holds(pos: dict, row: _Row) -> bool:
    m = _margin(pos, row)
    return m is not None and m >= _TIE_EPS


def _qmargin(pos: dict, qrow: tuple) -> float:
    axis, _cam, a, b = qrow
    pa, pb = pos.get(a), pos.get(b)
    if pa is None or pb is None:
        return 0.0
    gap = abs((pb[0] - pa[0]) * axis[0] + (pb[1] - pa[1]) * axis[1])
    return _W_QMARGIN * min(gap, 1.0)


def satisfy_text_positions(
    positions: dict, state: FrameWorldState, cams: dict, grid_range: tuple[int, int], known: dict | None = None
) -> set[str]:
    """Establish chartable text claims before locking their endpoints.

    Preserve every already-satisfied text row. Prefer a nearest single-endpoint
    repair, then a joint pair repair (needed at grid boundaries). Contradictory
    or locally infeasible claims remain unsatisfied, not falsely locked. Search
    is bounded by the finite grid and the number of text rows.
    """
    resolver = {name.lower(): name for name in positions}
    pos = {name.lower(): cell for name, cell in positions.items()}
    rows = [
        row for row in _constraints(state, cams, known) if row.text and row.a in pos and row.b in pos and row.a != row.b
    ]
    cells = [(x, y) for x in range(grid_range[0], grid_range[1] + 1) for y in range(grid_range[0], grid_range[1] + 1)]
    occupied = {tuple(cam[0]) for cam in cams.values()}

    def cost(pa, old_a, pb, old_b):
        return sum((x - y) ** 2 for x, y in zip(pa, old_a)) + sum((x - y) ** 2 for x, y in zip(pb, old_b))

    accepted = [row for row in rows if _holds(pos, row)]
    for _ in range(len(rows)):
        changed = False
        for row in rows:
            if _holds(pos, row):
                if row not in accepted:
                    accepted.append(row)
                continue
            a, b = row.a, row.b
            old_a, old_b = pos[a], pos[b]
            best, best_cost = None, None
            # Prefer a feasible repair with no endpoint on a camera cell.
            # If impossible, retain text satisfaction rather than silently break it.
            for allow_occupied in (False, True):
                candidates = [((cell, old_b) for cell in cells), ((old_a, cell) for cell in cells)]
                for pairs in candidates:
                    for pa, pb in pairs:
                        if not allow_occupied and (pa in occupied or pb in occupied):
                            continue
                        pos[a], pos[b] = pa, pb
                        c = cost(pa, old_a, pb, old_b)
                        if (
                            (best_cost is None or c < best_cost)
                            and _holds(pos, row)
                            and all(_holds(pos, r) for r in accepted)
                        ):
                            best, best_cost = (pa, pb), c
                if best is None:
                    for pa in cells:
                        for pb in cells:
                            if not allow_occupied and (pa in occupied or pb in occupied):
                                continue
                            pos[a], pos[b] = pa, pb
                            c = cost(pa, old_a, pb, old_b)
                            if (
                                (best_cost is None or c < best_cost)
                                and _holds(pos, row)
                                and all(_holds(pos, r) for r in accepted)
                            ):
                                best, best_cost = (pa, pb), c
                if best is not None:
                    break
            pos[a], pos[b] = best if best is not None else (old_a, old_b)
            if best is not None:
                accepted.append(row)
                changed = True
        if not changed:
            break
    for name, cell in pos.items():
        positions[resolver[name]] = cell
    return {resolver[name] for row in accepted for name in (row.a, row.b)}


def refine_layout(state: FrameWorldState, ws: WorldState) -> WorldState:
    """Hill-climb unlocked objects over the grid to the max-satisfaction layout.

    Deterministic: fixed iteration order, strict-improvement acceptance, no RNG. Text
    relation endpoints stay locked (text is authoritative, exactly as the greedy passes
    treat it). Cameras are taken as solved — this pass owns object placement only.
    """
    cams: dict[int, tuple[tuple[float, float], float]] = {}
    known: dict[int, tuple[bool, bool, bool]] = {}
    for i, v in enumerate(ws.views):
        yaw = coerce_facing_degrees(v.facing)
        if v.position is not None and yaw is not None:
            view_idx = state.frames[i].view_idx if i < len(state.frames) else i
            cams[view_idx] = ((float(v.position[0]), float(v.position[1])), float(yaw))
            known[view_idx] = view_pose_known(v)
    rows = _constraints(state, cams, known)
    qrows: list[tuple] = []
    for a, b in getattr(state, "query_pairs", ()) or ():
        for view, (cam, yaw) in cams.items():
            if not known[view][2]:
                continue
            qrows.append((right_vector(yaw), cam, a.lower(), b.lower()))
            qrows.append((forward_vector(yaw), cam, a.lower(), b.lower()))
    if not rows and not qrows:
        return ws

    pos = {o.name.lower(): (float(o.position[0]), float(o.position[1])) for o in ws.objects}
    locked = set(satisfy_text_positions(pos, state, cams, ws.grid_range, known))
    origin = dict(pos)
    movable = sorted(n for n in pos if n not in locked)
    lo, hi = ws.grid_range
    cells = [(float(x), float(y)) for x in range(int(lo), int(hi) + 1) for y in range(int(lo), int(hi) + 1)]
    taken_by_view = {tuple(map(float, v.position)) for v in ws.views if v.position is not None}

    # Only terms touching the moved object change, so each candidate is scored locally.
    rows_of = {name: [r for r in rows if name in (r.a, r.b)] for name in movable}
    q_of = {name: [q for q in qrows if name in (q[2], q[3])] for name in movable}

    def local(name: str) -> float:
        s = sum(_row_score(pos, r) for r in rows_of[name]) + sum(_qmargin(pos, q) for q in q_of[name])
        return s - _W_MOVE * math.dist(pos[name], origin[name])

    for _sweep in range(6):  # bounded; stops early when a sweep moves nothing
        improved = False
        for name in movable:
            keep = pos[name]
            base = local(name)
            best_cell, best_gain = None, 1e-9
            for cell in cells:
                if cell == keep or cell in taken_by_view:
                    continue
                pos[name] = cell
                gain = local(name) - base
                if gain > best_gain:
                    best_cell, best_gain = cell, gain
            pos[name] = best_cell if best_cell is not None else keep
            improved = improved or best_cell is not None
        if not improved:
            break

    # de-stack: an object sharing a cell moves to the NEAREST free cell that keeps every
    # satisfied text row (ties by y, then x); it stays put only when no such cell exists
    used: dict[tuple[float, float], str] = {pos[name]: name for name in locked}
    hard_rows = [row for row in rows if row.text and _holds(pos, row)]

    def admissible(name: str, cell: tuple[float, float]) -> bool:
        trial = {**pos, name: cell}
        return all(_holds(trial, row) for row in hard_rows)

    for name in sorted(pos):
        if name in locked:
            continue
        cell = pos[name]
        if cell in used or cell in taken_by_view or not admissible(name, cell):
            free = [c for c in cells if c not in used and c not in taken_by_view]
            free.sort(key=lambda c: (math.dist(c, cell), c[1], c[0]))
            cell = next((c for c in free if admissible(name, c)), cell)
        used[cell] = name
        pos[name] = cell

    return ws.model_copy(
        update={
            "objects": tuple(
                o.model_copy(update={"position": tuple(map(int, pos[o.name.lower()]))}) for o in ws.objects
            )
        }
    )


__all__ = ["refine_layout"]
