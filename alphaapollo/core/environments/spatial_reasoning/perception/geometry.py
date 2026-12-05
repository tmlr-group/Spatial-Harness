"""Geometry — back-projection and bbox helpers (pure, no I/O).

Projects image-space detections (bounding box + depth) onto the BEV grid, following the
convention fixed in ``worldstate.py``: integer grid, +x right, +y DOWN, facing yaw degrees
right=0 CCW-positive.

Back-projection is intentionally approximate — monocular depth and reloc3r translation
are scale-ambiguous. Precision does not matter for the relation-consistent cogmap; the
critical-relation correction absorbs gross error.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

Bbox = tuple[float, float, float, float]


def bbox_center(bbox: Bbox) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def bbox_iou(a: Bbox, b: Bbox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def forward_vector(yaw_deg: float) -> tuple[float, float]:
    """World forward unit vector for a camera facing ``yaw_deg`` (right=0 CCW, y-down).

    right(0)→(1,0), up(90)→(0,-1), left(180)→(-1,0), down(270)→(0,1).
    """
    r = math.radians(yaw_deg)
    return math.cos(r), -math.sin(r)


def right_vector(yaw_deg: float) -> tuple[float, float]:
    """World vector for the camera's image-right (+x in the image), y-down.

    right(0)→(0,1), up(90)→(1,0), left(180)→(0,-1), down(270)→(-1,0).
    """
    r = math.radians(yaw_deg)
    return math.sin(r), math.cos(r)


def pixel_bearing_deg(bbox: Bbox, intrinsics: Mapping[str, float]) -> float | None:
    """Horizontal angle of the bbox center off the optical axis. CCW+ (left of axis positive),
    so a world ray direction is simply ``cam_yaw + bearing``. None without fx/cx."""
    fx, cx = intrinsics.get("fx"), intrinsics.get("cx")
    if not fx or cx is None:
        return None
    px, _py = bbox_center(bbox)
    return -math.degrees(math.atan2(px - float(cx), float(fx)))


def pixel_elevation_deg(bbox: Bbox, intrinsics: Mapping[str, float]) -> float | None:
    """Vertical angle of the bbox center off the optical axis, up positive (image y is down)."""
    fy, cy = intrinsics.get("fy"), intrinsics.get("cy")
    if not fy or cy is None:
        return None
    _px, py = bbox_center(bbox)
    return math.degrees(math.atan2(float(cy) - py, float(fy)))


def polar_to_world(
    origin: tuple[float, float],
    direction_deg: float,
    dist: float,
) -> tuple[float, float]:
    """Point ``dist`` away from ``origin`` along a world direction (y-down convention).
    Callers pass ``cam_yaw + bearing`` as the direction for camera-frame observations."""
    fx, fy = forward_vector(direction_deg)
    return origin[0] + dist * fx, origin[1] + dist * fy


def forward_distance(point: tuple[float, float], cam_pos: tuple[float, float], cam_yaw: float) -> float:
    """Signed distance of ``point`` along the camera's viewing axis (negative = behind it)."""
    fx, fy = forward_vector(cam_yaw)
    return (point[0] - cam_pos[0]) * fx + (point[1] - cam_pos[1]) * fy


def snap_direction_8way(x: float, y: float) -> tuple[int, int]:
    """Unit-vector → nearest of the 8 grid directions by ANGLE (22.5° sector boundaries).

    Per-component ``round(v/mmax)`` splits at 26.6°/63.4° instead — a diagonal's weaker
    component gets zeroed, so "diagonally forward and right" would flatten to "right"."""
    ang = math.atan2(y, x)
    snapped = round(ang / (math.pi / 4.0)) * (math.pi / 4.0)
    return int(round(math.cos(snapped))), int(round(math.sin(snapped)))


def clamp_to_grid(pos: tuple[float, float], grid_range: tuple[int, int]) -> tuple[int, int]:
    lo, hi = grid_range
    gx = min(hi, max(lo, int(round(pos[0]))))
    gy = min(hi, max(lo, int(round(pos[1]))))
    return gx, gy


__all__ = [
    "Bbox",
    "bbox_center",
    "bbox_iou",
    "clamp_to_grid",
    "forward_distance",
    "forward_vector",
    "pixel_bearing_deg",
    "pixel_elevation_deg",
    "polar_to_world",
    "right_vector",
    "snap_direction_8way",
]
