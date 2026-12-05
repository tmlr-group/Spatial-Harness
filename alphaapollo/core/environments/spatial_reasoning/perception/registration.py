"""Cross-view registration vocabulary shared by the frame factories: bearing→yaw offsets,
turn/move deltas, and the 45°/180° snap helpers. Yaw is snapped to 45° bins — coarse by
design; relation-level consistency is the target, not odometry.
"""

from __future__ import annotations

BEARING_OFFSET_DEG = {"left": 45.0, "center": 0.0, "right": -45.0}  # image third → yaw offset (CCW+)
TURN_DELTA_DEG = {"none": 0.0, "left": 90.0, "right": -90.0, "around": 180.0}
MOVE_STEP = {  # camera-frame (forward, lateral-right) unit step
    "none": (0.0, 0.0),
    "forward": (1.0, 0.0),
    "backward": (-1.0, 0.0),
    "left": (0.0, -1.0),
    "right": (0.0, 1.0),
    "forward_left": (1.0, -1.0),
    "forward_right": (1.0, 1.0),
    "backward_left": (-1.0, -1.0),
    "backward_right": (-1.0, 1.0),
}


def _snap45(deg: float) -> float:
    return (round(float(deg) / 45.0) * 45.0) % 360.0


def _wrap180(deg: float) -> float:
    return (float(deg) + 180.0) % 360.0 - 180.0


__all__ = ["BEARING_OFFSET_DEG", "MOVE_STEP", "TURN_DELTA_DEG"]
