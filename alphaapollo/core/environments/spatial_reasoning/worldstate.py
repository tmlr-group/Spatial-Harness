"""WorldState and cogmap normalization for spatial reasoning.

The Perceiver emits a thin WorldState with numeric yaw facings. Object facings
are passed to the MuJoCo engine as cardinal labels (up/down/left/right); view
facings stay numeric yaw degrees. This module is the single adapter at that
boundary.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
import math
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict

SCHEMA_VERSION = "v1"
FACING_TO_YAW_DEG = {"right": 0.0, "up": 90.0, "left": 180.0, "down": 270.0}
_cfg = ConfigDict(extra="forbid", frozen=True, validate_assignment=True)


class Evidence(BaseModel):
    model_config = _cfg
    view_idx: int
    bbox: tuple[float, float, float, float]
    depth_m: Optional[float] = None
    grid: Optional[tuple[int, int]] = None
    confidence: float = 1.0


class CogObject(BaseModel):
    model_config = _cfg
    name: str
    position: tuple[int, int]
    facing: Optional[float] = None
    evidence: tuple[Evidence, ...] = ()


class CogView(BaseModel):
    model_config = _cfg
    name: str
    position: tuple[int, int]
    facing: Optional[float] = None
    # Maps without pose flags (such as GT maps) have fully known poses.
    x_known: bool = True
    y_known: bool = True
    facing_known: bool = True


def view_pose_known(view) -> tuple[bool, bool, bool]:
    """Return (x, y, facing) evidence flags; an absent flag means known."""
    getter = view.get if isinstance(view, Mapping) else lambda key, default: getattr(view, key, default)
    return tuple(getter(key, True) is True for key in ("x_known", "y_known", "facing_known"))


class CriticalRelation(BaseModel):
    model_config = _cfg
    subject: str
    relation: str
    object: str


class WorldState(BaseModel):
    model_config = _cfg
    schema_version: Literal["v1"] = SCHEMA_VERSION
    objects: tuple[CogObject, ...] = ()
    views: tuple[CogView, ...] = ()
    critical_relations: tuple[CriticalRelation, ...] = ()
    grid_range: tuple[int, int] = (0, 9)
    grid_scale: float = 1.0


def coerce_facing_degrees(value: Any) -> float:
    """Coerce a numeric or cardinal-label facing into right-zero CCW yaw degrees."""
    if value is None or value == "":
        raise ValueError("facing is missing")
    if isinstance(value, bool):
        raise ValueError("boolean is not a valid facing")
    if isinstance(value, (int, float)):
        angle = float(value)
    else:
        text = str(value).strip().lower()
        if text in FACING_TO_YAW_DEG:
            angle = FACING_TO_YAW_DEG[text]
        else:
            numeric = text.removesuffix("degrees").removesuffix("degree").removesuffix("deg").removesuffix("°").strip()
            angle = float(numeric)
    if not math.isfinite(angle):
        raise ValueError(f"facing angle must be finite, got {value!r}")
    angle %= 360.0
    return 0.0 if abs(angle) < 1e-9 or abs(angle - 360.0) < 1e-9 else angle


def facing_label_from_yaw(value: Any) -> str:
    """Return the nearest cardinal label, the object-facing format of the MuJoCo engine."""
    yaw = coerce_facing_degrees(value)
    if yaw < 45.0 or yaw >= 315.0:
        return "right"
    if yaw < 135.0:
        return "up"
    if yaw < 225.0:
        return "left"
    return "down"


def normalize_cogmap_for_mujoco(cogmap: dict[str, Any]) -> dict[str, Any]:
    """Normalize a WorldState/cogmap dict to the cogmap shape the MuJoCo engine loads.

    View facings default to ``up`` when omitted. Object facings remain optional,
    but numeric values are label-normalized
    when present so the renderer can draw orientation markers.
    """
    if not isinstance(cogmap, dict):
        raise TypeError(f"cogmap must be a dict, got {type(cogmap).__name__}")
    out = copy.deepcopy(cogmap)
    objects = out.get("objects")
    views = out.get("views")
    if not isinstance(objects, (list, tuple)) or not isinstance(views, (list, tuple)):
        raise ValueError("cogmap must contain sequence-valued 'objects' and 'views'")
    out["objects"] = [dict(item) if isinstance(item, dict) else item for item in objects]
    out["views"] = [dict(item) if isinstance(item, dict) else item for item in views]
    objects = out["objects"]
    views = out["views"]

    for item in objects:
        if isinstance(item, dict) and item.get("facing") not in (None, ""):
            if isinstance(item.get("position"), tuple):
                item["position"] = list(item["position"])
            item["facing"] = facing_label_from_yaw(item["facing"])
        elif isinstance(item, dict) and isinstance(item.get("position"), tuple):
            item["position"] = list(item["position"])
    for view in views:
        if not isinstance(view, dict):
            continue
        if isinstance(view.get("position"), tuple):
            view["position"] = list(view["position"])
        view["facing"] = coerce_facing_degrees(
            view.get("facing", 90.0) if view.get("facing") not in (None, "") else 90.0
        )
    return out


__all__ = [
    "CogObject",
    "CogView",
    "view_pose_known",
    "CriticalRelation",
    "Evidence",
    "FACING_TO_YAW_DEG",
    "SCHEMA_VERSION",
    "WorldState",
    "coerce_facing_degrees",
    "facing_label_from_yaw",
    "normalize_cogmap_for_mujoco",
]
