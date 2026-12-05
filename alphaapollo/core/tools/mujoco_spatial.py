# tools/mujoco_spatial.py
"""
MuJoCo-based spatial reasoning executor.

Reconstructs a cognitive map or metric scene in the MuJoCo physics engine and
renders it headless via EGL in an isolated render process.

  * World units are meters.
  * Scenes are rebuilt via MJCF XML recompilation per query.
  * Object bounding boxes are computed by projecting proxy AABBs to screen.

The tool group drives the executor through set_cognitive_map, set_metric_scene,
set_problem_id, clear_scene and disconnect. Model code reaches only the methods in
``ENGINE_METHODS`` (camera control, capture and queries), through ``_ExecutorProxy``.
"""

from __future__ import annotations

import atexit
import builtins as _builtins
import colorsys
import difflib
import hashlib
import json
import logging
import math
import os
import re
import sys
import threading
import time
import types
import uuid
from collections.abc import Mapping
from typing import Any, Optional

import numpy as np

# MuJoCo needs a GL backend. On headless machines EGL is the only one that
# works without a display. Set a default BEFORE importing mujoco so users do
# not have to configure it themselves.
os.environ.setdefault("MUJOCO_GL", "egl")

import cv2  # noqa: E402
import mujoco  # noqa: E402

from alphaapollo.core.environments.spatial_reasoning.worldstate import FACING_TO_YAW_DEG, coerce_facing_degrees

logger = logging.getLogger(__name__)

_SAFE_EXEC_BUILTINS = {
    name: getattr(_builtins, name)
    for name in (
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "enumerate",
        "Exception",
        "float",
        "int",
        "isinstance",
        "len",
        "list",
        "max",
        "min",
        "print",
        "range",
        "round",
        "set",
        "sorted",
        "str",
        "sum",
        "tuple",
        "ValueError",
        "zip",
    )
}


class _ReadOnlyModule(types.ModuleType):
    def __setattr__(self, name, value):
        raise AttributeError(f"{self.__name__}.{name} is read-only in mujoco_code")

    def __delattr__(self, name):
        raise AttributeError(f"{self.__name__}.{name} is read-only in mujoco_code")


def _read_only_copy(module) -> types.ModuleType:
    copy = _ReadOnlyModule(module.__name__)
    for name in dir(module):
        if not name.startswith("_"):
            types.ModuleType.__setattr__(copy, name, getattr(module, name))
    return copy


# Model code gets its own read-only copy of ``math``: assigning e.g. ``math.cos`` must not
# change the engine's camera arithmetic, which uses the real module.
SANDBOX_MATH = _read_only_copy(math)


def _math_only_import(name, globals=None, locals=None, fromlist=(), level=0):
    """``import math`` is the one import model code may use."""
    if name == "math" and level == 0:
        return SANDBOX_MATH
    raise ImportError(f"Only 'import math' is allowed in mujoco_code, not {name!r}.")


_SAFE_EXEC_BUILTINS["__import__"] = _math_only_import

_FORBIDDEN_EXEC_NAMES = {
    "__builtins__",
    "__import__",
    "breakpoint",
    "compile",
    "delattr",
    "dir",
    "eval",
    "exec",
    "getattr",
    "globals",
    "help",
    "input",
    "locals",
    "open",
    "setattr",
    "vars",
}

# Attributes that lead from an object in the namespace to interpreter frames, and with them to
# the host's globals. ``format`` and ``format_map`` are here because a format string can walk
# attributes (``"{0.__class__}"``) where the syntax check cannot see them; f-strings remain
# available and are checked like any other expression.
_FORBIDDEN_EXEC_ATTRIBUTES = frozenset(
    {
        "ag_await",
        "ag_code",
        "ag_frame",
        "cr_await",
        "cr_code",
        "cr_frame",
        "f_back",
        "f_builtins",
        "f_code",
        "f_globals",
        "f_locals",
        "f_trace",
        "gi_code",
        "gi_frame",
        "gi_yieldfrom",
        "tb_frame",
        "tb_next",
        "format",
        "format_map",
    }
)


# =============================================================================
# Scene XML template
# =============================================================================

_SCENE_TEMPLATE = """<mujoco model="spatial_scene">
  <compiler angle="radian" autolimits="true"/>
  <option gravity="0 0 0" timestep="0.01"/>
  <visual>
    <headlight diffuse="0.55 0.55 0.55" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="90" elevation="-20" offwidth="{offwidth}" offheight="{offheight}"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.55 0.72 0.92" rgb2="0.9 0.95 1.0" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.18 0.22 0.28" rgb2="0.28 0.32 0.38" width="512" height="512"/>
    <material name="grid_mat" texture="grid" texrepeat="10 10" reflectance="0.08"/>
  </asset>
  <worldbody>
    <light pos="5 5 10" dir="-0.3 -0.3 -1" diffuse="0.85 0.85 0.85"/>
    <light pos="-5 -5 10" dir="0.3 0.3 -1" diffuse="0.55 0.55 0.55"/>
{floor_xml}
    <camera name="agent_cam" pos="0 0 1.5" fovy="60" xyaxes="1 0 0 0 0 1"/>
{objects_xml}
  </worldbody>
</mujoco>
"""


def _rect_intersection_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    """Area of overlap between two axis-aligned rects."""
    overlap_w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    overlap_h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return overlap_w * overlap_h


_METRIC_COORDINATE_CONVENTION = "x right, y forward, z up; metres"
_METRIC_NEAR_PLANE_M = 0.01


class CogmapDataError(ValueError):
    """Raised when a cognitive map fails structural validation.

    Distinct from plain ``ValueError`` so data-layer issues can be told
    apart from ``ValueError`` raised by VLM-generated bad tool calls.
    """

    pass


class MetricSceneDataError(ValueError):
    """Raised when a metric scene violates the executor contract."""

    pass


def _validate_cogmap(cog_map: dict[str, Any]) -> None:
    """Hard-validate every view's numeric or cardinal-label facing before rendering."""
    views = cog_map.get("views", [])
    for idx, view in enumerate(views):
        name = view.get("name", f"<view index {idx}>")
        if "facing" not in view or view["facing"] is None:
            raise CogmapDataError(f"cogmap view {name!r} is missing the 'facing' key")
        try:
            coerce_facing_degrees(view["facing"])
        except (TypeError, ValueError) as exc:
            raise CogmapDataError(f"cogmap view {name!r} has invalid facing={view['facing']!r}") from exc


def _metric_vector(value: Any, field: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise MetricSceneDataError(f"{field} must be a three-element numeric vector")
    if any(isinstance(item, bool) for item in value):
        raise MetricSceneDataError(f"{field} must contain numeric values, not booleans")
    try:
        result = [float(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise MetricSceneDataError(f"{field} must contain numeric values") from exc
    if not all(math.isfinite(item) for item in result):
        raise MetricSceneDataError(f"{field} contains a non-finite value")
    return result


def _finite_number(value: Any, what: str) -> float:
    """A navigation argument: a finite int/float (NaN/inf would poison the camera pose)."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number, got {value!r}")
    return float(value)


def _metric_camera_basis(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return right/up axes matching ``_camera_quat`` for a forward vector."""
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(direction, world_up)
    norm = float(np.linalg.norm(right))
    if norm < 1e-9:
        right = np.array([0.0, -1.0, 0.0])
    else:
        right /= norm
    return right, np.cross(right, direction)


def _normalize_metric_scene(metric_scene: Any) -> dict[str, Any]:
    """Validate and normalize the canonical continuous-box scene contract."""
    if isinstance(metric_scene, str):
        if not metric_scene.strip():
            raise MetricSceneDataError("metric scene JSON is empty")
        try:
            metric_scene = json.loads(metric_scene)
        except json.JSONDecodeError as exc:
            raise MetricSceneDataError(f"metric scene has invalid JSON: {exc}") from exc
    if not isinstance(metric_scene, Mapping):
        raise MetricSceneDataError(f"metric scene must be a mapping, got {type(metric_scene).__name__}")

    convention = metric_scene.get("coordinate_convention")
    if convention != _METRIC_COORDINATE_CONVENTION:
        raise MetricSceneDataError(f"metric scene coordinate_convention must be {_METRIC_COORDINATE_CONVENTION!r}")

    camera = metric_scene.get("camera")
    if not isinstance(camera, Mapping):
        raise MetricSceneDataError("metric scene camera must be a mapping")
    camera_position = _metric_vector(camera.get("position_m"), "camera.position_m")
    look_direction = np.asarray(
        _metric_vector(camera.get("look_direction"), "camera.look_direction"),
        dtype=np.float64,
    )
    direction_norm = float(np.linalg.norm(look_direction))
    if direction_norm <= 1e-9:
        raise MetricSceneDataError("camera.look_direction must not be the zero vector")
    look_direction /= direction_norm

    objects = metric_scene.get("objects")
    if not isinstance(objects, list) or not objects:
        raise MetricSceneDataError("metric scene objects must be a non-empty list")
    normalized_objects: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    camera_position_array = np.asarray(camera_position, dtype=np.float64)
    for index, raw_object in enumerate(objects):
        if not isinstance(raw_object, Mapping):
            raise MetricSceneDataError(f"metric scene objects[{index}] must be a mapping")
        name = raw_object.get("name")
        if not isinstance(name, str) or not name.strip():
            raise MetricSceneDataError(f"metric scene objects[{index}].name must be a non-empty string")
        name_key = name.casefold()
        if name_key in seen_names:
            raise MetricSceneDataError(f"metric scene object names must be unique: {name!r}")
        seen_names.add(name_key)
        center = _metric_vector(raw_object.get("center_m"), f"objects[{index}].center_m")
        extent = _metric_vector(raw_object.get("extent_m"), f"objects[{index}].extent_m")
        if any(value <= 0.0 for value in extent):
            raise MetricSceneDataError(f"objects[{index}].extent_m must be strictly positive")

        # Every proxy must lie completely in front of the camera. Otherwise a
        # render can be technically successful but omit the requested object.
        half_depth = 0.5 * float(np.dot(np.abs(look_direction), np.asarray(extent)))
        center_depth = float(np.dot(np.asarray(center, dtype=np.float64) - camera_position_array, look_direction))
        if center_depth - half_depth <= _METRIC_NEAR_PLANE_M:
            raise MetricSceneDataError(f"{name!r}: metric proxy intersects or lies behind the camera plane")
        normalized_objects.append({"name": name, "center_m": center, "extent_m": extent})

    measurements = metric_scene.get("measurements")
    if not isinstance(measurements, list) or not all(isinstance(measurement, Mapping) for measurement in measurements):
        raise MetricSceneDataError("metric scene measurements must be a list of mappings")

    return {
        "coordinate_convention": _METRIC_COORDINATE_CONVENTION,
        "camera": {
            "position_m": camera_position,
            "look_direction": [float(value) for value in look_direction],
        },
        "objects": normalized_objects,
        "measurements": [dict(measurement) for measurement in measurements],
    }


class MuJoCoSpatialExecutor:
    """
    MuJoCo-backed spatial reasoning executor.

    Coordinate conventions:
      * Grid (x, y) in the cognitive map maps to world (x, y) in meters via
        grid_scale. Z is up.
      * Yaw is measured around +Z, with yaw=0 pointing at +X.
      * The grid "facing" string maps to yaw as:
            right → 0, up → 90, left → 180, down → 270.
    """

    _FACING_TO_YAW = FACING_TO_YAW_DEG

    # -------------------------------------------------------------------------
    # Initialization
    # -------------------------------------------------------------------------

    def __init__(self, mujoco_config: Optional[dict[str, Any]] = None):
        """
        Args:
            mujoco_config: Optional dict with the following keys:
                output_dir     (str,   default "mujoco_captures")
                grid_scale     (float, default 1.0)   meters per grid unit
                cylinder_height(float, default 1.5)   meters
                cylinder_radius(float, default 0.3)   meters
                image_width    (int,   default 800)
                image_height   (int,   default 600)
                camera_z       (float, default 1.5)   eye height in meters
                camera_fovy    (float, default: a 90-degree horizontal field of view)  degrees
        """
        cfg = self._to_dict(mujoco_config or {})

        self.render_timeout = float(cfg.get("render_timeout", 20.0))
        self.render_lock_path = cfg.get("render_lock_path", os.environ.get("SPATIAL_HARNESS_RENDER_LOCK_PATH"))

        self.output_dir: str = cfg.get("output_dir", "mujoco_captures")
        self.grid_scale: float = float(cfg.get("grid_scale", 1.0))
        if not math.isfinite(self.grid_scale) or self.grid_scale <= 0:
            raise ValueError("grid_scale must be finite and positive (metres per grid unit).")
        self.cylinder_height: float = float(cfg.get("cylinder_height", 1.5))
        self.cylinder_radius: float = float(cfg.get("cylinder_radius", 0.3))
        self.image_width: int = int(cfg.get("image_width", 800))
        self.image_height: int = int(cfg.get("image_height", 600))
        self.camera_z: float = float(cfg.get("camera_z", 1.5))
        # A 90-degree horizontal view: four wall-aligned captures cover the full
        # circle without diagonal gaps (60-degree fovy at 4:3 left 38-52 degrees unseen).
        horizontal_fov = math.radians(90.0)
        default_fovy = math.degrees(
            2.0 * math.atan(math.tan(horizontal_fov / 2.0) * self.image_height / self.image_width)
        )
        self.camera_fovy: float = float(cfg.get("camera_fovy", default_fovy))

        os.makedirs(self.output_dir, exist_ok=True)

        # Scene state
        self.cognitive_map: Optional[dict[str, Any]] = None
        self.metric_scene: Optional[dict[str, Any]] = None
        self.mj_map: Optional[dict[str, Any]] = None
        self.is_reconstructed: bool = False
        self.model: Optional[mujoco.MjModel] = None
        self.data: Optional[mujoco.MjData] = None
        self.renderer = None  # RenderProcess, started lazily
        self._cam_id: Optional[int] = None
        self._active_camera_fovy = self.camera_fovy

        # Current camera pose
        self.cam_pos = np.array([0.0, 0.0, self.camera_z], dtype=np.float64)
        self.cam_yaw = 0.0
        self.cam_pitch = 0.0

        # Capture bookkeeping
        self._capture_counter = 0
        self.problem_id = "unknown"
        self.current_round = 0
        self._last_capture_metadata: Optional[dict[str, Any]] = None
        self._last_capture_path: Optional[str] = None
        self._capture_metadata_by_path: dict[str, dict[str, Any]] = {}
        self._api_lock = threading.RLock()
        # Per-executor uniqueness tag so concurrent executors sharing the
        # same output_dir cannot collide on capture filenames and silently
        # overwrite each other's captures.
        self._instance_tag = uuid.uuid4().hex[:8]

        # Abort signal for cooperative cancellation. When the surrounding
        # SpatialReasoningToolGroup._execute_with_timeout hits exec_timeout it
        # sets this event on the abandoned executor; the trace hook of
        # _exec_in_shared_namespace and _ExecutorProxy then stop the orphaned
        # daemon thread.
        self._abort_event = threading.Event()

        # Close the render process at interpreter exit.
        self._atexit_hook = self._atexit_disconnect
        atexit.register(self._atexit_hook)

        logger.info(
            "MuJoCoSpatialExecutor initialized: image=%dx%d, grid_scale=%.2f, cylinder h/r=%.2f/%.2f, fovy=%.1f",
            self.image_width,
            self.image_height,
            self.grid_scale,
            self.cylinder_height,
            self.cylinder_radius,
            self.camera_fovy,
        )

    def _atexit_disconnect(self):
        """atexit hook: suppress teardown errors, they're noise at this point."""
        try:
            self.disconnect()
        except Exception:
            pass

    @staticmethod
    def _to_dict(cfg):
        """Convert OmegaConf / dict to plain dict."""
        if cfg is None:
            return {}
        try:
            from omegaconf import OmegaConf

            if OmegaConf.is_config(cfg):
                return OmegaConf.to_container(cfg, resolve=True)
        except ImportError:
            pass
        return dict(cfg) if cfg else {}

    def abort_render(self):
        """Cancel isolated native work without waiting on the executor API lock."""
        if self.renderer is not None:
            self.renderer.abort()

    def disconnect(self):
        """Release MuJoCo resources. Safe to call multiple times."""
        hook = getattr(self, "_atexit_hook", None)
        if hook is not None:
            try:
                atexit.unregister(hook)
            except Exception:
                pass
            self._atexit_hook = None
        self._shutdown_renderer(self.renderer)
        self.renderer = None
        self.model = None
        self.data = None
        self._cam_id = None
        self.is_reconstructed = False
        logger.info("MuJoCoSpatialExecutor disconnected")

    @staticmethod
    def _shutdown_renderer(renderer):
        """Close a render process; errors during teardown are ignored."""
        if renderer is None:
            return
        try:
            renderer.close()
        except Exception:
            pass

    # -------------------------------------------------------------------------
    # Scene management
    # -------------------------------------------------------------------------

    def set_cognitive_map(self, cognitive_map):
        """Store a new cognitive map and compile its scene (renderer starts lazily).

        Raises ``CogmapDataError`` if any view is missing ``facing`` or has
        an invalid value — fail fast at the data-load boundary instead of
        silently defaulting to ``yaw=90°`` at ``set_camera`` time. Compiling
        here makes a scene that cannot be built fail before the first model
        step instead of surfacing as a tool error inside the rollout.
        """
        self.clear_scene()
        if isinstance(cognitive_map, str):
            cognitive_map = json.loads(cognitive_map)
        _validate_cogmap(cognitive_map)
        self.cognitive_map = cognitive_map
        self.metric_scene = None
        self.mj_map = None
        self.is_reconstructed = False
        self.current_round = 0
        self.reconstruct()
        logger.info(
            "Cognitive map set: %d objects, %d views",
            len(cognitive_map.get("objects", [])),
            len(cognitive_map.get("views", [])),
        )

    def set_metric_scene(self, metric_scene: Any) -> None:
        """Store a validated continuous metric scene and compile it (renderer starts lazily).

        A metric scene and a cognitive map are mutually exclusive. Validation
        completes before replacing the active state, so malformed input leaves
        the prior scene untouched.
        """
        normalized = _normalize_metric_scene(metric_scene)
        self.clear_scene()
        self.metric_scene = normalized
        self.cognitive_map = None
        self.mj_map = None
        self.is_reconstructed = False
        self.current_round = 0
        self.reconstruct()
        logger.info("Metric scene set: %d continuous box objects", len(normalized["objects"]))

    def set_problem_id(self, problem_id):
        # Some IDs contain "/", ":", "\\", or control characters. The ID names
        # diagnostic files and log lines only, never a capture file (the model
        # can read capture paths). Sanitize once here so every use of
        # `self.problem_id` is filesystem-safe.
        raw = str(problem_id) if problem_id is not None else "unknown"
        sanitized = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in raw)
        if not sanitized:
            sanitized = "unknown"
        if sanitized != raw:
            logger.info(
                "Problem ID sanitized for filesystem safety: %r -> %r",
                raw,
                sanitized,
            )
        self.problem_id = sanitized
        self.current_round = 0
        logger.info("Problem ID set to: %s", self.problem_id)

    def clear_scene(self):
        """Drop the compiled model; the next reconstruct() rebuilds from scratch.

        Also resets per-problem transient state — camera pose, capture
        counter, last-capture bookkeeping, and the path→metadata cache —
        so the next problem cannot inherit the previous problem's camera
        orientation or inadvertently receive a stale PNG path through the
        ``_last_capture_path`` fallback in ``mujoco_spatial()``.
        """
        self._shutdown_renderer(self.renderer)
        self.renderer = None
        self.model = None
        self.data = None
        self._cam_id = None
        self.mj_map = None
        self.is_reconstructed = False
        self._active_camera_fovy = self.camera_fovy
        # Transient state that must not leak across problems.
        self.cam_pos = np.array([0.0, 0.0, self.camera_z], dtype=np.float64)
        self.cam_yaw = 0.0
        self.cam_pitch = 0.0
        self._capture_counter = 0
        self._last_capture_path = None
        self._last_capture_metadata = None
        self._capture_metadata_by_path.clear()

    def _ensure_reconstructed(self):
        if not self.is_reconstructed and (self.cognitive_map is not None or self.metric_scene is not None):
            self.reconstruct()

    def _ensure_renderer(self):
        self._ensure_reconstructed()
        if self.model is None or self.data is None:
            raise RuntimeError("MuJoCo scene is not reconstructed")
        if self.renderer is not None and not self.renderer.alive:
            self.renderer.close()
            self.renderer = None
        if self.renderer is None:
            from alphaapollo.core.tools.render_process import RenderProcess

            self.renderer = RenderProcess(
                self.model,
                height=self.image_height,
                width=self.image_width,
                timeout=self.render_timeout,
                lock_path=self.render_lock_path,
            )
            if self._abort_event.is_set():
                self.renderer.abort()
                raise RuntimeError("Renderer initialization cancelled with its executor")

    def reconstruct(self):
        """Compile MJCF XML for the active cognitive-map or metric scene."""
        if self.metric_scene is None and self.cognitive_map is None:
            logger.warning("No spatial scene set, cannot reconstruct")
            return

        # Release previous renderer/model to avoid EGL context leaks
        self._shutdown_renderer(self.renderer)
        self.renderer = None

        if self.metric_scene is not None:
            self.mj_map = self._generate_metric_mj_map(self.metric_scene)
            camera = self.metric_scene["camera"]
            self._set_metric_camera_pose(camera)
            self._active_camera_fovy = self._fit_metric_camera_fovy(self.mj_map["objects"], camera)
            objects_xml = "\n".join(self._metric_object_xml(obj) for obj in self.mj_map["objects"])
            floor_z = min(obj["location"][2] - obj["extent_m"][2] / 2.0 for obj in self.mj_map["objects"]) - 0.03
            floor_xml = (
                f'<geom name="floor" type="plane" pos="0 0 {floor_z:.5f}" size="30 30 0.1" material="grid_mat"/>'
            )
        else:
            self.mj_map = self._generate_mj_map(self.cognitive_map)
            self._active_camera_fovy = self.camera_fovy
            objects_xml = "\n".join(self._object_xml(o) for o in self.mj_map["objects"])
            floor_xml = '<geom name="floor" type="plane" size="30 30 0.1" material="grid_mat"/>'
        xml = _SCENE_TEMPLATE.format(
            objects_xml=objects_xml,
            floor_xml=floor_xml,
            offwidth=self.image_width,
            offheight=self.image_height,
        )

        try:
            self.model = mujoco.MjModel.from_xml_string(xml)
        except Exception as e:
            # The full MJCF XML of a large cogmap makes multi-KB log lines.
            # Log a compact summary instead; dump the full XML to a
            # per-executor tempfile (best-effort) for inspection.
            n_obj = len(self.mj_map.get("objects", [])) if self.mj_map else 0
            n_view = len(self.mj_map.get("views", [])) if self.mj_map else 0
            dump_path = None
            try:
                import tempfile

                with tempfile.NamedTemporaryFile(
                    mode="w",
                    prefix=f"mjcf_fail_{self.problem_id}_",
                    suffix=".xml",
                    delete=False,
                ) as tf:
                    tf.write(xml)
                    dump_path = tf.name
            except Exception:
                pass
            logger.error(
                "MJCF compilation failed (problem_id=%s, objects=%d, views=%d): %s%s",
                self.problem_id,
                n_obj,
                n_view,
                e,
                f" (full XML dumped to {dump_path})" if dump_path else "",
            )
            raise

        self.data = mujoco.MjData(self.model)
        self._cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "agent_cam")
        self.model.cam_fovy[self._cam_id] = self._active_camera_fovy
        if self.metric_scene is not None:
            # MuJoCo's near plane is a fraction of the scene extent; pin it to the metric
            # validation/projection plane so an accepted near object is not clipped. The
            # renderer (created later, possibly in its own process) receives this model.
            self.model.vis.map.znear = _METRIC_NEAR_PLANE_M / max(float(self.model.stat.extent), 1e-9)

        self._apply_camera_pose()

        self.is_reconstructed = True
        logger.info("Reconstruction complete: %d objects placed", len(self.mj_map["objects"]))

    def _object_xml(self, obj) -> str:
        """Generate an MJCF <body> block for a single object."""
        name = obj["name"]
        x, y, _ = obj["location"]
        z_center = self.cylinder_height / 2.0
        r = self.cylinder_radius
        half_h = self.cylinder_height / 2.0
        rgba = obj["rgba"]

        lines = [
            f'    <body name="{name}" pos="{x:.4f} {y:.4f} {z_center:.4f}">',
            f'      <geom name="{name}_cyl" type="cylinder" size="{r:.4f} {half_h:.4f}" rgba="{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} 1"/>',
        ]

        facing = obj.get("facing")
        if facing in self._FACING_TO_YAW:
            yaw = math.radians(self._FACING_TO_YAW[facing])
            # Grid +y points DOWN — flip sin(yaw) so the marker lands on the
            # same side the object actually faces in the cogmap.
            mx = math.cos(yaw) * (r * 1.1)
            my = -math.sin(yaw) * (r * 1.1)
            lines.append(
                f'      <geom name="{name}_mark" type="sphere" size="{r * 0.35:.4f}" pos="{mx:.4f} {my:.4f} 0" rgba="1 0.1 0.1 1"/>'
            )
        lines.append("    </body>")
        return "\n".join(lines)

    def _metric_object_xml(self, obj: dict[str, Any]) -> str:
        """Generate one axis-aligned continuous box geometry for a metric scene."""
        x, y, z = obj["location"]
        ex, ey, ez = obj["extent_m"]
        r, g, b = obj["rgba"]
        return (
            f'    <geom name="{obj["geom_name"]}" type="box" '
            f'pos="{x:.5f} {y:.5f} {z:.5f}" '
            f'size="{ex / 2.0:.5f} {ey / 2.0:.5f} {ez / 2.0:.5f}" '
            f'rgba="{r:.3f} {g:.3f} {b:.3f} 1"/>'
        )

    def _set_metric_camera_pose(self, camera: Mapping[str, Any]) -> None:
        """Map the scene camera's world-frame forward vector to executor pose."""
        position = np.asarray(camera["position_m"], dtype=np.float64)
        direction = np.asarray(camera["look_direction"], dtype=np.float64)
        self.cam_pos = position.copy()
        self.cam_pitch = math.degrees(math.asin(max(-1.0, min(1.0, float(direction[2])))))
        self.cam_yaw = math.degrees(math.atan2(-float(direction[1]), float(direction[0]))) % 360.0

    def _fit_metric_camera_fovy(self, objects: list[dict[str, Any]], camera: Mapping[str, Any]) -> float:
        """Expand vertical FOV just enough to include every validated proxy."""
        position = np.asarray(camera["position_m"], dtype=np.float64)
        direction = np.asarray(camera["look_direction"], dtype=np.float64)
        right, up = _metric_camera_basis(direction)
        aspect = self.image_width / self.image_height
        required_tangent = 0.0
        for obj in objects:
            delta = np.asarray(obj["location"], dtype=np.float64) - position
            extent = np.asarray(obj["extent_m"], dtype=np.float64)
            depth = float(np.dot(delta, direction)) - 0.5 * float(np.dot(np.abs(direction), extent))
            horizontal = abs(float(np.dot(delta, right))) + 0.5 * float(np.dot(np.abs(right), extent))
            vertical = abs(float(np.dot(delta, up))) + 0.5 * float(np.dot(np.abs(up), extent))
            required_tangent = max(
                required_tangent,
                horizontal / (depth * aspect),
                vertical / depth,
            )
        required_fovy = math.degrees(2.0 * math.atan(required_tangent * 1.12))
        fitted = max(self.camera_fovy, required_fovy)
        if fitted >= 170.0:
            raise MetricSceneDataError(f"metric scene requires an invalid camera FOV ({fitted:.1f} degrees)")
        return fitted

    # -------------------------------------------------------------------------
    # Camera control
    # -------------------------------------------------------------------------

    def set_camera(self, position, facing):
        """Teleport the camera to a (position, facing) pose.

        Args:
            position: ``[x, y]`` grid coordinates (a 2-element list or tuple
                of int/float). Read directly from the cogmap's
                ``views[i]["position"]`` field — same coordinate convention
                as the rest of the cogmap.
            facing: Numeric yaw in degrees or a cardinal direction string.
                The convention is right=0°, up=90°, left=180°, down=270°,
                counter-clockwise positive on the cogmap's y-down grid.
                Read directly from the cogmap's ``views[i]["facing"]`` field.

        The position is interpreted in cogmap grid units and converted to
        world meters internally via ``self.grid_scale`` (matching how view
        and object locations are stored in ``mj_map``).

        In a metric scene, position is ``[x, y, z]`` (or ``[x, z]``, keeping the
        current camera height) in the photo camera frame of the World State
        (+x right, +y down, +z forward; metres), and facing is a ground-plane
        heading in degrees (0 = right, 90 = forward, 180 = left, 270 = backward)
        or one of those four words.
        """
        if self.metric_scene is not None:
            self._set_metric_camera(position, facing)
            return
        self._ensure_reconstructed()

        if (
            not isinstance(position, list | tuple)
            or len(position) < 2
            or any(isinstance(c, bool) or not isinstance(c, int | float) or not math.isfinite(c) for c in position[:2])
        ):
            raise ValueError(
                "set_camera takes (position, facing). "
                "position must be a [x, y] list of grid coordinates — read "
                "from cogmap['views'][i]['position']. facing must be a finite "
                "numeric yaw or a legacy cardinal label. "
                f"Got: position={position!r}, facing={facing!r}."
            )
        try:
            yaw = coerce_facing_degrees(facing)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "set_camera facing must be a finite numeric yaw or one of "
                f"{sorted(self._FACING_TO_YAW.keys())}. Got {facing!r}."
            ) from exc

        x_world = float(position[0]) * self.grid_scale
        y_world = float(position[1]) * self.grid_scale
        self.cam_pos = np.array([x_world, y_world, self.camera_z], dtype=np.float64)
        self.cam_yaw = yaw
        self.cam_pitch = 0.0
        self._apply_camera_pose()
        logger.info(
            "Camera set to position=[%g, %g] facing=%r: pos=(%.2f, %.2f, %.2f), yaw=%.6f",
            position[0],
            position[1],
            facing,
            x_world,
            y_world,
            self.camera_z,
            self.cam_yaw,
        )

    _METRIC_HEADINGS = {"right": 0.0, "forward": 90.0, "left": 180.0, "backward": 270.0}

    def _photo_frame(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """The World State camera frame inside the metric scene: origin, right, up and
        forward axes (scene coordinates), and the photo camera's executor yaw."""
        camera = self.metric_scene["camera"]
        origin = np.asarray(camera["position_m"], dtype=np.float64)
        forward = np.asarray(camera["look_direction"], dtype=np.float64)
        right, up = _metric_camera_basis(forward)
        photo_yaw = math.degrees(math.atan2(-float(forward[1]), float(forward[0]))) % 360.0
        return origin, right, up, forward, photo_yaw

    def _to_photo_frame(self, scene_point) -> list[float]:
        origin, right, up, forward, _ = self._photo_frame()
        delta = np.asarray(scene_point, dtype=np.float64) - origin
        # + 0.0 turns a negative zero into 0.0 for the model-facing pose.
        return [float(delta @ right) + 0.0, float(-(delta @ up)) + 0.0, float(delta @ forward) + 0.0]

    def _set_metric_camera(self, position, facing) -> None:
        """Teleport and level the camera; position and heading in the World State camera frame."""
        self._ensure_reconstructed()
        if (
            not isinstance(position, list | tuple)
            or len(position) not in (2, 3)
            or any(isinstance(c, bool) or not isinstance(c, int | float) or not math.isfinite(c) for c in position)
        ):
            raise ValueError(
                "set_camera in a metric scene takes position [x, y, z] (or [x, z]) in metres in the "
                f"World State camera frame (+x right, +y down, +z forward). Got position={position!r}."
            )
        label = facing.strip().lower() if isinstance(facing, str) else None
        try:
            heading = self._METRIC_HEADINGS[label] if label in self._METRIC_HEADINGS else coerce_facing_degrees(facing)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "set_camera facing in a metric scene must be a heading in degrees (0 = right, 90 = forward, "
                f"180 = left, 270 = backward) or one of {sorted(self._METRIC_HEADINGS)}. Got {facing!r}."
            ) from exc
        if len(position) == 3:
            x, y, z = (float(c) for c in position)
        else:
            x, z = (float(c) for c in position)
            y = self._to_photo_frame(self.cam_pos)[1]
        origin, right, up, forward, photo_yaw = self._photo_frame()
        self.cam_pos = origin + x * right - y * up + z * forward
        # Executor yaw turns right as it grows in a metric scene; the heading turns left.
        self.cam_yaw = (photo_yaw + 90.0 - heading) % 360.0
        self.cam_pitch = 0.0
        self._apply_camera_pose()
        logger.info("Metric camera set to %s heading %.2f", [x, y, z], heading)

    def _public_pose(self) -> tuple[list[float], float, float]:
        """Pose in the frame the prompt documents: grid units for a cognitive map; the
        World State camera frame and ground-plane heading for a metric scene."""
        if self.metric_scene is not None:
            _, _, _, _, photo_yaw = self._photo_frame()
            return (
                self._to_photo_frame(self.cam_pos),
                (photo_yaw + 90.0 - float(self.cam_yaw)) % 360.0,
                float(self.cam_pitch),
            )
        x, y, z = (float(v) for v in self.cam_pos)
        return [x / self.grid_scale, y / self.grid_scale, z], float(self.cam_yaw), float(self.cam_pitch)

    def rotate_left(self, angle=45):
        """Rotate toward the camera's left in the active scene convention."""
        self._ensure_reconstructed()
        angle = _finite_number(angle, "rotate_left angle")
        # Cogmaps encode world +y as screen-down, while metric scenes use
        # canonical world +y-forward. The shared yaw representation therefore
        # advances in opposite directions for a physical left turn.
        delta = -abs(angle) if self.metric_scene is not None else abs(angle)
        self.cam_yaw = (self.cam_yaw + delta) % 360.0
        self._apply_camera_pose()
        logger.info("Rotated left %d°, yaw=%.1f", abs(angle), self.cam_yaw)

    def rotate_right(self, angle=45):
        self._ensure_reconstructed()
        angle = _finite_number(angle, "rotate_right angle")
        delta = abs(angle) if self.metric_scene is not None else -abs(angle)
        self.cam_yaw = (self.cam_yaw + delta) % 360.0
        self._apply_camera_pose()
        logger.info("Rotated right %d°, yaw=%.1f", abs(angle), self.cam_yaw)

    def turn_left(self):
        self.rotate_left(90)

    def turn_right(self):
        self.rotate_right(90)

    def turn_around(self):
        self._ensure_reconstructed()
        self.cam_yaw = (self.cam_yaw + 180.0) % 360.0
        self._apply_camera_pose()
        logger.info("Turned around 180°, yaw=%.1f", self.cam_yaw)

    def move_forward(self, distance=1):
        """Move along the current facing direction.

        Cogmaps take ``distance`` in grid units; metric scenes take it in
        metres. Both use the executor yaw-to-world projection below.
        """
        self._ensure_reconstructed()
        distance = _finite_number(distance, "move distance")
        meters = distance if self.metric_scene is not None else distance * self.grid_scale
        yaw = math.radians(self.cam_yaw)
        self.cam_pos[0] += math.cos(yaw) * meters
        self.cam_pos[1] -= math.sin(yaw) * meters
        self._apply_camera_pose()
        unit = "m" if self.metric_scene is not None else "grid units"
        logger.info("Moved forward %s %s (%.2f m)", distance, unit, meters)

    def move_backward(self, distance=1):
        self.move_forward(-abs(distance))

    def move_left(self, distance=1):
        """Strafe left (perpendicular to facing direction) without changing yaw."""
        self._ensure_reconstructed()
        distance = _finite_number(distance, "move distance")
        meters = distance if self.metric_scene is not None else distance * self.grid_scale
        yaw = math.radians(self.cam_yaw)
        # Metric yaw follows the conventional +y-forward world, whereas the
        # cogmap yaw compensates for image-style +y-down.
        strafe = yaw - math.pi / 2 if self.metric_scene is not None else yaw + math.pi / 2
        self.cam_pos[0] += math.cos(strafe) * meters
        self.cam_pos[1] -= math.sin(strafe) * meters
        self._apply_camera_pose()
        unit = "m" if self.metric_scene is not None else "grid units"
        logger.info("Moved left %s %s (%.2f m)", distance, unit, meters)

    def move_right(self, distance=1):
        """Strafe right (perpendicular to facing direction) without changing yaw."""
        self.move_left(-abs(distance))

    def _apply_camera_pose(self):
        """Push (cam_pos, yaw, pitch) to the model and refresh mjData."""
        if self.model is None or self.data is None or self._cam_id is None:
            return
        cam_id = self._cam_id
        self.model.cam_pos[cam_id] = self.cam_pos
        self.model.cam_quat[cam_id] = self._camera_quat(self.cam_yaw, self.cam_pitch)
        mujoco.mj_forward(self.model, self.data)

    @staticmethod
    def _camera_quat(yaw_deg, pitch_deg) -> np.ndarray:
        """
        Build a quaternion (w, x, y, z) for a camera at (yaw, pitch).

        MuJoCo camera local axes: X = right, Y = up, Z = backward
        (i.e. the viewing direction is -Z in the camera frame).

        Grid convention: +x right, +y down (see the cogmap spec). The yaw
        dict labels "up" as 90° even though grid-up is -y; we compensate by
        negating sin(yaw) in the Y component so that the actual look
        direction matches the cogmap `facing` label.
        """
        yaw = math.radians(yaw_deg)
        pitch = math.radians(pitch_deg)
        forward = np.array(
            [
                math.cos(pitch) * math.cos(yaw),
                -math.cos(pitch) * math.sin(yaw),
                math.sin(pitch),
            ],
            dtype=np.float64,
        )

        world_up = np.array([0.0, 0.0, 1.0])
        # Standard physics right-handed camera basis:
        #   right   = forward × world_up      (= -Y when forward=+X)
        #   up      = right × forward          (= +Z)
        # This keeps det(R) = +1 so `mju_mat2Quat` yields a valid rotation
        # and the renderer produces a correct image: sky at the top,
        # floor at the bottom, world +Z actually upward.
        #
        # Downside: world +X appears on the LEFT of the rendered image when
        # the camera faces +Y (etc.), which contradicts the cogmap grid's
        # "+x = right" convention that the VLM reads from the cognitive
        # map. That mirror is compensated by flipping the final image (and
        # the depth buffer) horizontally in `capture_image`, plus matching
        # the `u` formula in `_project_point`. The flip MUST happen there,
        # not here, because a left-handed camera basis produces a bogus
        # quaternion (rendering comes out with a stray 90° roll).
        right = np.cross(forward, world_up)
        n = np.linalg.norm(right)
        if n < 1e-9:
            right = np.array([0.0, -1.0, 0.0])  # degenerate (looking straight up/down)
        else:
            right = right / n
        up = np.cross(right, forward)

        # Columns = X_cam, Y_cam, Z_cam expressed in the world frame.
        R = np.column_stack([right, up, -forward])
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, R.flatten())
        return quat

    # -------------------------------------------------------------------------
    # Capture and queries
    # -------------------------------------------------------------------------

    def capture_image(self) -> str:
        """Render, annotate, save to disk, and return the final image path."""
        self._ensure_renderer()
        self._apply_camera_pose()

        self.renderer.update_scene(self.data, camera="agent_cam")
        img_rgb = self.renderer.render()
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        # Depth buffer for occlusion testing in _annotate_image. The
        # renderer must re-run update_scene after flipping its mode.
        self.renderer.enable_depth_rendering()
        try:
            self.renderer.update_scene(self.data, camera="agent_cam")
            depth_map = self.renderer.render()
        finally:
            self.renderer.disable_depth_rendering()

        # Segmentation buffer for pixel-exact visible-object membership and
        # image-space bboxes. This is more reliable than purely geometric
        # projection near the image edges or under partial occlusion.
        self.renderer.enable_segmentation_rendering()
        try:
            self.renderer.update_scene(self.data, camera="agent_cam")
            segmentation_map = self.renderer.render()
        finally:
            self.renderer.disable_segmentation_rendering()

        # Cogmaps use image-style +y-down coordinates, so their existing
        # camera path needs a horizontal mirror. Metric scenes are already in
        # the canonical +x-right, +y-forward world frame and must stay raw.
        if self.metric_scene is None:
            img_bgr = cv2.flip(img_bgr, 1)
            depth_map = np.ascontiguousarray(depth_map[:, ::-1])
            segmentation_map = np.ascontiguousarray(segmentation_map[:, ::-1, :])

        self._capture_counter += 1
        ts = int(time.time())
        # `_instance_tag` disambiguates captures from different executors
        # targeting the same output_dir. The name carries no item id: the model
        # can read this path, and an id may encode the category or the answer.
        save_path = os.path.join(
            self.output_dir,
            f"round{self.current_round}_{ts}_{self._instance_tag}_{self._capture_counter}.png",
        )
        # cv2.imwrite returns False on disk-full / permission / invalid path
        # without raising. That is a technical failure of the capture, never a
        # result the model should reason about.
        if not cv2.imwrite(save_path, img_bgr):
            from alphaapollo.core.tools.failures import ToolInfrastructureError

            raise ToolInfrastructureError(
                f"cv2.imwrite failed for {save_path} (disk full, permission denied, or invalid path)"
            )

        annotated_path, annotation_info = self._annotate_image(save_path, depth_map, segmentation_map)
        annotation_info = dict(annotation_info)
        annotation_info["capture_index"] = self._capture_counter
        # Same frame and conventions as get_current_view().
        annotation_info["rendered_camera"] = self.get_current_view()
        annotation_info["source"] = "rendered_map"
        from alphaapollo.core.environments.spatial_reasoning.worldstate import view_pose_known

        unknown_views = [
            v.get("name") for v in (self.cognitive_map or {}).get("views", []) if not all(view_pose_known(v))
        ]
        if unknown_views:
            annotation_info["map_views_with_unknown_pose"] = unknown_views
        self._last_capture_metadata = annotation_info
        self._last_capture_path = annotated_path
        self._capture_metadata_by_path[annotated_path] = self._last_capture_metadata
        logger.info("Image captured: %s", annotated_path)
        return annotated_path

    def capture_image_and_metadata(self):
        """Alias of :meth:`capture_image`."""
        return self.capture_image()

    def _annotate_image(
        self,
        image_path: str,
        depth_map: Optional[np.ndarray] = None,
        segmentation_map: Optional[np.ndarray] = None,
    ) -> tuple[str, dict[str, Any]]:
        """Draw object bboxes on the image and return capture metadata.

        Single-schema capture metadata: only ``objects_in_view`` — every object whose proxy
        geometry projects into the image rectangle, including objects fully
        occluded by closer proxies. Each entry has ``{name, distance}``; no
        bbox in the tool response. Pixel bboxes are still drawn on the
        rendered image for visible objects.

        Any failure here is a technical failure of the capture: returning an
        unannotated image or an empty object list would look like evidence.
        """
        from alphaapollo.core.tools.failures import ToolInfrastructureError

        info: list[dict[str, Any]] = []
        img = cv2.imread(image_path)
        if img is None:
            raise ToolInfrastructureError(f"cv2.imread could not read the capture {image_path}")
        if self.mj_map is None:
            raise ToolInfrastructureError("capture annotation requires a compiled scene")
        try:
            H, W = img.shape[:2]

            # Draw ground rings FIRST so object bboxes render on top and
            # remain fully readable.
            if self.metric_scene is None:
                self._draw_ground_rings(img, [1.0, 2.0, 3.0, 5.0])

            # Stage 0: build objects_in_view via pure geometric projection.
            # This intentionally ignores occlusion — any object whose proxy
            # maps into the image rectangle counts, even if every pixel is
            # covered by a nearer object.
            for obj in self.mj_map["objects"]:
                bbox = self._project_object_bbox(obj)
                if bbox is None:
                    continue  # entirely behind the near plane
                gx1, gy1, gx2, gy2 = bbox
                if gx2 < 0 or gy2 < 0 or gx1 >= W or gy1 >= H:
                    continue  # projection falls outside the image
                info.append(
                    {
                        "name": obj["original_name"],
                        "distance": self._planar_distance(obj),
                    }
                )

            # Stage 1: collect (bbox, label) pairs to *draw* — only
            # pixel-visible objects so fully occluded ones are not framed.
            items: list[dict[str, Any]] = []
            segmentation_boxes = (
                self._visible_boxes_from_segmentation(segmentation_map) if segmentation_map is not None else {}
            )
            for obj in self.mj_map["objects"]:
                if segmentation_boxes:
                    bbox = segmentation_boxes.get(obj["original_name"])
                    if bbox is None:
                        continue
                    x1, y1, x2, y2 = bbox
                else:
                    bbox = self._project_object_bbox(obj)
                    if bbox is None:
                        continue
                    x1, y1, x2, y2 = bbox
                    if x2 < 0 or y2 < 0 or x1 >= W or y1 >= H:
                        continue
                    x1 = max(0, min(W - 1, x1))
                    x2 = max(0, min(W - 1, x2))
                    y1 = max(0, min(H - 1, y1))
                    y2 = max(0, min(H - 1, y2))
                    if x2 - x1 < 2 or y2 - y1 < 2:
                        continue
                    if self.metric_scene is None and depth_map is not None and self._is_object_occluded(obj, depth_map):
                        continue

                label = obj["original_name"]

                items.append(
                    {
                        "original_name": obj["original_name"],
                        "bbox": (x1, y1, x2, y2),
                        "label": label,
                    }
                )

            info_payload = {
                "objects_in_view": info,
            }

            # Stage 2: draw all bboxes first (so no label-bg overlaps the
            # stroke of an adjacent bbox).
            for it in items:
                x1, y1, x2, y2 = it["bbox"]
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)

            # Stage 3: collision-avoiding label placement.
            # Labels can be wider than a narrow bbox, so adjacent bboxes
            # could have their labels run into each other. Try candidate positions in order
            # (above → below → inside-top); skip any that overlap an
            # already-placed label rect. Fall back to the default "above"
            # slot if none fit (accept overlap — rare corner case).
            scale = 0.55
            font = cv2.FONT_HERSHEY_SIMPLEX
            thickness = 1
            placed_rects: list[tuple[int, int, int, int]] = []
            for it in items:
                (tw, th), _ = cv2.getTextSize(it["label"], font, scale, thickness)
                x1, _, x2, _ = it["bbox"]
                bbox_w = max(1, x2 - x1)
                # Long labels on narrow boxes are hardest to place cleanly.
                it["text_size"] = (tw, th)
                it["layout_priority"] = (max(0, tw - max(1, bbox_w - 4)), tw)
            items.sort(key=lambda i: i["layout_priority"], reverse=True)
            for it in items:
                x1, y1, x2, y2 = it["bbox"]
                label = it["label"]
                tw, th = it["text_size"]
                bbox_w = x2 - x1
                center_x = x1 + (bbox_w - tw) // 2

                def _clamp_label_anchor(
                    raw_x: int, raw_y: int, label_w: int = tw, label_h: int = th
                ) -> tuple[int, int]:
                    max_x = max(2, W - label_w - 5)
                    max_y = max(2, H - label_h - 3)
                    return (
                        max(2, min(max_x, raw_x)),
                        max(2, min(max_y, raw_y)),
                    )

                raw_candidates = [
                    (x1 + 2, y1 - th - 6),  # above-left
                    (x2 - tw - 2, y1 - th - 6),  # above-right
                    (center_x, y1 - th - 6),  # above-center
                    (x1 + 2, y2 + 2),  # below-left
                    (x2 - tw - 2, y2 + 2),  # below-right
                    (center_x, y2 + 2),  # below-center
                    (x1 + 2, y1 + 4),  # inside-top-left
                    (x2 - tw - 2, y1 + 4),  # inside-top-right
                    (center_x, y1 + 4),  # inside-top-center
                ]

                seen_candidates = set()
                chosen = None
                best_score = None
                for rank, (raw_cx, raw_cy) in enumerate(raw_candidates):
                    cx, cy = _clamp_label_anchor(raw_cx, raw_cy)
                    rect = (cx - 2, cy - 2, cx + tw + 4, cy + th + 2)
                    candidate_key = (cx, cy, rect)
                    if candidate_key in seen_candidates:
                        continue
                    seen_candidates.add(candidate_key)

                    overlap_area = sum(_rect_intersection_area(rect, placed_rect) for placed_rect in placed_rects)
                    clamped = int((cx != raw_cx) or (cy != raw_cy))
                    inside_bbox = int(cy + th >= y1 and cy <= y2)
                    score = (overlap_area, clamped, inside_bbox, rank)

                    if overlap_area == 0:
                        chosen = (cx, cy, rect)
                        break
                    if best_score is None or score < best_score:
                        best_score = score
                        chosen = (cx, cy, rect)

                if chosen is None:
                    cx, cy = _clamp_label_anchor(x1 + 2, y1 - th - 6)
                    rect = (cx - 2, cy - 2, cx + tw + 4, cy + th + 2)
                    chosen = (cx, cy, rect)

                cx, cy, rect = chosen
                placed_rects.append(rect)
                cv2.rectangle(img, (rect[0], rect[1]), (rect[2], rect[3]), (255, 0, 0), -1)
                cv2.putText(img, label, (cx, cy + th), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
        except Exception as exc:
            raise ToolInfrastructureError(f"capture annotation failed: {type(exc).__name__}: {exc}") from exc
        if not cv2.imwrite(image_path, img):
            raise ToolInfrastructureError(f"cv2.imwrite failed to save the annotated capture {image_path}")
        return image_path, info_payload

    def _visible_boxes_from_segmentation(self, segmentation_map: np.ndarray) -> dict[str, tuple[int, int, int, int]]:
        """Visible-object bboxes from the segmentation render.

        The segmentation buffer stores ``(objid, objtype)`` per pixel — see
        ``mujoco.rendering.classic.renderer``: channel 0 is the object's
        native id for its type, channel 1 is the ``mjtObj`` object type.
        MuJoCo's id spaces are per-type (body, geom, site each start at 0),
        so interpreting ``channel 0`` as a geom id without checking the type
        mislabels pixels — e.g. a body-id=1 pixel gets treated as geom-id=1
        and its area merges into whatever cylinder happens to have geom_id=1,
        swapping labels between cylinders. Pixels are therefore masked to
        ``objtype == mjOBJ_GEOM`` before the unique / bbox computation, so only
        true geom ids are considered.
        """
        if self.model is None or self.mj_map is None:
            return {}

        geom_to_original = {
            obj.get("geom_name", f"{obj['name']}_cyl"): obj["original_name"] for obj in self.mj_map["objects"]
        }
        boxes: dict[str, tuple[int, int, int, int]] = {}
        objid_map = segmentation_map[..., 0]
        objtype_map = segmentation_map[..., 1]
        geom_mask = objtype_map == int(mujoco.mjtObj.mjOBJ_GEOM)
        if not np.any(geom_mask):
            return boxes
        for geom_id in np.unique(objid_map[geom_mask]):
            geom_id = int(geom_id)
            if geom_id < 0:
                continue
            geom_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
            if not geom_name or geom_name == "floor":
                continue
            original_name = geom_to_original.get(geom_name)
            if original_name is None:
                continue
            obj_mask = (geom_mask & (objid_map == geom_id)).astype(np.uint8)
            if obj_mask.sum() == 0:
                continue
            # Anti-aliased edges occasionally tag a handful of pixels at a
            # distant geom's silhouette with the wrong objid. Taking xs.min() /
            # xs.max() directly lets those 0.1% stragglers drag the bbox
            # across half the frame and cause labels to land on the wrong
            # cylinder. Reduce the mask to its largest connected component
            # before measuring.
            num, labels_img = cv2.connectedComponents(obj_mask, connectivity=8)
            if num <= 1:
                continue
            sizes = np.bincount(labels_img.ravel())
            sizes[0] = 0  # ignore background
            largest = int(sizes.argmax())
            ys, xs = np.where(labels_img == largest)
            if xs.size == 0:
                continue
            boxes[original_name] = (
                int(xs.min()),
                int(ys.min()),
                int(xs.max()),
                int(ys.max()),
            )
        return boxes

    def _distance_in_scene_units(self, obj: dict[str, Any]) -> float:
        """XY distance in grid units for cognitive maps, metres for metric scenes."""
        ox, oy, _ = obj["location"]
        cx = float(self.cam_pos[0])
        cy = float(self.cam_pos[1])
        distance_m = math.sqrt((ox - cx) ** 2 + (oy - cy) ** 2)
        return distance_m if self.metric_scene is not None else distance_m / self.grid_scale

    def _planar_distance(self, obj: dict[str, Any]) -> float:
        """XY-plane distance from camera to object centre, in scene/grid units."""
        return round(self._distance_in_scene_units(obj), 1)

    def _draw_ground_rings(self, img: np.ndarray, radii: list[float]) -> None:
        """Draw concentric distance rings on the ground plane (z=0) around
        the current camera position. Each ring samples 60 points on its
        circumference, projects them to screen, and draws a polyline.

        Radii are cognitive-map grid units, the unit of every distance the
        tool reports. Fainter for larger radii so the innermost ring stands
        out. The radius label is placed at the ring's rightmost visible point.
        """
        H, W = img.shape[:2]
        cx = float(self.cam_pos[0])
        cy = float(self.cam_pos[1])
        for ring_grid in radii:
            ring_m = ring_grid * self.grid_scale
            pts: list[tuple[int, int]] = []
            for theta_deg in range(0, 360, 6):  # 60 segments
                theta = math.radians(theta_deg)
                wx = cx + ring_m * math.cos(theta)
                wy = cy + ring_m * math.sin(theta)
                pt_world = np.array([wx, wy, 0.0], dtype=np.float64)
                if self._world_depth(pt_world) <= 0.01:
                    continue
                proj = self._project_point(pt_world)
                if proj is None:
                    continue
                u, v = proj
                # Keep points not too far off-canvas — cv2.polylines handles
                # partial clipping, but extreme values waste memory.
                if -1000 < u < W + 1000 and -1000 < v < H + 1000:
                    pts.append((u, v))
            if len(pts) < 3:
                continue
            poly = np.array(pts, dtype=np.int32)
            # Colour fade: nearer rings more vivid.
            fade = max(0.35, 1.0 - ring_grid * 0.15)
            color = (int(200 * fade), int(255 * fade), int(120 * fade))  # BGR
            cv2.polylines(img, [poly], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
            # Ring-radius label at the rightmost in-frame point, kept inside the image.
            in_frame = [p for p in pts if 0 <= p[0] < W and 0 <= p[1] < H]
            if not in_frame:
                continue
            ring_label = f"{ring_grid:g} grid"
            (text_w, text_h), _ = cv2.getTextSize(ring_label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            x, y = max(in_frame, key=lambda p: p[0])
            anchor = (min(x + 4, W - text_w - 4), min(max(y + 4, text_h + 4), H - 4))
            cv2.putText(img, ring_label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    def _is_object_occluded(
        self,
        obj: dict[str, Any],
        depth_map: np.ndarray,
        tolerance: float = 0.15,
    ) -> bool:
        """Return True if no visible surface sample of this cylinder reaches
        the rendered depth buffer.

        Sampling only the cylinder's near face would miss objects that are
        partially visible in the capture but whose near face is hidden behind
        another object. Annotation needs the opposite rule: if *any* part of
        the object is visible in the image, it is labeled. So we probe a small
        set of samples around the
        side silhouette plus the top disc. If any in-frame sample agrees with
        the rendered depth buffer within ``tolerance``, the object counts as
        visible.
        """
        if self._cam_id is None or self.data is None:
            return False  # no camera state → don't filter

        cx, cy, _ = obj["location"]
        r = self.cylinder_radius
        h = self.cylinder_height

        cam_xpos = self.data.cam_xpos[self._cam_id]
        cam_xmat = self.data.cam_xmat[self._cam_id].reshape(3, 3)

        cam_xy = np.array([cam_xpos[0], cam_xpos[1]], dtype=np.float64)
        obj_xy = np.array([cx, cy], dtype=np.float64)
        to_cam = cam_xy - obj_xy
        d_xy = float(np.linalg.norm(to_cam))
        # When the camera is inside the cylinder
        # (d_xy < cylinder_radius), `near_xy = obj_xy + (to_cam / d_xy) * r`
        # lands at or behind the camera in the XY plane. `_project_point`
        # then returns None for every height sample (depth <= 0.01), so the
        # function falls through to `return True` and reports the object as
        # occluded — contradicting what the image actually shows (the model
        # sees a huge cylinder filling the frame). Treat "camera inside
        # cylinder" as not-occluded so the object is still framed and labeled,
        # as the rendered image shows it.
        if d_xy < r:
            return False

        # Sample the cylinder side from multiple viewing angles so partially
        # visible objects are kept even when only a side sliver survives.
        base_angle = math.atan2(to_cam[1], to_cam[0])
        side_angles = [
            base_angle,
            base_angle + math.radians(25),
            base_angle - math.radians(25),
            base_angle + math.radians(55),
            base_angle - math.radians(55),
            base_angle + math.pi / 2.0,
            base_angle - math.pi / 2.0,
        ]

        H, W = depth_map.shape[:2]
        any_in_frame = False

        def _sample_visible(world_pt: np.ndarray) -> bool:
            nonlocal any_in_frame
            proj = self._project_point(world_pt)
            if proj is None:
                return False
            u, v = proj
            if not (0 <= u < W and 0 <= v < H):
                return False
            any_in_frame = True
            cam_local = cam_xmat.T @ (world_pt - cam_xpos)
            expected_depth = float(-cam_local[2])
            if expected_depth <= 0.01:
                return False
            rendered_depth = float(depth_map[v, u])
            return rendered_depth + tolerance >= expected_depth

        for angle in side_angles:
            rim_x = cx + r * math.cos(angle)
            rim_y = cy + r * math.sin(angle)
            for hh_frac in (0.15, 0.5, 0.85):
                world_pt = np.array([rim_x, rim_y, hh_frac * h], dtype=np.float64)
                if _sample_visible(world_pt):
                    return False

        # The top disc is often visible even if the side nearest to the camera
        # is hidden. Sample the center and four cardinal rim points.
        top_samples = [
            np.array([cx, cy, h], dtype=np.float64),
            np.array([cx + r, cy, h], dtype=np.float64),
            np.array([cx - r, cy, h], dtype=np.float64),
            np.array([cx, cy + r, h], dtype=np.float64),
            np.array([cx, cy - r, h], dtype=np.float64),
        ]
        for world_pt in top_samples:
            if _sample_visible(world_pt):
                return False

        # Partial visibility: if no near-face sample landed inside the image
        # (object too close + off-center, or partially behind the camera), we
        # have no depth-buffer evidence — do NOT claim occlusion. Let the
        # bbox step decide whether any visible portion remains in frame so
        # partially captured cylinders still get annotated.
        if not any_in_frame:
            return False
        return True  # all sampled surface points were hidden behind something closer

    # Number of angular samples per disc for cylinder silhouette projection.
    # The inscribed-polygon error at N=16 is 1 - cos(π/N) ≈ 1.9% of the
    # cylinder radius, i.e. ≪ 1 px for the radii we use (~0.3 m) at
    # 800×600. Higher N gives diminishing returns.
    _SILHOUETTE_SAMPLES: int = 16

    def _project_object_bbox(self, obj: dict[str, Any]) -> Optional[tuple[int, int, int, int]]:
        """Project the active proxy type while preserving cylinder behavior."""
        if obj.get("geometry") == "box":
            return self._project_box_bbox(obj)
        return self._project_cylinder_bbox(obj)

    def _project_box_bbox(self, obj: dict[str, Any]) -> Optional[tuple[int, int, int, int]]:
        """Project an axis-aligned metric box after validation keeps it in front."""
        center = np.asarray(obj["location"], dtype=np.float64)
        half_extent = np.asarray(obj["extent_m"], dtype=np.float64) / 2.0
        projected: list[tuple[int, int]] = []
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    point = center + half_extent * np.array([sx, sy, sz])
                    pixel = self._project_point(point)
                    if pixel is not None:
                        projected.append(pixel)
        if not projected:
            return None
        xs, ys = zip(*projected)
        return min(xs), min(ys), max(xs), max(ys)

    def _project_cylinder_bbox(self, obj) -> Optional[tuple[int, int, int, int]]:
        """Project the cylinder silhouette to screen space.

        Samples ``_SILHOUETTE_SAMPLES`` angles around the top and bottom
        disc circumferences (the actual cylinder surface, not the
        bounding-box corners) and computes a screen-space bbox from the
        projected points. This gives a tight bbox that hugs the rendered
        cylinder, rather than the ~27%-larger bbox from projecting the
        axis-aligned bounding box of the cylinder.

        Edges connecting adjacent samples (disc circumferences + vertical
        pairs) that straddle the camera plane are linearly clipped at the
        near plane so partially-behind-camera cylinders still contribute
        their visible screen extent, not just the front-most samples.
        """
        cx, cy, _ = obj["location"]
        r = self.cylinder_radius
        h = self.cylinder_height
        N = self._SILHOUETTE_SAMPLES

        angles = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)
        # Vertex layout: indices [0, N) are top-disc samples; [N, 2N) are
        # bottom-disc samples with matching angular index (vertex N+i is
        # directly below vertex i on the cylinder).
        pts: list[np.ndarray] = []
        for i in range(N):
            pts.append(np.array([cx + r * cos_a[i], cy + r * sin_a[i], h], dtype=np.float64))
        for i in range(N):
            pts.append(np.array([cx + r * cos_a[i], cy + r * sin_a[i], 0.0], dtype=np.float64))

        # 3N silhouette edges: top-disc ring, bottom-disc ring, and the
        # vertical edges pairing matching angles. Straight verticals on
        # the real cylinder surface — no diagonal bridging, so no spurious
        # extrapolation into empty space.
        edges: list[tuple[int, int]] = []
        for i in range(N):
            j = (i + 1) % N
            edges.append((i, j))  # top disc ring
            edges.append((N + i, N + j))  # bottom disc ring
            edges.append((i, N + i))  # vertical

        NEAR = 0.01
        depths = [self._world_depth(p) for p in pts]

        us: list[int] = []
        vs: list[int] = []

        def _add(pt):
            p = self._project_point(pt)
            if p is not None:
                us.append(p[0])
                vs.append(p[1])

        for i, j in edges:
            d_i, d_j = depths[i], depths[j]
            in_i = d_i > NEAR
            in_j = d_j > NEAR
            if not in_i and not in_j:
                continue
            if in_i and in_j:
                _add(pts[i])
                _add(pts[j])
                continue
            # One endpoint in front, one behind — clip at the near plane.
            if in_i:
                front, back, df, db = pts[i], pts[j], d_i, d_j
            else:
                front, back, df, db = pts[j], pts[i], d_j, d_i
            # depth(t) = df + t*(db - df); solve depth(t) == NEAR → t ∈ (0,1].
            t = (NEAR - df) / (db - df)
            t = float(np.clip(t, 0.0, 1.0))
            clipped = front + t * (back - front)
            _add(front)
            _add(clipped)

        if not us:
            return None
        return (min(us), min(vs), max(us), max(vs))

    def _project_point(self, world_pt) -> Optional[tuple[int, int]]:
        """World coordinates → pixel coordinates, or None if behind the camera."""
        cam_id = self._cam_id
        cam_xpos = self.data.cam_xpos[cam_id]
        cam_xmat = self.data.cam_xmat[cam_id].reshape(3, 3)
        delta = np.asarray(world_pt, dtype=np.float64) - cam_xpos

        # cam_xmat columns are the camera basis in world coords, so the
        # world-to-camera rotation is its transpose.
        cam_local = cam_xmat.T @ delta
        x_c, y_c, z_c = cam_local

        # Camera forward is -Z in its local frame.
        depth = -z_c
        if depth <= 0.01:
            return None

        fovy = float(self.model.cam_fovy[cam_id])
        f = (self.image_height / 2.0) / math.tan(math.radians(fovy) / 2.0)
        # Cogmap captures are mirrored to reconcile their image-style grid;
        # continuous metric captures already use +x-right and stay raw.
        horizontal_sign = 1.0 if self.metric_scene is not None else -1.0
        u = self.image_width / 2.0 + horizontal_sign * f * x_c / depth
        v = self.image_height / 2.0 - f * y_c / depth
        return (int(round(u)), int(round(v)))

    def _world_depth(self, world_pt) -> float:
        """Camera-space depth (−z_c) of a world point.

        Positive → in front of the camera; ≤ 0 → on or behind the camera
        plane. Extracted from ``_project_point`` so ``_project_cylinder_bbox``
        can do near-plane edge clipping without re-projecting.
        """
        cam_id = self._cam_id
        cam_xpos = self.data.cam_xpos[cam_id]
        cam_xmat = self.data.cam_xmat[cam_id].reshape(3, 3)
        delta = np.asarray(world_pt, dtype=np.float64) - cam_xpos
        cam_local = cam_xmat.T @ delta
        return float(-cam_local[2])

    def get_distances(self) -> dict[str, float]:
        """Planar distance from the camera to every object."""
        self._ensure_reconstructed()
        result: dict[str, float] = {}
        if self.mj_map is None:
            return result
        for obj in self.mj_map["objects"]:
            result[obj["original_name"]] = round(self._distance_in_scene_units(obj), 3)
        return result

    def get_current_view(self) -> dict[str, list[float]]:
        """Return the current camera pose as a dict.

        Contract:
            {
                "location": [x, y, z]                   # world coords, meters
                "rotation": [pitch, yaw, roll]          # all degrees
            }

        ``roll`` is always ``0.0`` because the agent camera has no roll
        axis; the MuJoCo executor exposes only yaw (horizontal heading)
        and pitch (vertical tilt).

        ``location`` and yaw use the convention the prompt documents for the
        active scene: cognitive-map grid ``[x, y]`` plus camera height, with
        the set_camera facing convention; or, for a metric scene, the World
        State camera frame (metres) and its ground-plane heading.
        """
        location, yaw, pitch = self._public_pose()
        return {
            "location": [round(v, 4) for v in location],
            "rotation": [
                round(pitch, 2),  # index 0: pitch
                round(yaw, 2),  # index 1: yaw
                0.0,  # index 2: roll (MuJoCo camera has no roll)
            ],
        }

    def describe_camera_motion(self, start_view_name, target_view_name) -> str:
        """Describe the relative motion from one named view to another.

        Returns a short natural-language phrase like ``"Forward"`` or
        ``"Diagonally forward and left"``. Used in prompts so the VLM can
        reason about how a target viewpoint relates to a starting one.

        The math below treats the grid as having ``+x right`` and ``+y DOWN``
        (2D image-style), which is the convention stored in the cognitive map.
        """
        self._ensure_reconstructed()
        if self.metric_scene is not None:
            raise ValueError(
                "describe_camera_motion compares two cognitive-map views; "
                "a metric scene has only the original photo view"
            )
        start_view = self.find_view(start_view_name)
        target_view = self.find_view(target_view_name)
        if start_view is None or target_view is None:
            return "Error: could not find one or both views"

        from alphaapollo.core.environments.spatial_reasoning.worldstate import view_pose_known

        start_known, target_known = view_pose_known(start_view), view_pose_known(target_view)
        if not all(start_known[:2]) or not all(target_known[:2]):
            return "Camera motion is unknown: one or both view positions are unmeasured."

        x1, y1, _ = start_view["location"]
        x2, y2, _ = target_view["location"]
        dx = x2 - x1
        dy = y2 - y1

        if not start_known[2]:
            if math.hypot(dx, dy) <= 0.05 * self.grid_scale:
                return "Camera position remains unchanged"
            return "Camera position changed; relative direction is unknown because the starting heading is unmeasured."

        # Strict lookup — no silent "up" fallback (same rationale as
        # set_camera; defense-in-depth against mutation after validator).
        if "facing" not in start_view or start_view["facing"] is None:
            raise CogmapDataError(f"View {start_view_name!r} missing 'facing' field.")
        start_facing = start_view["facing"]
        try:
            yaw = math.radians(coerce_facing_degrees(start_facing))
        except (TypeError, ValueError) as exc:
            raise CogmapDataError(f"View {start_view_name!r} has invalid facing={start_facing!r}.") from exc

        # Grid axes: +x right, +y DOWN. Start view heading in grid coords is
        #   forward = ( cos yaw, -sin yaw)
        # The agent's "right" is forward rotated 90° clockwise when viewed
        # from above — which, because the y axis is flipped relative to a
        # standard math plane, is the CCW rotation in math space:
        #   right   = (-(-sin yaw), cos yaw) = ( sin yaw,  cos yaw)
        forward_comp = dx * math.cos(yaw) - dy * math.sin(yaw)
        right_comp = dx * math.sin(yaw) + dy * math.cos(yaw)

        threshold = 0.05 * self.grid_scale
        move_f = "forward" if forward_comp > threshold else ("backward" if forward_comp < -threshold else "")
        move_r = "right" if right_comp > threshold else ("left" if right_comp < -threshold else "")

        if move_f and move_r:
            return f"Diagonally {move_f} and {move_r}"
        if move_f:
            return move_f.capitalize()
        if move_r:
            return move_r.capitalize()
        return "Camera position remains unchanged"

    # -------------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------------

    def _generate_mj_map(self, cog_map) -> dict[str, Any]:
        """
        Convert a cogmap into the executor's internal scene dict.

        Cogmaps can contain objects with duplicate names (e.g. two identical
        pillars). MJCF rejects duplicate body/geom names, so we dedupe by
        suffixing collisions with " #2", " #3", ... in both the MJCF
        identifier and the user-visible name. The sluggified MJCF name is
        also deduped independently in case two distinct display names
        sanitize to the same identifier.

        Dedup counters are per-kind, not global: a cogmap with an object
        named "ball" AND a view named "ball" keeps both names, as the prompt
        contract ("names match the cognitive map exactly") and
        `get_distances()` require. MJCF identifiers
        (the slug-space) DO still need global uniqueness, so `used_slug`
        stays shared.
        """
        # Every literal name of a kind is reserved, so the first item with a name keeps it
        # and a generated " #n" never takes another item's own name ("pillar", "pillar",
        # "pillar #2" -> "pillar", "pillar #3", "pillar #2").
        reserved = {
            kind: {str(item["name"]) for item in cog_map.get(key, [])}
            for kind, key in (("object", "objects"), ("view", "views"))
        }
        emitted_display: dict[str, set[str]] = {"object": set(), "view": set()}
        emitted_slug: set[str] = set()

        def _display(raw: str, kind: str) -> str:
            name, n = raw, 1
            while name in emitted_display[kind] or (n > 1 and name in reserved[kind]):
                n += 1
                name = f"{raw} #{n}"
            emitted_display[kind].add(name)
            return name

        def _slug(display: str) -> str:
            base = self._sanitize(display.lower())
            slug, n = base, 1
            while slug in emitted_slug:
                n += 1
                slug = f"{base}_{n}"
            emitted_slug.add(slug)
            return slug

        def make(item, kind):
            display = _display(str(item["name"]), kind)
            slug = _slug(display)
            return {
                "original_name": display,
                "name": slug,
                "kind": kind,
                **(
                    {key: item.get(key, True) for key in ("x_known", "y_known", "facing_known")}
                    if kind == "view"
                    else {}
                ),
                "location": self._grid_to_world(item["position"]),
                "facing": item.get("facing"),
                "rgba": self._color_for(display),
            }

        return {
            "objects": [make(o, "object") for o in cog_map.get("objects", [])],
            "views": [make(v, "view") for v in cog_map.get("views", [])],
        }

    def _generate_metric_mj_map(self, metric_scene: Mapping[str, Any]) -> dict[str, Any]:
        """Convert validated continuous boxes into the executor's internal map."""
        emitted: set[str] = set()

        def make(raw_object: Mapping[str, Any]) -> dict[str, Any]:
            display = str(raw_object["name"])
            base_slug = self._sanitize(display.lower())
            # Allocate against every emitted identifier: a "_n" suffix can equal another
            # object's own sanitized name ("box one", "box_one", "box_one_2").
            slug, n = base_slug, 1
            while slug in emitted:
                n += 1
                slug = f"{base_slug}_{n}"
            emitted.add(slug)
            return {
                "original_name": display,
                "name": slug,
                "geom_name": f"{slug}_box",
                "kind": "object",
                "geometry": "box",
                "location": list(raw_object["center_m"]),
                "extent_m": list(raw_object["extent_m"]),
                "rgba": self._color_for(display),
            }

        return {
            "scene_kind": "metric",
            "objects": [make(obj) for obj in metric_scene["objects"]],
            "views": [],
        }

    def _grid_to_world(self, grid_pos) -> list[float]:
        x, y = grid_pos
        return [float(x) * self.grid_scale, float(y) * self.grid_scale, 0.0]

    @staticmethod
    def _sanitize(text: str) -> str:
        """Produce an MJCF-safe identifier."""
        s = "".join(c if (c.isalnum() or c in "_-") else "_" for c in text)
        if not s:
            return "obj"
        if not (s[0].isalpha() or s[0] == "_"):
            s = "o_" + s
        return s

    @staticmethod
    def _color_for(name: str) -> tuple[float, float, float]:
        """Deterministic, visually distinct RGB color from a name."""
        h = int(hashlib.md5(name.encode("utf-8")).hexdigest(), 16)
        hue = (h % 360) / 360.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.55, 0.85)
        return (r, g, b)

    def find_view(self, query_name) -> Optional[dict[str, Any]]:
        """Match a query string to a view by exact or fuzzy match.

        Only views are candidates, so an object named "chair" cannot be
        silently treated as a camera viewpoint.

        Args:
            query_name: User-visible name or MJCF-safe slug to resolve.
        """
        if not self.mj_map:
            logger.warning("No mj_map available for entity search")
            return None

        name_to_data: dict[str, dict[str, Any]] = {}
        items = [
            item for item in self.mj_map.get("objects", []) + self.mj_map.get("views", []) if item.get("kind") == "view"
        ]
        for item in items:
            name_to_data[item["name"]] = item
            name_to_data[item["original_name"]] = item
            name_to_data[item["original_name"].lower()] = item

        q = str(query_name)
        qs = self._sanitize(q.lower())
        if q in name_to_data:
            return name_to_data[q]
        if qs in name_to_data:
            return name_to_data[qs]

        # A number in a name identifies the entity ("View 3" is not "View 4",
        # even though the strings are 83% similar), so fuzzy matching may only
        # correct the spelling around the same numbers.
        query_numbers = re.findall(r"\d+", q)
        candidates = [key for key in name_to_data if re.findall(r"\d+", key) == query_numbers]
        # A 0.7 cutoff limits fuzzy matching to obvious typos (a looser one
        # resolves unrelated names, e.g. "couch" → "sofa"). A fuzzy match is
        # logged so the caller can notice if the resolved entity was not what
        # they asked for.
        matches = difflib.get_close_matches(q, candidates, n=1, cutoff=0.7) or difflib.get_close_matches(
            qs, candidates, n=1, cutoff=0.7
        )
        if matches:
            matched = matches[0]
            if matched != q and matched != qs:
                logger.warning(
                    "Fuzzy match: query=%r resolved to %r",
                    query_name,
                    matched,
                )
            return name_to_data[matched]

        # Ordinal alias: viewpoints go by many spellings ("View 2" / "Image 2" /
        # "camera 2"); among views a trailing index is unambiguous, so
        # resolve by the number when exactly one view carries it.
        digits = re.findall(r"\d+", q)
        if len(digits) == 1:
            hits = [item for item in items if re.findall(r"\d+", str(item.get("original_name", ""))) == digits]
            if len(hits) == 1:
                logger.warning(
                    "Ordinal view match: query=%r resolved to %r",
                    query_name,
                    hits[0]["original_name"],
                )
                return hits[0]

        logger.warning("No %s entity matched for: %s", "view", query_name)
        return None


# =============================================================================
# Read-only proxy — prevents model-generated code from mutating the executor
# =============================================================================


# The simulation API exposed to model code as ``mujoco_sim``.
ENGINE_METHODS = frozenset(
    {
        "set_camera",
        "rotate_left",
        "rotate_right",
        "turn_left",
        "turn_right",
        "turn_around",
        "move_forward",
        "move_backward",
        "move_left",
        "move_right",
        "capture_image",
        "capture_image_and_metadata",
        "get_distances",
        "get_current_view",
        "describe_camera_motion",
    }
)


class _ExecutorProxy:
    """The ``mujoco_sim`` object that model code sees.

    Attribute reads are limited to ``ENGINE_METHODS`` and names starting with an underscore
    are refused; assignment and deletion are blocked, so code such as
    ``mujoco_sim.move_forward = lambda d: ...`` cannot change the executor.
    """

    __slots__ = ("_target",)

    def __init__(self, target: MuJoCoSpatialExecutor):
        object.__setattr__(self, "_target", target)

    def __getattribute__(self, name):
        if name.startswith("_") or (name.startswith("__") and name.endswith("__")):
            raise AttributeError(f"Access to mujoco_sim.{name} is not allowed.")
        target = object.__getattribute__(self, "_target")
        if name not in ENGINE_METHODS:
            raise AttributeError(f"mujoco_sim.{name} is not part of the exposed simulation API.")
        # Cooperative abort check: if this executor was abandoned after a
        # prior exec_timeout, reject further tool calls made by the stray
        # daemon thread so it exits instead of writing captures.
        if getattr(target, "_abort_event", None) is not None and target._abort_event.is_set():
            raise TimeoutError(
                f"mujoco_sim.{name}: this executor was abandoned after a prior exec_timeout; the surrounding tool call already returned an error — stop executing."
            )
        return _SafeCallable(name, getattr(target, name), target._api_lock)

    def __setattr__(self, name, value):
        raise AttributeError(
            f"Cannot set attribute '{name}' on the simulation object. Use the provided API methods instead."
        )

    def __delattr__(self, name):
        raise AttributeError(f"Cannot delete attribute '{name}' on the simulation object.")

    def __repr__(self):
        return f"<MuJoCoSimProxy wrapping {object.__getattribute__(self, '_target')!r}>"


class _SafeCallable:
    """Callable wrapper that does not expose the bound method internals."""

    __slots__ = ("_name", "_func", "_lock")

    def __init__(self, name, func, lock):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_func", func)
        object.__setattr__(self, "_lock", lock)

    def __call__(self, *args, **kwargs):
        with object.__getattribute__(self, "_lock"):
            return object.__getattribute__(self, "_func")(*args, **kwargs)

    def __getattribute__(self, name):
        raise AttributeError("Simulation API call internals are not exposed.")

    def __repr__(self):
        return f"<mujoco_sim API method {object.__getattribute__(self, '_name')}>"


# =============================================================================
# Thread-local stdout dispatcher
# =============================================================================
#
# Assigning `sys.stdout` per execution would be process-global, so two
# concurrent executions would overwrite each other's capture target. One
# proxy is installed into sys.stdout once; each exec thread sets its own
# thread-local target, and every other thread keeps writing to the original
# stdout.


class _ThreadLocalStdoutProxy:
    """sys.stdout replacement that dispatches writes per thread."""

    def __init__(self, fallback):
        self._local = threading.local()
        self._fallback = fallback

    def set_target(self, target):
        self._local.target = target

    def clear_target(self):
        self._local.target = None

    def _current(self):
        return getattr(self._local, "target", None) or self._fallback

    def write(self, data):
        return self._current().write(data)

    def flush(self):
        return self._current().flush()

    def __getattr__(self, name):
        # Passthrough for .isatty(), .fileno(), .encoding, etc.
        return getattr(self._fallback, name)


_stdout_proxy_lock = threading.Lock()
_stdout_proxy: Optional[_ThreadLocalStdoutProxy] = None


def _install_stdout_proxy() -> _ThreadLocalStdoutProxy:
    """Lazily install one module-wide thread-local stdout dispatcher."""
    global _stdout_proxy
    with _stdout_proxy_lock:
        if _stdout_proxy is None:
            _stdout_proxy = _ThreadLocalStdoutProxy(sys.stdout)
            sys.stdout = _stdout_proxy
    return _stdout_proxy


def _discard_capture_feedback(executor: Any) -> None:
    """Forget pending feedback without deleting captures or changing scene state.

    A failed call may already have rendered images. Those images must never be
    attributed to a later text-only call. Unselected captures also expire at
    the end of the call that produced them.
    """
    executor._last_capture_metadata = None
    executor._last_capture_path = None
    metadata = getattr(executor, "_capture_metadata_by_path", None)
    if isinstance(metadata, dict):
        metadata.clear()


def _exec_in_shared_namespace(code: str, exec_globals: dict, exec_locals: dict, abort_event=None) -> None:
    """Execute ordinary Python scope semantics without returning injected internals."""
    reserved = frozenset(exec_globals)
    namespace = {**exec_globals, **exec_locals}
    previous_trace = sys.gettrace()
    compiled = compile(code, "<mujoco_code>", "exec")

    def check_abort(frame, event, arg):
        if frame.f_code.co_filename == "<mujoco_code>":
            frame.f_trace_opcodes = True
            if abort_event is not None and abort_event.is_set():
                raise RuntimeError("MuJoCo code execution cancelled")
            return check_abort
        return None

    try:
        if abort_event is not None:
            sys.settrace(check_abort)
        exec(compiled, namespace, namespace)
    finally:
        if abort_event is not None:
            sys.settrace(previous_trace)
    exec_locals.clear()
    exec_locals.update((key, value) for key, value in namespace.items() if key not in reserved)


def _capture_delivery_info(metadata: dict | None, paths: list[str], selected: str, explicit: bool) -> dict:
    """Identify the one image delivered from this call, including omitted captures."""
    info = dict(metadata or {})
    info["delivery"] = {
        "selected_capture_in_call": paths.index(selected) + 1,
        "captures_in_call": len(paths),
        "selection": "image_path" if explicit else "last_capture",
        "omitted_captures": len(paths) - 1,
    }
    return info
