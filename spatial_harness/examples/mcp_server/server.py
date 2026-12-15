"""Lightweight MCP Server exposing Spatial Harness's stateful MuJoCo physics engine.

Gives any MCP-compatible agent (Claude Desktop, Claude Code, Cursor, Codex, etc.)
deterministic 3D spatial execution tools: compile a scene into MuJoCo, move/rotate
a persistent camera, query exact metric distances, and capture labeled 3D renders.
"""

from __future__ import annotations

import atexit, json, os, sys, tempfile, types
from pathlib import Path
from typing import Any

# Auto-select offscreen OpenGL backend before importing MuJoCo.
os.environ.setdefault(
    "MUJOCO_GL",
    "glfw" if sys.platform == "darwin" else ("egl" if os.path.exists("/dev/nvidia0") or os.path.exists("/dev/dri/renderD128") else "osmesa"),
)

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Lightweight package stubs so MuJoCoSpatialExecutor imports without ray/torch/omegaconf.
for _pkg in ("alphaapollo", "alphaapollo.core", "alphaapollo.core.tools", "alphaapollo.core.environments", "alphaapollo.core.environments.spatial_reasoning"):
    if _pkg not in sys.modules:
        _m = types.ModuleType(_pkg)
        _m.__path__ = [str(REPO_ROOT / Path(*_pkg.split(".")))]
        sys.modules[_pkg] = _m

from fastmcp import FastMCP
from fastmcp.utilities.types import Image as MCPImage

from alphaapollo.core.tools.mujoco_spatial import MuJoCoSpatialExecutor

mcp = FastMCP(
    "spatial-harness-mujoco",
    instructions=(
        "Deterministic 3D MuJoCo spatial reasoning engine. First call load_cognitive_map "
        "(or load_metric_scene), then use set_camera / turn_* / rotate_* / move_* to "
        "navigate the persistent camera, get_distances / describe_camera_motion for exact "
        "geometry, and capture_image to inspect rendered 3D perspectives."
    ),
)

_OUTPUT_DIR = Path(os.environ.get("SPATIAL_HARNESS_MCP_OUT", tempfile.mkdtemp(prefix="sh_mcp_")))
_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
_executor: MuJoCoSpatialExecutor | None = None


def _sim() -> MuJoCoSpatialExecutor:
    global _executor
    if _executor is None:
        _executor = MuJoCoSpatialExecutor({"output_dir": str(_OUTPUT_DIR)})
        atexit.register(_executor.disconnect)
    return _executor


@mcp.tool()
def load_cognitive_map(objects: list[dict[str, Any]], views: list[dict[str, Any]]) -> str:
    """Compile a 2D-grid cognitive map into an executable 3D MuJoCo scene.

    Grid convention: +x right, +y down; facing is 'up'|'down'|'left'|'right' or yaw degrees.
    Example object: {"name": "window", "position": [4, 5]}
    Example view:   {"name": "View 1", "position": [4, 4], "facing": "up"}
    """
    _sim().set_cognitive_map({"objects": objects, "views": views})
    return json.dumps({"status": "loaded", "num_objects": len(objects), "num_views": len(views), "camera": _sim().get_current_view()}, indent=2)


@mcp.tool()
def load_metric_scene(scene_json: str) -> str:
    """Compile a continuous 3D metric box scene (JSON string) into MuJoCo."""
    _sim().set_metric_scene(scene_json)
    return json.dumps({"status": "loaded", "camera": _sim().get_current_view()}, indent=2)


@mcp.tool()
def reset_scene() -> str:
    """Clear the active MuJoCo scene and reset camera state."""
    _sim().clear_scene()
    return json.dumps({"status": "cleared"})


@mcp.tool()
def set_camera(position: list[float], facing: str | float) -> str:
    """Place the camera at grid/world [x, y] (or [x, y, z]) with facing ('up'|'down'|'left'|'right'|degrees)."""
    _sim().set_camera(position, facing)
    return json.dumps(_sim().get_current_view())


@mcp.tool()
def turn_left() -> str:
    """Rotate the camera 90 degrees left in place (pose persists across calls)."""
    _sim().turn_left()
    return json.dumps(_sim().get_current_view())


@mcp.tool()
def turn_right() -> str:
    """Rotate the camera 90 degrees right in place (pose persists across calls)."""
    _sim().turn_right()
    return json.dumps(_sim().get_current_view())


@mcp.tool()
def turn_around() -> str:
    """Rotate the camera 180 degrees in place (pose persists across calls)."""
    _sim().turn_around()
    return json.dumps(_sim().get_current_view())


@mcp.tool()
def rotate_left(angle: float = 45.0) -> str:
    """Rotate the camera left by `angle` degrees."""
    _sim().rotate_left(angle)
    return json.dumps(_sim().get_current_view())


@mcp.tool()
def rotate_right(angle: float = 45.0) -> str:
    """Rotate the camera right by `angle` degrees."""
    _sim().rotate_right(angle)
    return json.dumps(_sim().get_current_view())


@mcp.tool()
def move_forward(distance: float = 1.0) -> str:
    """Move the camera forward along its current heading by `distance` units."""
    _sim().move_forward(distance)
    return json.dumps(_sim().get_current_view())


@mcp.tool()
def move_backward(distance: float = 1.0) -> str:
    """Move the camera backward by `distance` units."""
    _sim().move_backward(distance)
    return json.dumps(_sim().get_current_view())


@mcp.tool()
def move_left(distance: float = 1.0) -> str:
    """Strafe the camera left by `distance` units."""
    _sim().move_left(distance)
    return json.dumps(_sim().get_current_view())


@mcp.tool()
def move_right(distance: float = 1.0) -> str:
    """Strafe the camera right by `distance` units."""
    _sim().move_right(distance)
    return json.dumps(_sim().get_current_view())


@mcp.tool()
def get_distances() -> str:
    """Return exact planar distances from the current camera to every object in the scene."""
    return json.dumps(_sim().get_distances(), indent=2)


@mcp.tool()
def get_current_view() -> str:
    """Return the current persistent camera pose {location: [x,y,z], rotation: [pitch,yaw,roll]}."""
    return json.dumps(_sim().get_current_view(), indent=2)


@mcp.tool()
def describe_camera_motion(start_view_name: str, target_view_name: str) -> str:
    """Describe the relative motion from one named cognitive-map view to another."""
    return _sim().describe_camera_motion(start_view_name, target_view_name)


@mcp.tool()
def capture_image() -> list[Any]:
    """Render the current MuJoCo viewpoint with 3D object labels and return the image + metadata."""
    sim = _sim()
    img_path = sim.capture_image()
    meta = dict(getattr(sim, "_last_capture_metadata", {}) or {})
    meta["image_path"] = img_path
    return [MCPImage(path=img_path), json.dumps(meta, indent=2)]


if __name__ == "__main__":
    mcp.run()
