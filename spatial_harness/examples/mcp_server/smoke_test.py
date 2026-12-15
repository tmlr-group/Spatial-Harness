"""Quick end-to-end smoke test for the Spatial Harness MCP server tools."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server  # noqa: E402


def _call(tool, *args, **kwargs):
    # Compatible with FastMCP v2/v3/v4 FunctionTool wrappers and raw callables.
    fn = getattr(tool, "fn", tool)
    return fn(*args, **kwargs)


def main():
    # MindCube-style 2-turn walkthrough (+x right, +y down; "up" points toward smaller y)
    res = _call(
        server.load_cognitive_map,
        objects=[
            {"name": "grey-green decorative wall", "position": [4, 1]},
            {"name": "dressing table", "position": [7, 4]},
            {"name": "window", "position": [4, 7]},
        ],
        views=[
            {"name": "View 1", "position": [4, 4], "facing": "up"},
            {"name": "View 2", "position": [4, 4], "facing": "right"},
            {"name": "View 3", "position": [4, 4], "facing": "down"},
        ],
    )
    print("Loaded:", res)

    _call(server.set_camera, [4, 4], "up")
    _call(server.turn_around)
    img1, meta1 = _call(server.capture_image)
    m1 = json.loads(meta1)
    print("Turn 1 (after 180 deg):", [o["name"] for o in m1.get("objects_in_view", [])], "->", m1["image_path"])

    _call(server.turn_around)
    img2, meta2 = _call(server.capture_image)
    m2 = json.loads(meta2)
    print("Turn 2 (inspect behind):", [o["name"] for o in m2.get("objects_in_view", [])], "->", m2["image_path"])

    dists = json.loads(_call(server.get_distances))
    print("Distances:", dists)
    assert any("window" in o["name"] for o in m1.get("objects_in_view", [])), f"Unexpected Turn 1: {m1}"
    assert any("wall" in o["name"] for o in m2.get("objects_in_view", [])), f"Unexpected Turn 2: {m2}"
    print("SMOKE TEST PASSED!")


if __name__ == "__main__":
    main()
