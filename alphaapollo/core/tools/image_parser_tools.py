"""Image parser MCP tools for the spatial-reasoning ToolGroup.

These are the remote perception tools used by the Perceiver path.  The
Reasoner/engine MuJoCo tools live on the spatial-reasoning side and are not
registered here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from alphaapollo.core.tools.mcp_tool_adapter import (
    MCPToolAdapter,
    RemoteMCPToolSpec,
    Transform,
)


@dataclass(frozen=True)
class ImageParserRemoteToolBinding:
    """One image-parser semantic binding mapped to one remote MCP function."""

    name: str
    backend: str
    function: str
    timeout_s: float
    outmap: Transform | None = None


def outmap_estimate_camera_poses(backend_result: dict[str, Any]) -> dict[str, Any]:
    """Drop non-contract Reloc3r pose fields while preserving useful geometry."""

    poses = []
    for pose in backend_result["poses"]:
        item = {
            "position": pose["position"],
            "facing": pose["facing"],
        }
        for key in (
            "yaw_deg_cw_from_up",
            "yaw_degrees",
            "yaw_deg",
            "forward",
            "right",
            "rel_rotation",
            "rel_translation_dir",
        ):
            if key in pose:
                item[key] = pose[key]
        poses.append(item)
    return {"poses": poses}


IMAGE_PARSER_REMOTE_TOOL_BINDINGS: tuple[ImageParserRemoteToolBinding, ...] = (
    ImageParserRemoteToolBinding(
        name="detect_objects",
        backend="locate_anything",
        function="detect_objects",
        timeout_s=120.0,
    ),
    ImageParserRemoteToolBinding(
        name="estimate_depth",
        backend="moge2",
        function="estimate_depth",
        timeout_s=30.0,
    ),
    ImageParserRemoteToolBinding(
        name="estimate_metric_geometry",
        backend="moge2",
        function="estimate_metric_geometry",
        timeout_s=180.0,
    ),
    ImageParserRemoteToolBinding(
        name="estimate_camera_poses",
        backend="reloc3r_512",
        function="estimate_camera_poses",
        timeout_s=60.0,
        outmap=outmap_estimate_camera_poses,
    ),
    ImageParserRemoteToolBinding(
        name="orient_any_raw",
        backend="orient_any",
        function="estimate_object_facing",
        timeout_s=30.0,
    ),
    ImageParserRemoteToolBinding(
        name="match_object_semantics",
        backend="object_reranker",
        function="match_object_semantics",
        timeout_s=30.0,
    ),
)

IMAGE_PARSER_REMOTE_TOOL_NAMES = tuple(binding.name for binding in IMAGE_PARSER_REMOTE_TOOL_BINDINGS)


def build_image_parser_tool_adapter(endpoints: Mapping[str, str]) -> MCPToolAdapter:
    """Build the MCP transport for the image-parser tools from the backend endpoints."""

    return MCPToolAdapter(
        RemoteMCPToolSpec(
            name=binding.name,
            function_name=binding.function,
            endpoint=str(endpoints[binding.backend]),
            timeout_s=binding.timeout_s,
            outmap=binding.outmap,
        )
        for binding in IMAGE_PARSER_REMOTE_TOOL_BINDINGS
    )


__all__ = [
    "IMAGE_PARSER_REMOTE_TOOL_BINDINGS",
    "IMAGE_PARSER_REMOTE_TOOL_NAMES",
    "ImageParserRemoteToolBinding",
    "build_image_parser_tool_adapter",
    "outmap_estimate_camera_poses",
]
