"""Spatial perceiver — deterministic pipeline that builds a WorldState (Ŵ₀) from images.

Turns ``(images, question)`` into a frame-anchored world-state graph and compiles it to a
validated ``alphaapollo.core.environments.spatial_reasoning.worldstate.WorldState`` (BEV
cognitive map).

The orchestrator is ``Perceiver`` in ``perceiver.py``: ``build`` for the frame-anchored
state (compile it with ``compile_frame_state``) and ``build_metric`` for the continuous
single-image scene.
"""

from __future__ import annotations

from alphaapollo.core.environments.spatial_reasoning.perception.compile import (
    compile_frame_state,
    compile_world_layout,
)
from alphaapollo.core.environments.spatial_reasoning.perception.input_grounding import (
    compile_metric_scene,
    metric_context,
)
from alphaapollo.core.environments.spatial_reasoning.perception.perceiver import Perceiver

__all__ = [
    "Perceiver",
    "compile_frame_state",
    "compile_metric_scene",
    "compile_world_layout",
    "metric_context",
]
