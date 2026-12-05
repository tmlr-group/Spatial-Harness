"""Tool/VLM call recorder — the perceiver's review instrumentation.

Wraps the two injection points ``Perceiver`` consumes (the toolgroup and the
VLM) so EVERY stage's raw inputs and outputs land in the debug sink: one entry per
``execute_tool`` call (detector / depth / orient / observe_view / motion / reloc / text
extractors, results verbatim incl. their ``text_result`` raw replies) plus one entry per
direct VLM call (the scene-text parse and every LLM call the tools make internally).

Pure pass-through otherwise — recording must never change pipeline behavior, so errors are
recorded and re-raised, and results are returned untouched.
"""

from __future__ import annotations

import threading
import time
from typing import Any

# execute_tool name → pipeline stage, for review grouping (unknown names → "other")
STAGE_OF_TOOL = {
    "extract_entities": "parse",
    "extract_relations": "parse",
    "extract_camera_poses": "parse",
    "detect_objects": "detect",
    "match_object_semantics": "detect",
    "estimate_depth": "depth",
    "orient_any_raw": "orient",
    "observe_view": "view_vlm",
    "probe_pairs": "probe",
    "probe_pair_cross": "probe",
    "estimate_view_motion": "motion",
    "estimate_camera_poses": "reloc",
}


class ToolTrace:
    """Append-only call log, safe under the perceiver's thread pools.

    Each VLM call also records its response token usage and the stage it ran under
    (``usage_stage``: the tool stage that made the call, else its own stage).
    """

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self._lock = threading.Lock()
        self._t0 = time.time()
        self._thread_usage = threading.local()

    def set_response_usage(self, usage: dict[str, int] | None) -> None:
        self._thread_usage.value = dict(usage or {})

    def set_active_stage(self, stage: str | None) -> str | None:
        previous = getattr(self._thread_usage, "active_stage", None)
        self._thread_usage.active_stage = stage
        return previous

    def record(self, kind: str, name: str, args: Any, result: Any, started: float, error: str | None = None) -> None:
        now = time.time()
        active_stage = getattr(self._thread_usage, "active_stage", None)
        call = {
            "kind": kind,  # "tool" | "vlm"
            "stage": STAGE_OF_TOOL.get(name, "parse" if kind == "vlm" else "other"),
            "name": name,
            "args": args,
            "result": result,
            "error": error,
            "t_start_ms": round((started - self._t0) * 1000, 1),
            "t_ms": round((now - started) * 1000, 1),
        }
        if kind == "vlm":
            call["usage_stage"] = active_stage or call["stage"]
            usage = getattr(self._thread_usage, "value", {})
            self._thread_usage.value = {}
            if usage:
                call["response_usage"] = usage
        with self._lock:
            call["seq"] = len(self.calls)
            self.calls.append(call)


class RecordingToolGroup:
    def __init__(self, inner: Any, trace: ToolTrace) -> None:
        self._inner = inner
        self._trace = trace

    def __getattr__(self, item: str) -> Any:  # anything beyond the recorded surface passes through
        return getattr(self._inner, item)

    def get_tool(self, name: str) -> Any:
        return self._inner.get_tool(name)

    def execute_tool(self, name: str, *args: Any, **kwargs: Any) -> Any:
        previous = self._trace.set_active_stage(STAGE_OF_TOOL.get(name, "other"))
        try:
            started = time.time()
            recorded_args = {"args": list(args), **kwargs} if kwargs else (args[0] if len(args) == 1 else list(args))
            try:
                result = self._inner.execute_tool(name, *args, **kwargs)
            except Exception as e:
                self._trace.record("tool", name, recorded_args, None, started, error=f"{type(e).__name__}: {e}")
                raise
            self._trace.record("tool", name, recorded_args, result, started)
            return result
        finally:
            self._trace.set_active_stage(previous)


class RecordingVLM:
    def __init__(self, inner: Any, trace: ToolTrace) -> None:
        self._inner = inner
        self._trace = trace

    def __getattr__(self, item: str) -> Any:  # anything beyond the recorded surface passes through
        return getattr(self._inner, item)

    def get_action_from_gpt(self, obs: str, images: Any = None, engine_image_indices: Any = None) -> str:
        started = time.time()
        args = {"prompt": obs, "images": list(images) if images else None}
        try:
            reply = self._inner.get_action_from_gpt(obs, images=images, engine_image_indices=engine_image_indices)
        except Exception as e:
            self._trace.record("vlm", "get_action_from_gpt", args, None, started, error=f"{type(e).__name__}: {e}")
            raise
        self._trace.record("vlm", "get_action_from_gpt", args, reply, started)
        return reply


__all__ = ["RecordingToolGroup", "RecordingVLM", "STAGE_OF_TOOL", "ToolTrace"]
