"""MCP transport for the image-parser tools of the spatial-reasoning ToolGroup.

AlphaApollo's ``ToolGroup`` is the task-level grouping of tools.  MCP is only
the transport used by some tools: the group's ``@tool`` methods forward to this
adapter, which calls the remote MCP function and normalizes its result.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Optional


Transform = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class RemoteMCPToolSpec:
    """One remote MCP function exposed under an AlphaApollo tool name."""

    name: str
    function_name: str
    endpoint: str
    timeout_s: float = 30.0
    outmap: Optional[Transform] = None


class MCPToolAdapter:
    """Calls remote MCP functions by their AlphaApollo tool names."""

    def __init__(self, remote_tools: Iterable[RemoteMCPToolSpec]) -> None:
        self._remote_specs = {spec.name: spec for spec in remote_tools}

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        spec = self._remote_specs.get(name)
        if spec is None:
            raise ValueError(f"MCP tool {name!r} is not registered in this adapter")
        try:
            raw = _run_coro_sync(self._call_remote(spec, dict(arguments)))
            normalized = normalize_mcp_result(raw)
            if spec.outmap is not None and int(normalized.get("score", 0)) > 0:
                mapped = spec.outmap(_structured_payload(normalized))
                normalized = normalize_mcp_result(mapped)
            return normalized
        except Exception as exc:  # noqa: BLE001 - tool errors become tool responses
            return _error_result(f"{type(exc).__name__}: {exc}")

    async def _call_remote(self, spec: RemoteMCPToolSpec, arguments: dict[str, Any]) -> Any:
        async with _FastMCPClientContext(spec.endpoint) as client:
            call = client.call_tool(spec.function_name, arguments, raise_on_error=False)
            if spec.timeout_s and spec.timeout_s > 0:
                return await asyncio.wait_for(call, timeout=float(spec.timeout_s))
            return await call


class _FastMCPClientContext:
    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint
        self._client = None

    async def __aenter__(self) -> Any:
        from fastmcp import Client

        self._client = Client(self.endpoint)
        return await self._client.__aenter__()

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._client is not None:
            try:
                await self._client.__aexit__(exc_type, exc, tb)
            finally:
                self._client = None


def normalize_mcp_result(raw: Any) -> dict[str, Any]:
    """Convert an MCP result to AlphaApollo tool-result shape."""

    is_error = _duck_attr(raw, ("is_error", "isError"))
    if is_error is not None:
        structured = _duck_attr(raw, ("structured_content", "structuredContent"))
        text = _extract_mcp_text(raw)
        if isinstance(structured, dict):
            payload = dict(structured)
            payload.setdefault("text_result", text or _json_dumps(structured))
            payload.setdefault("score", 0 if bool(is_error) else 1)
            return _finalize_tool_result(payload)
        return _finalize_tool_result(
            {
                "text_result": text or ("MCP backend returned an error." if bool(is_error) else "MCP call succeeded."),
                "score": 0 if bool(is_error) else 1,
            }
        )

    if isinstance(raw, dict):
        return _finalize_tool_result(dict(raw))
    return _finalize_tool_result({"text_result": str(raw), "score": 1})


def _finalize_tool_result(payload: dict[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    score = out.get("score", 1)
    try:
        out["score"] = float(score)
    except (TypeError, ValueError):
        out["score"] = 0.0
    if "text_result" not in out:
        out["text_result"] = _json_dumps({k: v for k, v in out.items() if k != "score"})
    elif not isinstance(out["text_result"], str):
        out["text_result"] = _json_dumps(out["text_result"])
    return out


def _structured_payload(normalized: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in normalized.items() if k not in {"text_result", "score"}}


def _error_result(message: str) -> dict[str, Any]:
    return {"text_result": f"Execution error: {message}", "score": 0.0}


def _duck_attr(obj: Any, names: tuple[str, ...]) -> Any:
    for name in names:
        if hasattr(obj, name):
            value = getattr(obj, name)
            if value is not None:
                return value
    return None


def _extract_mcp_text(result: Any) -> str:
    parts = []
    for item in getattr(result, "content", None) or ():
        text = getattr(item, "text", None)
        if isinstance(text, str) and text:
            parts.append(text)
    return " | ".join(parts)


def _json_dumps(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return repr(value)


def _run_coro_sync(coro):
    """Run a coroutine from sync ToolGroup code, including nested-loop contexts."""

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result: dict[str, Any] = {}

    def _runner() -> None:
        try:
            result["value"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001 - re-raised in caller thread
            result["error"] = exc

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    thread.join()
    if "error" in result:
        raise result["error"]
    return result.get("value")


__all__ = ["MCPToolAdapter", "RemoteMCPToolSpec", "Transform", "normalize_mcp_result"]
