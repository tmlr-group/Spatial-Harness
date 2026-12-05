"""Reject infrastructure failures hidden inside perception tool response payloads."""

INFRA_MARKERS = (
    "ModuleNotFoundError:",
    "ImportError:",
    "APIConnectionError:",
    "APITimeoutError:",
    "AuthenticationError:",
    "RateLimitError:",
    "PermissionError:",
    "APIError:",
    "APIStatusError:",
    "InternalServerError:",
    "BadRequestError:",
    "NotFoundError:",
    "ConnectionError:",
    "ConnectError:",
    "ConnectTimeout:",
    "ReadTimeout:",
    "TimeoutError:",
    "EGL_BAD_ALLOC",
    "EGL_NOT_INITIALIZED",
    "EGL_BAD_ACCESS",
    "CUDA out of memory",
)


def assert_tool_integrity(record):
    if record.get("perceiver_error"):
        raise RuntimeError("perceiver_error: " + str(record["perceiver_error"])[:300])
    debug = record.get("perceiver_debug")
    if not isinstance(debug, dict) or not isinstance(debug.get("tool_trace"), list):
        raise RuntimeError("Missing perception tool trace")
    checked = 0
    for call in debug["tool_trace"]:
        if call.get("kind") == "vlm":
            if call.get("error"):
                raise RuntimeError("Perception VLM call failed: " + str(call["error"])[:300])
            continue
        if call.get("kind") != "tool":
            continue
        checked += 1
        if call.get("error"):
            raise RuntimeError("Tool outer error " + str(call.get("name")) + ": " + str(call["error"])[:300])
        result = call.get("result")
        if not isinstance(result, dict):
            raise RuntimeError("Malformed tool response " + str(call.get("name")))
        if result.get("infrastructure_error") or result.get("failed_entities"):
            raise RuntimeError("Structured tool infrastructure failure: " + str(call.get("name")))
        # A failed call (score 0) is a technical failure.
        if float(result.get("score", 1) or 0) <= 0:
            detail = result.get("error") or result.get("text_result") or "score 0"
            raise RuntimeError("Tool reported failure " + str(call.get("name")) + ": " + str(detail)[:300])
        # Inspect status/error fields, not image content, questions, or model raw_response.
        for field in ("text_result", "error", "error_message", "message", "detail"):
            value = result.get(field)
            if not isinstance(value, str):
                continue
            if value.startswith("Execution error:") or any(marker in value for marker in INFRA_MARKERS):
                raise RuntimeError("Nested tool failure " + str(call.get("name")) + "/" + field + ": " + value[:400])
    return {"checked_tool_calls": checked, "nested_infrastructure_failures": 0}
