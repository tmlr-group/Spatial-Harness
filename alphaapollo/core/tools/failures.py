"""Infrastructure failures must not be accepted as completed model answers."""


class ToolInfrastructureError(RuntimeError):
    pass


def infrastructure_failure(exc):
    if isinstance(exc, (ToolInfrastructureError, MemoryError, ConnectionError, OSError)):
        return {"type": type(exc).__name__, "message": str(exc)}
    text = str(exc)
    markers = (
        "Renderer render failed:",
        "Renderer initialize failed:",
        "renderer response deadline",
        "renderer process disconnected",
        "CUDA out of memory",
        "EGL_BAD_",
        "EGL_NOT_INITIALIZED",
    )
    if any(marker in text for marker in markers):
        return {"type": type(exc).__name__, "message": text}
    return None
