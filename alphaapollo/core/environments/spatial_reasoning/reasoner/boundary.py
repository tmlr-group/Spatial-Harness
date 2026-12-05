"""Count the images actually serialized into Reasoner requests."""

from __future__ import annotations

from typing import Any


def actual_image_delivery(requests: list[dict[str, Any] | None]) -> dict[str, int]:
    """Count serialized request images, without asserting provider acceptance."""
    image_count = engine_image_count = 0
    for request in requests:
        if not isinstance(request, dict):
            continue
        count = request.get("image_count")
        if not isinstance(count, int):
            # The serializer records messages before calling the transport, but
            # attaches counters only after a response. Retain failed requests.
            images = [
                part
                for message in request.get("messages", [])
                if isinstance(message, dict) and isinstance(message.get("content"), list)
                for part in message["content"]
                if isinstance(part, dict) and part.get("type") == "image_path"
            ]
            image_count += len(images)
            engine_image_count += sum(part.get("source") == "engine" for part in images)
            continue
        image_count += count
        engine_image_count += len(request.get("engine_image_indices") or [])
    return {
        "actual_image_count": image_count,
        "actual_engine_image_count": engine_image_count,
        "actual_non_engine_image_count": image_count - engine_image_count,
    }
