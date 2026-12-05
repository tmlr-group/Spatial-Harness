"""Strict COCO RLE decoding shared by preparation and metric geometry."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def _decode_counts(value: Any) -> list[int]:
    if isinstance(value, (list, tuple)):
        return [int(item) for item in value]
    if isinstance(value, bytes):
        value = value.decode("ascii")
    if not isinstance(value, str):
        raise ValueError("COCO RLE counts must be a list or compressed string")
    counts: list[int] = []
    cursor = 0
    while cursor < len(value):
        number = shift = 0
        more = True
        while more:
            if cursor >= len(value):
                raise ValueError("truncated COCO RLE counts")
            code = ord(value[cursor]) - 48
            cursor += 1
            number |= (code & 0x1F) << (5 * shift)
            more = bool(code & 0x20)
            shift += 1
            if not more and code & 0x10:
                number |= -1 << (5 * shift)
        if len(counts) > 2:
            number += counts[-2]
        counts.append(number)
    return counts


def decode_coco_rle(rle: Mapping[str, Any]) -> np.ndarray:
    """Decode compressed or uncompressed COCO RLE to a boolean image mask."""
    size = rle.get("size")
    if not isinstance(size, (list, tuple)) or len(size) != 2:
        raise ValueError("COCO RLE requires size=[height,width]")
    height, width = int(size[0]), int(size[1])
    if height <= 0 or width <= 0:
        raise ValueError("COCO RLE size must be positive")
    counts = _decode_counts(rle.get("counts"))
    if any(count < 0 for count in counts) or sum(counts) != height * width:
        raise ValueError("COCO RLE counts do not match its declared size")
    flat = np.zeros(height * width, dtype=np.uint8)
    cursor = value = 0
    for count in counts:
        if value and count:
            flat[cursor : cursor + count] = 1
        cursor += count
        value ^= 1
    return flat.reshape((height, width), order="F").astype(bool)


__all__ = ["decode_coco_rle"]
