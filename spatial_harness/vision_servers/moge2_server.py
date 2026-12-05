"""MoGe-2 metric-depth MCP server (``estimate_depth`` and ``estimate_metric_geometry``).

MoGe-2 (Microsoft, NeurIPS 2025) emits metric depth + REAL estimated intrinsics in one pass —
strictly more than DepthPro (which only estimates focal length). Returns
{"intrinsics":{fx,fy,cx,cy}, "depths":[median per input bbox], "score":1}.
MoGe intrinsics are normalized (cx≈0.5): converted to pixels here.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import threading
from itertools import combinations
from typing import Any

import numpy as np
from PIL import Image

from alphaapollo.core.environments.spatial_reasoning.utils.coco_rle import decode_coco_rle

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("moge2_server")
MODEL_PATH = os.environ.get("SPATIAL_HARNESS_MOGE2_MODEL", "Ruicheng/moge-2-vitl-normal")


def _coerce_metric_regions(
    regions: list[dict[str, Any]],
) -> tuple[list[str], list[list[float]], list[dict[str, Any] | None]]:
    """Validate named boxes and optional COCO masks for continuous measurement."""
    names: list[str] = []
    boxes: list[list[float]] = []
    masks: list[dict[str, Any] | None] = []
    for region in regions:
        if not isinstance(region, dict):
            raise ValueError("metric region must be an object")
        name = str(region.get("entity") or "").strip()
        bbox = region.get("bbox")
        if not name or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError("metric region requires entity and bbox=[x1,y1,x2,y2]")
        values = [float(value) for value in bbox]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{name}: bbox must be finite")
        mask_rle = region.get("mask_rle")
        if mask_rle is not None and not isinstance(mask_rle, dict):
            raise ValueError(f"{name}: mask_rle must be an object")
        names.append(name)
        boxes.append(values)
        masks.append(mask_rle)
    if not names:
        raise ValueError("metric geometry requires at least one named bbox")
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("metric region entity handles must be unique")
    return names, boxes, masks


def _metric_roi(
    bbox: list[float],
    point_shape: tuple[int, int],
    image_size: tuple[int, int],
    name: str,
) -> np.ndarray:
    """Map a clipped image-space xyxy box to a half-open MoGe point-map ROI."""
    x1, y1, x2, y2 = bbox
    source_width, source_height = image_size
    if source_width <= 0 or source_height <= 0:
        raise ValueError("metric image size must be positive")
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"{name}: bbox must have positive area")
    x1, x2 = max(0.0, x1), min(float(source_width), x2)
    y1, y2 = max(0.0, y1), min(float(source_height), y2)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"{name}: bbox lies outside the image")

    point_height, point_width = point_shape
    left = max(0, min(point_width, math.floor(x1 * point_width / source_width)))
    right = max(0, min(point_width, math.ceil(x2 * point_width / source_width)))
    top = max(0, min(point_height, math.floor(y1 * point_height / source_height)))
    bottom = max(0, min(point_height, math.ceil(y2 * point_height / source_height)))
    if right <= left or bottom <= top:
        raise ValueError(f"{name}: bbox has no point-map coverage")
    roi = np.zeros(point_shape, dtype=bool)
    roi[top:bottom, left:right] = True
    return roi


def _metric_mask(
    mask_rle: dict[str, Any],
    point_shape: tuple[int, int],
    image_size: tuple[int, int],
    name: str,
) -> np.ndarray:
    """Decode an image-space mask and map it to the MoGe point-map resolution."""
    mask = decode_coco_rle(mask_rle)
    source_width, source_height = image_size
    if mask.shape != (source_height, source_width):
        raise ValueError(f"{name}: mask shape does not match the source image")
    if mask.shape != point_shape:
        point_height, point_width = point_shape
        mask = np.asarray(
            Image.fromarray(mask.astype(np.uint8)).resize(
                (point_width, point_height),
                resample=Image.Resampling.NEAREST,
            ),
            dtype=bool,
        )
    return mask


def _clean_metric_points(points: np.ndarray) -> np.ndarray:
    if len(points) < 16:
        return points
    depth = points[:, 2]
    median = float(np.median(depth))
    mad = float(np.median(np.abs(depth - median)))
    tolerance = max(0.10 * median, 4.0 * 1.4826 * mad, 0.05)
    kept = points[np.abs(depth - median) <= tolerance]
    return kept if len(kept) >= 16 else points


def _sample_metric_points(points: np.ndarray, limit: int = 4096) -> np.ndarray:
    if len(points) <= limit:
        return points
    return points[np.linspace(0, len(points) - 1, limit, dtype=np.int64)]


_UP_MAX_TILT_DEG = 40.0  # a supporting surface's normal lies within this of the camera up axis
_PLANE_ITERATIONS = 256
_PLANE_SAMPLE = 20000


def _gravity_up(points: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Up direction in the camera frame (+y down) from the dominant horizontal surface.

    RANSAC over the valid point map keeps planes whose normal is within ``_UP_MAX_TILT_DEG``
    of the camera up axis (-y) and that pass below the camera (floor, ground, table tops),
    then refits the best plane's normal by least squares. Without such a plane the camera
    axis is the up direction; ``source`` records which one was used."""
    camera_up = np.array([0.0, -1.0, 0.0])
    fallback = (camera_up, {"source": "camera_axis", "up_cam": [0.0, -1.0, 0.0]})
    if len(points) < 1000:
        return fallback
    rng = np.random.default_rng(0)
    sample = points[rng.choice(len(points), size=min(len(points), _PLANE_SAMPLE), replace=False)]
    tolerance = max(0.01, 0.01 * float(np.median(sample[:, 2])))
    min_cos = math.cos(math.radians(_UP_MAX_TILT_DEG))
    best_count, best = 0, None
    for i, j, k in rng.integers(0, len(sample), size=(_PLANE_ITERATIONS, 3)):
        normal = np.cross(sample[j] - sample[i], sample[k] - sample[i])
        length = float(np.linalg.norm(normal))
        if length < 1e-9:
            continue
        normal = normal / length
        if normal[1] > 0:
            normal = -normal  # orient toward the camera up axis
        offset = -float(normal @ sample[i])  # plane: normal . p + offset = 0
        if -normal[1] < min_cos or offset <= 0:  # not horizontal, or not below the camera
            continue
        count = int((np.abs(sample @ normal + offset) < tolerance).sum())
        if count > best_count:
            best_count, best = count, (normal, offset)
    if best is None or best_count < 0.05 * len(sample):
        return fallback
    normal, offset = best
    inliers = sample[np.abs(sample @ normal + offset) < tolerance]
    normal = np.linalg.svd(inliers - inliers.mean(axis=0), full_matrices=False)[2][-1]
    if normal[1] > 0:
        normal = -normal
    tilt = math.degrees(math.acos(min(1.0, -float(normal[1]))))
    return normal, {
        "source": "horizontal_plane",
        "up_cam": [round(float(v), 5) for v in normal],
        "tilt_deg": round(tilt, 2),
        "inlier_fraction": round(best_count / len(sample), 4),
    }


def _upright_extents(points: np.ndarray, up: np.ndarray) -> tuple[float, float, float]:
    """(height, longer, shorter horizontal side) of an object's points in the gravity frame.

    Height is the 2%–98% extent along ``up``. The horizontal sides come from the
    minimum-area rectangle of the footprint over hull-edge and principal directions, each
    side a 2%–98% extent, so a few stray points cannot widen it."""
    along = points @ up
    low, high = np.quantile(along, [0.02, 0.98])
    height = max(float(high - low), 1e-4)
    e1 = np.array([1.0, 0.0, 0.0]) - up * float(up[0])
    e1 /= np.linalg.norm(e1)
    flat = np.stack([points @ e1, points @ np.cross(up, e1)], axis=1)
    angles = [math.atan2(*np.linalg.eigh(np.cov(flat.T))[1][:, -1][::-1])] if len(flat) >= 3 else [0.0]
    if len(flat) >= 3:
        from scipy.spatial import ConvexHull

        try:
            hull = flat[ConvexHull(flat).vertices]
        except Exception:  # noqa: BLE001 - a degenerate (collinear) footprint keeps the PCA axis
            hull = None
        if hull is not None:
            edges = np.roll(hull, -1, axis=0) - hull
            angles += [math.atan2(dy, dx) for dx, dy in edges]
    best = None
    for angle in angles:
        c, s = math.cos(angle), math.sin(angle)
        a, b = flat @ np.array([c, s]), flat @ np.array([-s, c])
        sides = [max(float(np.subtract(*np.quantile(axis, [0.98, 0.02]))), 1e-4) for axis in (a, b)]
        if best is None or sides[0] * sides[1] < best[0] * best[1]:
            best = sides
    longer, shorter = max(best), min(best)
    return height, longer, shorter


def _clock_hour(subject: np.ndarray, object_: np.ndarray) -> int:
    """Clock hour (1-12, in 30-degree bins) of ``object_`` as seen from ``subject`` in MoGe's
    camera frame (+x right, +z forward; 12 is straight ahead)."""
    angle = math.degrees(math.atan2(float(object_[0] - subject[0]), float(object_[2] - subject[2]))) % 360.0
    sector = int(math.ceil(angle / 30.0 - 1e-9)) % 12
    return 12 if sector == 0 else sector


def summarize_metric_regions(
    points: np.ndarray,
    regions: list[dict[str, Any]],
    *,
    image_size: tuple[int, int],
    model_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Measure supplied masks, or bbox fallbacks, from the canonical point map."""
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError("MoGe points must have shape [height, width, 3]")
    names, boxes, masks = _coerce_metric_regions(regions)
    valid_model = (
        np.asarray(model_mask, dtype=bool) if model_mask is not None else np.ones(points.shape[:2], dtype=bool)
    )
    if valid_model.shape != points.shape[:2]:
        raise ValueError("MoGe mask shape does not match point map")

    point_sets: dict[str, np.ndarray] = {}
    centers: dict[str, np.ndarray] = {}
    extents: dict[str, np.ndarray] = {}
    sources: dict[str, str] = {}
    output_regions: list[dict[str, Any]] = []
    finite_points = np.isfinite(points).all(axis=-1) & (points[..., 2] > 0)
    # Object sizes follow the benchmark's cuboid dimensions (height along gravity, width
    # a horizontal side); positions and pair distances stay in the camera frame.
    up, gravity = _gravity_up(points[valid_model & finite_points])
    for name, bbox, mask_rle in zip(names, boxes, masks, strict=True):
        roi = (
            _metric_mask(mask_rle, points.shape[:2], image_size, name)
            if mask_rle is not None
            else _metric_roi(bbox, points.shape[:2], image_size, name)
        )
        cleaned = _clean_metric_points(points[roi & valid_model & finite_points])
        if len(cleaned) < 16:
            raise ValueError(f"{name}: only {len(cleaned)} valid geometry points")
        low, high = np.quantile(cleaned, [0.02, 0.98], axis=0)
        center = (low + high) / 2.0
        extent = np.maximum(high - low, 1e-4)
        centers[name] = center
        extents[name] = extent
        point_sets[name] = _sample_metric_points(cleaned)
        sources[name] = "moge2_region_rle" if mask_rle is not None else "moge2_bbox_roi"
        confidence = min(1.0, len(cleaned) / max(64.0, float(roi.sum())))
        height, longer, shorter = _upright_extents(cleaned, up)
        output_regions.append(
            {
                "name": name,
                "aabb_center_cam_m": [round(float(value), 5) for value in center],
                "extent_cam_m": [round(float(value), 5) for value in extent],
                "width_m": round(longer, 5),
                "height_m": round(height, 5),
                "horizontal_principal_extents_m": [round(longer, 5), round(shorter, 5)],
                "point_count": int(len(cleaned)),
                "confidence": round(float(confidence), 4),
                "source": sources[name],
            }
        )

    pairs: list[dict[str, Any]] = []
    try:
        from scipy.spatial import cKDTree
    except ImportError as exc:  # pragma: no cover - provided by the vision runtime
        raise RuntimeError("metric region geometry requires scipy") from exc
    for subject, object_ in combinations(names, 2):
        subject_points, object_points = point_sets[subject], point_sets[object_]
        a_to_b = cKDTree(object_points).query(subject_points, workers=1)[0]
        b_to_a = cKDTree(subject_points).query(object_points, workers=1)[0]
        center_delta = centers[subject] - centers[object_]
        axis_gaps = np.maximum(np.abs(center_delta) - (extents[subject] + extents[object_]) / 2.0, 0.0)
        pairs.append(
            {
                "subject": subject,
                "object": object_,
                "center_distance_m": round(float(np.linalg.norm(center_delta)), 4),
                "surface_distance_m": round(float(min(a_to_b.min(), b_to_a.min())), 4),
                "horizontal_distance_m": round(abs(float(center_delta[0])), 4),
                "vertical_distance_m": round(abs(float(center_delta[1])), 4),
                "horizontal_surface_gap_m": round(float(axis_gaps[0]), 4),
                "vertical_surface_gap_m": round(float(axis_gaps[1]), 4),
                "depth_surface_gap_m": round(float(axis_gaps[2]), 4),
                "clock_hour": _clock_hour(centers[subject], centers[object_]),
                "confidence": round(
                    min(
                        next(item["confidence"] for item in output_regions if item["name"] == subject),
                        next(item["confidence"] for item in output_regions if item["name"] == object_),
                    ),
                    4,
                ),
                "source": (sources[subject] if sources[subject] == sources[object_] else "moge2_mixed_roi"),
            }
        )
    return {"regions": output_regions, "pairs": pairs, "gravity": gravity}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=19202)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    import torch
    from fastmcp import FastMCP
    from moge.model.v2 import MoGeModel

    path = MODEL_PATH
    if os.path.isdir(path) and os.path.isfile(os.path.join(path, "model.pt")):
        path = os.path.join(path, "model.pt")  # HF snapshot dir → the checkpoint inside
    log.info("loading MoGe-2 from %s on %s", path, args.device)
    model = MoGeModel.from_pretrained(path).to(args.device).eval()
    # MoGe's utils3d lazy tensors initialize during the first inference and are
    # not safe to enter concurrently from FastMCP request handlers.
    inference_lock = threading.Lock()

    mcp = FastMCP("moge2-depth")

    @mcp.tool
    def estimate_depth(image_ref: str, bboxes: list[list[float]] | None = None) -> dict:
        img = Image.open(image_ref).convert("RGB")
        W, H = img.size
        tensor = torch.tensor(np.asarray(img) / 255.0, dtype=torch.float32, device=args.device).permute(2, 0, 1)
        with inference_lock, torch.no_grad():
            out = model.infer(tensor)
        depth = out["depth"].detach().to(torch.float32).cpu().numpy()
        K = out["intrinsics"].detach().to(torch.float32).cpu().numpy()
        intr = {"fx": float(K[0, 0]) * W, "fy": float(K[1, 1]) * H, "cx": float(K[0, 2]) * W, "cy": float(K[1, 2]) * H}
        depths = []
        for b in bboxes or []:
            x1, y1, x2, y2 = (float(v) for v in b)
            # A box must be ordered and overlap the image; clamping one that does not
            # would measure an unrelated edge pixel.
            if not all(np.isfinite((x1, y1, x2, y2))) or x2 <= x1 or y2 <= y1:
                raise ValueError(f"estimate_depth: invalid bbox {list(b)!r}")
            if x2 <= 0 or y2 <= 0 or x1 >= W or y1 >= H:
                raise ValueError(f"estimate_depth: bbox {list(b)!r} lies outside the {W}x{H} image")
            # Sample the part of the box inside the image.
            x1, y1, x2, y2 = max(x1, 0.0), max(y1, 0.0), min(x2, float(W)), min(y2, float(H))
            # median over the central 50% of the bbox — a 7x7 centre window can fall
            # through holes in the object (chair backs) onto background depth
            qx, qy = (x2 - x1) / 4.0, (y2 - y1) / 4.0
            ix1 = min(max(int(round(x1 + qx)), 0), W - 1)
            ix2 = min(max(int(round(x2 - qx)), ix1 + 1), W)
            iy1 = min(max(int(round(y1 + qy)), 0), H - 1)
            iy2 = min(max(int(round(y2 - qy)), iy1 + 1), H)
            win = depth[iy1:iy2, ix1:ix2]
            win = win[np.isfinite(win)]  # MoGe masks sky/invalid with inf/nan
            v = float(np.median(win)) if win.size else None
            depths.append(v if v is not None and np.isfinite(v) else None)
        return {"intrinsics": intr, "depths": depths, "score": 1}

    @mcp.tool
    def estimate_metric_geometry(image_ref: str, regions: list[dict[str, Any]]) -> dict:
        """Measure externally supplied masks or boxes from MoGe's metric point map."""
        img = Image.open(image_ref).convert("RGB")
        tensor = torch.tensor(np.asarray(img) / 255.0, dtype=torch.float32, device=args.device).permute(2, 0, 1)
        with inference_lock, torch.no_grad():
            out = model.infer(tensor)
        points = out["points"].detach().to(torch.float32).cpu().numpy()
        mask = out.get("mask")
        result = summarize_metric_regions(
            points,
            regions,
            image_size=img.size,
            model_mask=mask.detach().cpu().numpy() if mask is not None else None,
        )
        result["score"] = 1
        return result

    log.info("serving estimate_depth on http://%s:%s/mcp", args.host, args.port)
    mcp.run(transport="http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
