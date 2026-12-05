"""Minimal Reloc3r relative-pose MCP server matching the perceiver's estimate_camera_poses contract.

A standalone FastMCP server: image_refs are raw local image paths sent directly by the
perceiver.

Reloc3r (arXiv 2412.08376; weights siyan824/reloc3r-512 on HuggingFace) is pure pose regression:
per image pair it emits (R_rel, t_hat) with t_hat unit-norm (NOT scene-metric). The reloc3r package
(github.com/ffrivera0/reloc3r) + its croco submodule (github.com/naver/croco) are sys.path-injected
(no pip install; Reloc3rRelpose is a huggingface_hub.PyTorchModelHubMixin, so from_pretrained loads
weights directly). RoPE2D falls back to a pure-pytorch implementation (no CUDA compilation needed).

Tool estimate_camera_poses runs Reloc3r pair-wise on (view_0, view_j) for j in 1..N-1, gauge-fixes
cam 0 to identity, then projects cam2world poses to MindCube grid (position, facing) pairs.
Returns {"poses": [...], "score": 1 ok / 0 error}.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from fastmcp import FastMCP

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("reloc3r_server")

# A local checkout of https://github.com/ffrivera0/reloc3r when it is not installed.
_RELOC3R_REPO = os.environ.get("RELOC3R_REPO")
_HF_REPO_512 = "siyan824/reloc3r-512"

if _RELOC3R_REPO and _RELOC3R_REPO not in sys.path:
    sys.path.insert(0, _RELOC3R_REPO)


# ---------------------------------------------------------------------------
# Geometry helpers (grid convention +x right, +y DOWN; yaw right=0
# counter-clockwise positive).
# ---------------------------------------------------------------------------
FACING_VECTOR_GRID: Dict[str, np.ndarray] = {
    "up": np.array([0.0, -1.0]),
    "down": np.array([0.0, +1.0]),
    "left": np.array([-1.0, 0.0]),
    "right": np.array([+1.0, 0.0]),
}


def normalize_yaw_deg(yaw_deg: float) -> float:
    yaw = float(yaw_deg) % 360.0
    if not math.isfinite(yaw):
        raise ValueError(f"yaw angle must be finite, got {yaw_deg!r}")
    if abs(yaw - 360.0) < 1e-9 or abs(yaw) < 1e-9:
        return 0.0
    return yaw


def yaw_to_basis(yaw_deg_cw_from_up: float) -> tuple[tuple[float, float], tuple[float, float]]:
    theta = math.radians(normalize_yaw_deg(yaw_deg_cw_from_up))
    forward = (math.cos(theta), -math.sin(theta))
    right = (math.sin(theta), math.cos(theta))
    return forward, right


def yaw_from_forward(forward) -> float:
    fx, fy = float(forward[0]), float(forward[1])
    norm = math.hypot(fx, fy)
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError(f"forward vector is degenerate: {forward!r}")
    fx /= norm
    fy /= norm
    return normalize_yaw_deg(math.degrees(math.atan2(-fy, fx)))


def classify_facing(vec_grid: np.ndarray) -> str:
    best_dir: Optional[str] = None
    best_score = -1e9
    v = vec_grid / (np.linalg.norm(vec_grid) + 1e-12)
    for name, ref in FACING_VECTOR_GRID.items():
        score = float(v @ ref)
        if score > best_score:
            best_score, best_dir = score, name
    assert best_dir is not None
    return best_dir


# ---------------------------------------------------------------------------
# Estimator.
# ---------------------------------------------------------------------------
class Reloc3rRelposeEstimator:
    def __init__(self, model_path: str = _HF_REPO_512, device: str = "cuda:0") -> None:
        self.model_path = model_path
        self.device = device
        self._model: Any = None

    def load(self) -> None:
        from reloc3r.reloc3r_relpose import Reloc3rRelpose  # noqa: F401

        log.info("loading Reloc3r from %s on %s", self.model_path, self.device)
        self._model = Reloc3rRelpose.from_pretrained(self.model_path).to(self.device).eval()
        log.info("Reloc3r loaded")

    def estimate_pair_wise(self, image_paths: List[str]) -> Dict[str, Any]:
        """Run Reloc3r on (view_0, view_j) for j in 1..N-1; stitch cam2world 4x4 with cam0=identity."""
        if self._model is None:
            raise RuntimeError("estimate_pair_wise called before load()")
        if len(image_paths) < 2:
            raise ValueError(f"Reloc3r requires N>=2 image paths; got {len(image_paths)}")

        from reloc3r.reloc3r_relpose import inference_relpose
        from reloc3r.utils.image import check_images_shape_format, load_images

        N = len(image_paths)
        poses_4x4 = np.zeros((N, 4, 4), dtype=np.float32)
        poses_4x4[0] = np.eye(4, dtype=np.float32)  # cam0 gauge
        for j in range(1, N):
            images = load_images([image_paths[0], image_paths[j]], size=512, verbose=False)
            if len(images) != 2:
                raise RuntimeError(
                    f"reloc3r: load_images returned {len(images)} entries for pair "
                    f"({Path(image_paths[0]).name}, {Path(image_paths[j]).name})"
                )
            # Portrait -> landscape transpose (ManyAR_PatchEmbed asserts W>=H).
            for im in images:
                _, _, H_t, W_t = im["img"].shape
                if H_t > W_t:
                    im["img"] = im["img"].transpose(-1, -2)
            images = check_images_shape_format(images, self.device)
            with torch.no_grad():
                pose2to1 = inference_relpose([images[0], images[1]], self._model, self.device)
            pose_np = pose2to1[0].detach().float().cpu().numpy().astype(np.float32)
            poses_4x4[j] = pose_np  # view_j in view_0's frame; t_hat unit-norm (no metric scale)

        return {"poses_4x4": [poses_4x4[i].tolist() for i in range(N)]}


def project_to_grid(poses_4x4: np.ndarray) -> Dict[str, Any]:
    """Project cam2world poses to MindCube grid (position, facing) pairs.

    cam 0 is the gauge (position (5,5), facing "up"); other cams are relative to cam 0. Position
    uses the x*3 scale heuristic (t_hat is unit-norm, no metric scale), clamped to the 10x10 grid.
    """
    N = poses_4x4.shape[0]
    T0_inv = np.linalg.inv(poses_4x4[0])
    poses: List[Dict[str, Any]] = []
    for j in range(N):
        rel = T0_inv @ poses_4x4[j]  # cam j in cam 0's frame
        pos_cam0 = rel[:3, 3]
        t_norm = float(np.linalg.norm(pos_cam0))
        rel_translation_dir = (pos_cam0 / t_norm).astype(float).tolist() if t_norm > 1e-9 else [0.0, 0.0, 0.0]
        # Grid plane: +x right, +y down; camera (x, z) maps to grid (x, -z).
        cx = int(round(5 + float(pos_cam0[0]) * 3.0))
        cy = int(round(5 + float(-pos_cam0[2]) * 3.0))
        position = [max(0, min(9, cx)), max(0, min(9, cy))]

        fwd_3d = rel[:3, :3] @ np.array([0.0, 0.0, 1.0], dtype=np.float32)
        fwd_2d = np.array([fwd_3d[0], -fwd_3d[2]], dtype=np.float32)
        norm = float(np.linalg.norm(fwd_2d))
        forward = np.array([0.0, -1.0], dtype=np.float32) if norm <= 1e-9 else fwd_2d / norm
        yaw = float(yaw_from_forward(forward))
        _, right_basis = yaw_to_basis(yaw)

        poses.append(
            {
                "position": position,
                "facing": classify_facing(forward),
                "yaw_deg_cw_from_up": yaw,
                "forward": [float(forward[0]), float(forward[1])],
                "right": [float(right_basis[0]), float(right_basis[1])],
                "rel_rotation": rel[:3, :3].astype(float).tolist(),
                "rel_translation_dir": rel_translation_dir,
            }
        )
    return {"poses": poses}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=19203)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--model-path",
        default=_HF_REPO_512,
        help="Reloc3r weights: HF repo id (default siyan824/reloc3r-512) or local dir",
    )
    args = ap.parse_args()

    estimator = Reloc3rRelposeEstimator(model_path=args.model_path, device=args.device)
    estimator.load()

    mcp = FastMCP("reloc3r-relpose")

    @mcp.tool
    def estimate_camera_poses(image_refs: List[str]) -> dict:
        """Run Reloc3r pair-wise relative pose, then project the cam2world poses to MindCube
        grid (position, facing) pairs. image_refs are raw local image paths."""
        try:
            image_paths = [str(r) for r in image_refs]
            if len(image_paths) < 2:
                return {"poses": [], "score": 0, "error": f"need >=2 images, got {len(image_paths)}"}
            raw = estimator.estimate_pair_wise(image_paths)
            out = project_to_grid(np.asarray(raw["poses_4x4"], dtype=np.float32))
            out["score"] = 1
            return out
        except Exception as exc:  # noqa: BLE001
            log.exception("estimate_camera_poses failed")
            return {"poses": [], "score": 0, "error": f"{type(exc).__name__}: {exc}"}

    log.info("serving estimate_camera_poses on http://%s:%s/mcp", args.host, args.port)
    mcp.run(transport="http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
