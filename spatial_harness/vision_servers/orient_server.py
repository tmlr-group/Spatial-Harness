"""Orient-Anything V2 MCP server — the perceiver's orient_any backend (default port 19201).

Tool name must be estimate_object_facing (the image-parser binding maps orient_any_raw → it).
Returns {"phi_deg": [0,360) camera-frame azimuth, "has_front_conf": [0,1], "score": 1}.
Inference recipe:
bbox crop → preprocess_images(pad, 518²) → VGGT_OriAny_Ref(out_dim=900) → argmax bins,
von-Mises symmetry order alpha → has_front_conf via {0:0, 1:1, 2:.66, 4:.5}.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import logging
import os
import sys
import types

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("orient_server")

# A clone of github.com/SpatialVision/Orient-Anything-V2 (required).
SOURCE = os.environ.get("SPATIAL_HARNESS_ORIENT_SOURCE")
# Default: demo_ckpts/rotmod_realrotaug_best.pt of the HF repo Viglong/OriAnyV2_ckpt.
CKPT = os.environ.get("SPATIAL_HARNESS_ORIENT_CKPT")
_ALPHA_CONF = {0.0: 0.0, 1.0: 1.0, 2.0: 0.66, 4.0: 0.5}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=19201)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if not SOURCE:
        ap.error("set SPATIAL_HARNESS_ORIENT_SOURCE to a clone of github.com/SpatialVision/Orient-Anything-V2")

    try:
        import rembg  # noqa: F401
    except ImportError:
        sys.modules["rembg"] = types.ModuleType("rembg")  # bbox crop replaces background removal
    sys.path.insert(0, SOURCE)
    import torch
    from fastmcp import FastMCP
    from PIL import Image
    from vision_tower import VGGT_OriAny_Ref
    from utils.app_utils import preprocess_images, val_fit_alpha

    ckpt = CKPT
    if not ckpt:
        from huggingface_hub import hf_hub_download

        ckpt = hf_hub_download("Viglong/OriAnyV2_ckpt", "demo_ckpts/rotmod_realrotaug_best.pt")
    log.info("loading Orient-Anything V2 from %s on %s", ckpt, args.device)
    model = VGGT_OriAny_Ref(out_dim=900, dtype=torch.bfloat16, nopretrain=True)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model = model.eval().to(args.device)

    mcp = FastMCP("orient-anything-v2")

    @mcp.tool
    def estimate_object_facing(image_ref: str, bbox_xyxy: list[float]) -> dict:
        img = Image.open(image_ref).convert("RGB")
        W, H = img.size
        x1, y1, x2, y2 = (int(v) for v in bbox_xyxy)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if x2 <= x1 or y2 <= y1:
            # An empty crop is a valid "no measurement" outcome, not a service failure.
            return {"phi_deg": None, "has_front_conf": 0.0, "score": 1, "status": "empty_crop"}
        tensor = preprocess_images([img.crop((x1, y1, x2, y2))], mode="pad").to(args.device)
        sink = io.StringIO()
        with torch.no_grad(), contextlib.redirect_stdout(sink):
            pose_enc = model(tensor.unsqueeze(0)).view(-1, 900)
            phi = float(torch.argmax(pose_enc[:, 0:360], dim=-1).item())
            distrib = torch.sigmoid(pose_enc[:, 0:360]).float().cpu().numpy()
            alpha = float(val_fit_alpha(distrib)[0].item())
        return {"phi_deg": phi, "has_front_conf": _ALPHA_CONF.get(alpha, 0.0), "score": 1}

    log.info("serving estimate_object_facing on http://%s:%s/mcp", args.host, args.port)
    mcp.run(transport="http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
